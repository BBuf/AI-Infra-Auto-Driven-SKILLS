# TensorRT-LLM Qwen VLM/Omni/ASR Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` | [#7250](https://github.com/NVIDIA/TensorRT-LLM/pull/7250), [#8680](https://github.com/NVIDIA/TensorRT-LLM/pull/8680), [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703) |
| `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` | [#9689](https://github.com/NVIDIA/TensorRT-LLM/pull/9689), [#10962](https://github.com/NVIDIA/TensorRT-LLM/pull/10962), [#12829](https://github.com/NVIDIA/TensorRT-LLM/pull/12829), [#17777](https://github.com/NVIDIA/TensorRT-LLM/pull/17777), [#17952](https://github.com/NVIDIA/TensorRT-LLM/pull/17952), [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703) |
| `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` | [#9060](https://github.com/NVIDIA/TensorRT-LLM/pull/9060), [#10470](https://github.com/NVIDIA/TensorRT-LLM/pull/10470), [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703), [#21339](https://github.com/NVIDIA/TensorRT-LLM/pull/21339) |
| `tensorrt_llm/_torch/models/modeling_qwen2vl.py` | [#2978](https://github.com/NVIDIA/TensorRT-LLM/pull/2978), [#3156](https://github.com/NVIDIA/TensorRT-LLM/pull/3156), [#3383](https://github.com/NVIDIA/TensorRT-LLM/pull/3383), [#3490](https://github.com/NVIDIA/TensorRT-LLM/pull/3490), [#3590](https://github.com/NVIDIA/TensorRT-LLM/pull/3590), [#3757](https://github.com/NVIDIA/TensorRT-LLM/pull/3757), [#3855](https://github.com/NVIDIA/TensorRT-LLM/pull/3855), [#4145](https://github.com/NVIDIA/TensorRT-LLM/pull/4145), [#4506](https://github.com/NVIDIA/TensorRT-LLM/pull/4506), [#4632](https://github.com/NVIDIA/TensorRT-LLM/pull/4632), [#4799](https://github.com/NVIDIA/TensorRT-LLM/pull/4799), [#5029](https://github.com/NVIDIA/TensorRT-LLM/pull/5029), ... (82 total) |
| `tensorrt_llm/_torch/models/modeling_qwen3vl.py` | [#9060](https://github.com/NVIDIA/TensorRT-LLM/pull/9060), [#9689](https://github.com/NVIDIA/TensorRT-LLM/pull/9689), [#10435](https://github.com/NVIDIA/TensorRT-LLM/pull/10435), [#10470](https://github.com/NVIDIA/TensorRT-LLM/pull/10470), [#11065](https://github.com/NVIDIA/TensorRT-LLM/pull/11065), [#11134](https://github.com/NVIDIA/TensorRT-LLM/pull/11134), [#11264](https://github.com/NVIDIA/TensorRT-LLM/pull/11264), [#11573](https://github.com/NVIDIA/TensorRT-LLM/pull/11573), [#11805](https://github.com/NVIDIA/TensorRT-LLM/pull/11805), [#11943](https://github.com/NVIDIA/TensorRT-LLM/pull/11943), [#12284](https://github.com/NVIDIA/TensorRT-LLM/pull/12284), [#12336](https://github.com/NVIDIA/TensorRT-LLM/pull/12336), ... (63 total) |
| `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` | [#9689](https://github.com/NVIDIA/TensorRT-LLM/pull/9689), [#10962](https://github.com/NVIDIA/TensorRT-LLM/pull/10962), [#11134](https://github.com/NVIDIA/TensorRT-LLM/pull/11134), [#11943](https://github.com/NVIDIA/TensorRT-LLM/pull/11943), [#12336](https://github.com/NVIDIA/TensorRT-LLM/pull/12336), [#13864](https://github.com/NVIDIA/TensorRT-LLM/pull/13864), [#16662](https://github.com/NVIDIA/TensorRT-LLM/pull/16662), [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802), [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333) |
| `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` | [#9060](https://github.com/NVIDIA/TensorRT-LLM/pull/9060), [#10435](https://github.com/NVIDIA/TensorRT-LLM/pull/10435), [#11943](https://github.com/NVIDIA/TensorRT-LLM/pull/11943), [#12829](https://github.com/NVIDIA/TensorRT-LLM/pull/12829), [#12873](https://github.com/NVIDIA/TensorRT-LLM/pull/12873), [#12944](https://github.com/NVIDIA/TensorRT-LLM/pull/12944), [#13994](https://github.com/NVIDIA/TensorRT-LLM/pull/13994), [#14766](https://github.com/NVIDIA/TensorRT-LLM/pull/14766), [#16568](https://github.com/NVIDIA/TensorRT-LLM/pull/16568), [#16662](https://github.com/NVIDIA/TensorRT-LLM/pull/16662), [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290), [#17330](https://github.com/NVIDIA/TensorRT-LLM/pull/17330), ... (33 total) |
| `tests/unittest/_torch/modeling/test_qwen2vl_mrope.py` | [#23069](https://github.com/NVIDIA/TensorRT-LLM/pull/23069) |
| `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` | [#13864](https://github.com/NVIDIA/TensorRT-LLM/pull/13864), [#14384](https://github.com/NVIDIA/TensorRT-LLM/pull/14384), [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290), [#20391](https://github.com/NVIDIA/TensorRT-LLM/pull/20391), [#20497](https://github.com/NVIDIA/TensorRT-LLM/pull/20497), [#22328](https://github.com/NVIDIA/TensorRT-LLM/pull/22328), [#22561](https://github.com/NVIDIA/TensorRT-LLM/pull/22561), [#22847](https://github.com/NVIDIA/TensorRT-LLM/pull/22847), [#22950](https://github.com/NVIDIA/TensorRT-LLM/pull/22950), [#23036](https://github.com/NVIDIA/TensorRT-LLM/pull/23036), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) |
| `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` | [#15852](https://github.com/NVIDIA/TensorRT-LLM/pull/15852), [#16337](https://github.com/NVIDIA/TensorRT-LLM/pull/16337), [#20391](https://github.com/NVIDIA/TensorRT-LLM/pull/20391), [#22442](https://github.com/NVIDIA/TensorRT-LLM/pull/22442) |
| `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py` | [#17827](https://github.com/NVIDIA/TensorRT-LLM/pull/17827), [#22442](https://github.com/NVIDIA/TensorRT-LLM/pull/22442) |

## PR Coverage Summary

- Git timeline checked through [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f) on 2026-12-26
- Git-traced PRs: 122
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 122
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2025-03-23 | [#2978](https://github.com/NVIDIA/TensorRT-LLM/pull/2978) | merged | Update TensorRT-LLM | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-04-09 | [#3156](https://github.com/NVIDIA/TensorRT-LLM/pull/3156) | merged | feat: Add Qwen2.5-VL and refactor Qwen2-VL | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-04-17 | [#3490](https://github.com/NVIDIA/TensorRT-LLM/pull/3490) | merged | feat: adding multimodal (only image for now) support in trtllm-bench | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-04-18 | [#3590](https://github.com/NVIDIA/TensorRT-LLM/pull/3590) | merged | feat: trtllm-serve multimodal support | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-04-25 | [#3383](https://github.com/NVIDIA/TensorRT-LLM/pull/3383) | merged | feat: llama4 multimodal input processor | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-05-01 | [#3855](https://github.com/NVIDIA/TensorRT-LLM/pull/3855) | merged | feat: Add multimodal embedding field in LlmRequest | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-05-15 | [#3757](https://github.com/NVIDIA/TensorRT-LLM/pull/3757) | merged | feat: enhance trtllm serve multimodal | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-06-03 | [#4506](https://github.com/NVIDIA/TensorRT-LLM/pull/4506) | merged | [TRTLLM-5053] Refactoring and Unifying the Multimodal input preparation | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-06-07 | [#4632](https://github.com/NVIDIA/TensorRT-LLM/pull/4632) | merged | chore: Change the type annotations of input_ids and position_ids to int32. | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-06-09 | [#4799](https://github.com/NVIDIA/TensorRT-LLM/pull/4799) | merged | feat: add HyperCLOVAX-SEED-Vision support in refactored way | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-06-09 | [#4145](https://github.com/NVIDIA/TensorRT-LLM/pull/4145) | merged | [TRTLLM-5007][feat] Add multimodal hashing support (image hashing) | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-07-08 | [#5522](https://github.com/NVIDIA/TensorRT-LLM/pull/5522) | merged | feat: add MultimodalParams & putting all multimodal params into it and refactor HyperCLOVAX & Qwen2/2.5-VL | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-07-09 | [#5029](https://github.com/NVIDIA/TensorRT-LLM/pull/5029) | merged | [NVBUG-5304516/5319741]Qwen2.5VL FP8 support | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-07-09 | [#5747](https://github.com/NVIDIA/TensorRT-LLM/pull/5747) | merged | Update transformers to 4.53.0 | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-07-21 | [#5444](https://github.com/NVIDIA/TensorRT-LLM/pull/5444) | merged | [TRTLLM-5059][feat] Add KV cache reuse support for multimodal models | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-07-23 | [#5994](https://github.com/NVIDIA/TensorRT-LLM/pull/5994) | merged | chore: set default device to cpu on Multimodal models | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-07-31 | [#6004](https://github.com/NVIDIA/TensorRT-LLM/pull/6004) | merged | [PERF] Move calculation Qwen2-VL's rotary_cos_sin to LLM worker process | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-08-13 | [#6497](https://github.com/NVIDIA/TensorRT-LLM/pull/6497) | merged | [None][fix] Refactoring input prep to allow out-of-tree models | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-08-20 | [#6743](https://github.com/NVIDIA/TensorRT-LLM/pull/6743) | merged | [TRTLLM-7326][feat] Add standalone multimodal encoder | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-09-04 | [#7360](https://github.com/NVIDIA/TensorRT-LLM/pull/7360) | merged | [TRTLLM-7410][feat] Support hashing and KV cache reuse for videos | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-09-07 | [#7280](https://github.com/NVIDIA/TensorRT-LLM/pull/7280) | merged | [TRTLLM-7440][fix] Split `fused_input_embed` to separate out host sync | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-09-15 | [#6843](https://github.com/NVIDIA/TensorRT-LLM/pull/6843) | merged | [TRTLLM-6903][feat] Support chunked prefill for multimodal models | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-09-22 | [#7250](https://github.com/NVIDIA/TensorRT-LLM/pull/7250) | merged | [TRTLLM-7385][feat] Optimize Qwen2/2.5-VL performance | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` |
| 2025-10-13 | [#8057](https://github.com/NVIDIA/TensorRT-LLM/pull/8057) | merged | [https://nvbugs/5547434][fix] Fix Qwen2.5-VL device_path error | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-10-16 | [#7539](https://github.com/NVIDIA/TensorRT-LLM/pull/7539) | merged | [TRTLLM-6780][fix] Add multimodal data to dummy requests during memory profiling | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-10-24 | [#8528](https://github.com/NVIDIA/TensorRT-LLM/pull/8528) | merged | [TRTLLM-8737][feat] Support media_io_kwargs on trtllm-serve | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-10-29 | [#8498](https://github.com/NVIDIA/TensorRT-LLM/pull/8498) | merged | [https://nvbugs/5596377][fix] Fix mm dummy calculation | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-10-29 | [#8680](https://github.com/NVIDIA/TensorRT-LLM/pull/8680) | merged | [https://nvbugs/5549829][fix] Qwen2.5-VL TP > 1 + Quantized weight load fix | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` |
| 2025-11-03 | [#8453](https://github.com/NVIDIA/TensorRT-LLM/pull/8453) | merged | [TRTLLM-6928][fix] Refactor multimodal unittest | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-11-04 | [#8705](https://github.com/NVIDIA/TensorRT-LLM/pull/8705) | merged | [None][fix] InputProcessor config naming convention fix | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-11-20 | [#8916](https://github.com/NVIDIA/TensorRT-LLM/pull/8916) | merged | [None][fix] Multimodal InputProcessor dummy builder fix | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-12-16 | [#9689](https://github.com/NVIDIA/TensorRT-LLM/pull/9689) | merged | [TRTLLM-8310][feat] Add Qwen3-VL-MoE | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` |
| 2025-12-22 | [#9758](https://github.com/NVIDIA/TensorRT-LLM/pull/9758) | merged | [TRTLLM-9409][feat] Pass MRoPE tensors for EPD disagg | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2025-12-31 | [#9060](https://github.com/NVIDIA/TensorRT-LLM/pull/9060) | merged | [None][feat] support Qwen3-VL dense model in pytorch backend | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-01-08 | [#10470](https://github.com/NVIDIA/TensorRT-LLM/pull/10470) | merged | [None][feat] EPD for Qwen3 VL | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` |
| 2026-01-09 | [#10435](https://github.com/NVIDIA/TensorRT-LLM/pull/10435) | merged | [None][fix] Enable AttentionDP on Qwen3-VL and fix test | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-01-28 | [#10962](https://github.com/NVIDIA/TensorRT-LLM/pull/10962) | merged | [https://nvbugs/5835925][fix] Add EPD disagg support for Qwen3 VL MoE | `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` |
| 2026-01-30 | [#11065](https://github.com/NVIDIA/TensorRT-LLM/pull/11065) | merged | [None][fix] Add missing absolute pe in Qwen3-VL Vision Encoder | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-02-03 | [#11134](https://github.com/NVIDIA/TensorRT-LLM/pull/11134) | merged | [https://nvbugs/5854419][fix] Fix Qwen3-VL-Dense/MoE accuracy drop | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` |
| 2026-02-12 | [#11264](https://github.com/NVIDIA/TensorRT-LLM/pull/11264) | merged | [TRTLLM-10858][feat] Multi-image support for EPD disagg | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-02-26 | [#11573](https://github.com/NVIDIA/TensorRT-LLM/pull/11573) | merged | [https://nvbugs/5911143][fix] add async worker to MTP/Eagle3 sampler,… | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-03-03 | [#11805](https://github.com/NVIDIA/TensorRT-LLM/pull/11805) | merged | [https://nvbugs/5938603][fix] Fix E/PD disagg chunked prefill bug | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-04-04 | [#12336](https://github.com/NVIDIA/TensorRT-LLM/pull/12336) | merged | [TRTLLM-11523][feat] Handle different chat template types | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` |
| 2026-04-09 | [#12284](https://github.com/NVIDIA/TensorRT-LLM/pull/12284) | merged | [None][fix] Fix VLM guided decoding startup crash due to missing vocab_size_padded property | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-04-30 | [#12944](https://github.com/NVIDIA/TensorRT-LLM/pull/12944) | merged | [TRTLLM-11951][feat] Chunked prefill for non-contiguous multimodal data + preproc fixes | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` |
| 2026-05-07 | [#12829](https://github.com/NVIDIA/TensorRT-LLM/pull/12829) | merged | [None][feat] Upgrade transformers dependency to 5.3.0 | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` |
| 2026-05-15 | [#13994](https://github.com/NVIDIA/TensorRT-LLM/pull/13994) | merged | [None][feat] Upgrade transformers dependency to 5.5.3 | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` |
| 2026-05-21 | [#12873](https://github.com/NVIDIA/TensorRT-LLM/pull/12873) | merged | [None][feat] EXAONE-4.5 Support | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-05-21 | [#14164](https://github.com/NVIDIA/TensorRT-LLM/pull/14164) | merged | [TRTLLM-12500][feat] Add support for Qwen3.5 VL MoE - REVERTED by #14599 | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-05-23 | [#14465](https://github.com/NVIDIA/TensorRT-LLM/pull/14465) | merged | [None][feat] Revert Add support for Qwen3.5 VL MoE (#14164) | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-05-27 | [#12851](https://github.com/NVIDIA/TensorRT-LLM/pull/12851) | merged | [None][fix] Exclude Qwen3 VL vision model from quantization | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-05-30 | [#14370](https://github.com/NVIDIA/TensorRT-LLM/pull/14370) | merged | [TRTLLM-12535][chore] Refactor fast path (token ID space) preprocessing logic out to the input preprocessor methods only | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-06-03 | [#14766](https://github.com/NVIDIA/TensorRT-LLM/pull/14766) | merged | [None][fix] Fix config sharing issue for Qwen3-VL | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-06-09 | [#13864](https://github.com/NVIDIA/TensorRT-LLM/pull/13864) | merged | [TRTLLM-12467][feat] EPD improvements | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-06-11 | [#14832](https://github.com/NVIDIA/TensorRT-LLM/pull/14832) | merged | [None][fix] Install processor-output validation filter at module import | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-06-13 | [#11943](https://github.com/NVIDIA/TensorRT-LLM/pull/11943) | merged | [TRTLLM-12427][perf] Qwen2.5/3/3.5-VL Performance Optimization | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` |
| 2026-06-16 | [#14702](https://github.com/NVIDIA/TensorRT-LLM/pull/14702) | merged | [None][feat] Qwen3-VL: support per-request mm_processor_kwargs | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` |
| 2026-06-30 | [#15117](https://github.com/NVIDIA/TensorRT-LLM/pull/15117) | merged | [None][feat] Cosmos3 reasoner only support | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-07-01 | [#13503](https://github.com/NVIDIA/TensorRT-LLM/pull/13503) | merged | [TRTLLM-8997][feat] Add encoder_max_batch_size & encoder_max_num_tokens and deterministic dummy sizing | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-07-01 | [#14384](https://github.com/NVIDIA/TensorRT-LLM/pull/14384) | merged | [None][perf] Eliminate torch.where host sync in multimodal fuse_input_embeds path | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` |
| 2026-07-04 | [#14599](https://github.com/NVIDIA/TensorRT-LLM/pull/14599) | merged | [TRTLLM-12500][feat] Add support for Qwen3.5 VL MoE (with the MTP fixes) | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-07-07 | [#15598](https://github.com/NVIDIA/TensorRT-LLM/pull/15598) | merged | [None][perf] Improve Qwen3-VL Preprocessing Perf | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` |
| 2026-07-07 | [#15249](https://github.com/NVIDIA/TensorRT-LLM/pull/15249) | merged | [TRTLLM-13383][feat] Add support for Qwen3.5 VL Dense | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-07-08 | [#15997](https://github.com/NVIDIA/TensorRT-LLM/pull/15997) | merged | [None][fix] Fix Qwen2-VL Transformers 5 compatibility | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-07-15 | [#16250](https://github.com/NVIDIA/TensorRT-LLM/pull/16250) | merged | [https://nvbugs/6405760][fix] Do not load the multimodal encoder for text-only trtllm-bench runs | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-07-17 | [#15852](https://github.com/NVIDIA/TensorRT-LLM/pull/15852) | merged | [None][feat] Qwen3-VL: support mixed image+video modality requests | `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-07-21 | [#16537](https://github.com/NVIDIA/TensorRT-LLM/pull/16537) | merged | [https://nvbugs/6395830][fix] Qwen-VL mRoPE: move seq-slot delta cach… | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-07-22 | [#16069](https://github.com/NVIDIA/TensorRT-LLM/pull/16069) | merged | [https://nvbugs/6422318][fix] Cast cos_sin_cache to float32 at cat-time to satisfy flashinfer's contract… | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-07-27 | [#16337](https://github.com/NVIDIA/TensorRT-LLM/pull/16337) | merged | [None][feat] Generic Mixed Modality Support | `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-07-29 | [#16944](https://github.com/NVIDIA/TensorRT-LLM/pull/16944) | merged | [None][fix] Keep MRoPE delta read slots dense across mixed batches | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-07-31 | [#16662](https://github.com/NVIDIA/TensorRT-LLM/pull/16662) | merged | [None][feat] Enable MM encoder cache on Qwen3.x and Gemma4 VLMs | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-07-31 | [#16642](https://github.com/NVIDIA/TensorRT-LLM/pull/16642) | merged | [TRTLLM-14497][feat] Add BF16/FP8 refit for qwen3.5_397b | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-08-04 | [#16568](https://github.com/NVIDIA/TensorRT-LLM/pull/16568) | merged | [https://nvbugs/6442073][fix] Enforce a fixed max_seq_len for Qwen's AttentionOp caching purposes | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-08-05 | [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290) | merged | [TRTLLM-13696][test] Part2.2: Migrate CPU only tests - generic, models, disagg | `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-08-17 | [#16051](https://github.com/NVIDIA/TensorRT-LLM/pull/16051) | merged | [TRTLLM-13023][feat] Enforce multimodal encoder runtime budgets with budgeted output storage | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-08-18 | [#17777](https://github.com/NVIDIA/TensorRT-LLM/pull/17777) | merged | [TRTLLM-14957][refactor] split the MoE base class by responsibility and converge the loader owner gate | `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` |
| 2026-08-27 | [#17827](https://github.com/NVIDIA/TensorRT-LLM/pull/17827) | merged | [TRTLLM-15108][test] clean obsolete qwen tests | `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py`, `tensorrt_llm/inputs/multimodal.py` |
| 2026-08-30 | [#17952](https://github.com/NVIDIA/TensorRT-LLM/pull/17952) | merged | [TRTLLM-14843][chore] Establish _torch/moe/ and relocate MoE modules, custom ops, and communication | `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` |
| 2026-09-04 | [#18585](https://github.com/NVIDIA/TensorRT-LLM/pull/18585) | merged | [None][feat] add Qwen3.8-Flash-Next support | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-09-05 | [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968) | merged | [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-09-09 | [#18784](https://github.com/NVIDIA/TensorRT-LLM/pull/18784) | merged | [TRTLLM-15757][refactor] Land the ModelRunner contract with the no-KVCache families | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-09-24 | [#19028](https://github.com/NVIDIA/TensorRT-LLM/pull/19028) | merged | [None][chore] BREAKING: Remove AutoDeploy from TensorRT-LLM | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-10-08 | [#19892](https://github.com/NVIDIA/TensorRT-LLM/pull/19892) | merged | [None][fix] route Qwen3.6/3.8 VLM checkpoints to the generic Qwen3.5 VLM wrapper | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-10-08 | [#19896](https://github.com/NVIDIA/TensorRT-LLM/pull/19896) | merged | [TRTLLM-15762][refactor] Migrate decoder execution and private resources into the runner family | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-10-11 | [#19797](https://github.com/NVIDIA/TensorRT-LLM/pull/19797) | merged | [None][perf] use GEMM patch projection and reuse fused QKV in Qwen vision encoders | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` |
| 2026-10-16 | [#19867](https://github.com/NVIDIA/TensorRT-LLM/pull/19867) | merged | [None][chore] Remove is_first_draft dead code | `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`, `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` |
| 2026-10-21 | [#20253](https://github.com/NVIDIA/TensorRT-LLM/pull/20253) | merged | [TRTLLM-17054][refactor] Remove obsolete warmup paths and test-only runtime switches | `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`, `tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py` |
| 2026-10-23 | [#20307](https://github.com/NVIDIA/TensorRT-LLM/pull/20307) | merged | [None][feat] Add Cosmos3-Edge Reasoner support | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-10-24 | [#20270](https://github.com/NVIDIA/TensorRT-LLM/pull/20270) | merged | [TRTLLM-15763][refactor] Narrow the runner surface, slim engine state, and make the engine's executor interface explicit | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-10-25 | [#20213](https://github.com/NVIDIA/TensorRT-LLM/pull/20213) | merged | [None][perf] enable Qwen3.*-VL encoder CUDA graphs via shared setup | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-10-26 | [#20391](https://github.com/NVIDIA/TensorRT-LLM/pull/20391) | merged | [TRTLLM-14477][refactor] unify multimodal request data and item metadata | `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` |
| 2026-10-27 | [#20996](https://github.com/NVIDIA/TensorRT-LLM/pull/20996) | merged | [TRTLLM-15765][refactor] Remove the ModelEngine ABC and settle the executor interface | `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`, `tensorrt_llm/_torch/models/modeling_multimodal_encoder.py` |
| 2026-10-27 | [#20932](https://github.com/NVIDIA/TensorRT-LLM/pull/20932) | merged | [None][perf] Qwen: one-launch vision RoPE and batched mRoPE prep | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` |
| 2026-10-30 | [#20764](https://github.com/NVIDIA/TensorRT-LLM/pull/20764) | merged | [TRTLLM-14892][feat] Qualify the Qwen3.5 dense vision-language root for MX | `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-11-01 | [#20815](https://github.com/NVIDIA/TensorRT-LLM/pull/20815) | merged | [None][perf] Qwen3.5 GB300: upstream the AgentX side-branch optimizations | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-11-01 | [#21037](https://github.com/NVIDIA/TensorRT-LLM/pull/21037) | merged | [None][perf] Bound OpenEngine image preparation and reuse prefill state | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-11-02 | [#21339](https://github.com/NVIDIA/TensorRT-LLM/pull/21339) | merged | [None][chore] Reject per-layer KV-head configs in the generic HF weight mapper | `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` |
| 2026-11-04 | [#20973](https://github.com/NVIDIA/TensorRT-LLM/pull/20973) | merged | [None][perf] Move vision pixel normalization from CPU to GPU | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-11-06 | [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703) | merged | [TRTLLM-16725][refactor] BREAKING: Use a string enum for checkpoint formats and simplify checkpoint I/O helpers | `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` |
| 2026-11-13 | [#20497](https://github.com/NVIDIA/TensorRT-LLM/pull/20497) | merged | [#20138][fix] Preserve Qwen3-VL video layout across E/PD | `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-11-16 | [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802) | merged | [None][feat] Let users choose the attention backend for each multimodal encoder | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` |
| 2026-11-17 | [#22320](https://github.com/NVIDIA/TensorRT-LLM/pull/22320) | merged | [None][test] Reduce CPU L0 duplicate cases and pytest launches | `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-11-19 | [#22442](https://github.com/NVIDIA/TensorRT-LLM/pull/22442) | merged | [TRTLLM-17964][test] Mark -k-hidden modeling/multimodal and follow-up unit tests cpu_only (batch #19) | `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py` |
| 2026-11-22 | [#22328](https://github.com/NVIDIA/TensorRT-LLM/pull/22328) | merged | [None][fix] BREAKING: Fix wrong Qwen-VL image positions (mRoPE) with image embeddings by passing the image grid | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-11-23 | [#22646](https://github.com/NVIDIA/TensorRT-LLM/pull/22646) | merged | [None][fix] Tie lm_head for Qwen2-VL/Qwen2.5-VL checkpoints with tied word embeddings | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` |
| 2026-11-25 | [#22561](https://github.com/NVIDIA/TensorRT-LLM/pull/22561) | merged | [https://nvbugs/7081623][fix] Key attached multimodal embeddings for KV cache reuse | `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tensorrt_llm/inputs/multimodal_data.py` |
| 2026-11-25 | [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334) | merged | [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-11-27 | [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333) | merged | [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` |
| 2026-11-30 | [#17330](https://github.com/NVIDIA/TensorRT-LLM/pull/17330) | merged | [TRTLLM-8312][feat] Add multimodal encoder DP | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-12-01 | [#21052](https://github.com/NVIDIA/TensorRT-LLM/pull/21052) | merged | [TRTLLM-13419][perf] Batch multimodal encoder inputs across requests | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-12-04 | [#22847](https://github.com/NVIDIA/TensorRT-LLM/pull/22847) | merged | [TRTLLM-17998][feat] Precomputed Qwen-VL video embeddings | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` |
| 2026-12-09 | [#22635](https://github.com/NVIDIA/TensorRT-LLM/pull/22635) | merged | [TRTLLM-18000][feat] Accept precomputed prompt_embeds on the PyTorch backend | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-12-09 | [#23476](https://github.com/NVIDIA/TensorRT-LLM/pull/23476) | merged | [None][feat] Add Qwen4-35B-A3B model support and RTX PRO 6000 recipes | `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-12-11 | [#23620](https://github.com/NVIDIA/TensorRT-LLM/pull/23620) | merged | [None][fix] Preserve Qwen4 structured content parts and native token-ID multimodal expansion | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py` |
| 2026-12-12 | [#23666](https://github.com/NVIDIA/TensorRT-LLM/pull/23666) | merged | [None][test] Remove outdated and orphaned PyTorch modeling unit tests | `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-12-14 | [#22950](https://github.com/NVIDIA/TensorRT-LLM/pull/22950) | merged | [None][fix] Release the encoder's exported embedding handles when EPD prefill rejects a request before opening them | `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tensorrt_llm/inputs/multimodal.py`, `tensorrt_llm/llmapi/llm.py` |
| 2026-12-14 | [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) | merged | [None][test] Enable Pyrefly missing-attribute checks in tests | `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py` |
| 2026-12-15 | [#22450](https://github.com/NVIDIA/TensorRT-LLM/pull/22450) | merged | [TRTLLM-17780][feat] Add MultimodalModelForCausalLM for Modeling V2 vision-language models | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-12-16 | [#23069](https://github.com/NVIDIA/TensorRT-LLM/pull/23069) | merged | [#23066][perf] Reuse the next image and video positions in Qwen-VL mRoPE preprocessing | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_qwen2vl_mrope.py` |
| 2026-12-17 | [#22831](https://github.com/NVIDIA/TensorRT-LLM/pull/22831) | merged | [#20141][fix] Share one video frame plan between the loader and the model processor | `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` |
| 2026-12-17 | [#23036](https://github.com/NVIDIA/TensorRT-LLM/pull/23036) | merged | [https://nvbugs/6858509][fix] Fail only the media request on workers without a multimodal encoder | `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |
| 2026-12-23 | [#24431](https://github.com/NVIDIA/TensorRT-LLM/pull/24431) | merged | [None][fix] Resolve Pyrefly diagnostics in production Python code | `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py` |

## Per-PR Diff Audit Cards

### PR #2978 - Update TensorRT-LLM

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/2978
- Status/date: merged / 2025-03-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `2631f21089f2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1780 files, +12849887/-9875691, 59208 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` added +420/-0 (420 lines); hunks: -0,0 +1,420; symbols: get_rope_index, Qwen2VLInputProcessor, __init__, _post_init_, touching `get_rope_index, Qwen2VLInputProcessor, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` added +420/-0 (420 lines); hunks: -0,0 +1,420; symbols: get_rope_index, Qwen2VLInputProcessor, __init__, _post_init_
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -0,0 +1,420 @@
+import copy
+from typing import Any, Dict, List, Optional, Tuple
+import torch
+from transformers import (AutoProcessor, PretrainedConfig, PreTrainedModel,
+                          Qwen2VLConfig, Qwen2VLForConditionalGeneration)
+from ...functional import RopeEmbeddingUtils, RotaryScalingType
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` added +420/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3156 - feat: Add Qwen2.5-VL and refactor Qwen2-VL

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3156
- Status/date: merged / 2025-04-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `943218b54a3f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +196/-128, 526 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +156/-120 (276 lines); hunks: -2,8 +2,9; -17,74 +18,103; symbols: get_rope_index, Qwen2VLInputProcessorBase, __init__, get_model_class, touching `get_rope_index, Qwen2VLInputProcessorBase, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +156/-120 (276 lines); hunks: -2,8 +2,9; -17,74 +18,103; symbols: get_rope_index, Qwen2VLInputProcessorBase, __init__, get_model_class
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -2,8 +2,9 @@
-from transformers import (AutoProcessor, PretrainedConfig, PreTrainedModel,
-                          Qwen2VLConfig, Qwen2VLForConditionalGeneration)
+from transformers import (AutoProcessor, AutoTokenizer, PretrainedConfig,
+                          PreTrainedModel, Qwen2_5_VLForConditionalGeneration,
+                          Qwen2VLForConditionalGeneration)
@@ -17,74 +18,103 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +156/-120
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3490 - feat: adding multimodal (only image for now) support in trtllm-bench

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3490
- Status/date: merged / 2025-04-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `ff3b74104514`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 63 files, +704/-259, 1687 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-4 (5 lines); hunks: -437,10 +437,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-4 (5 lines); hunks: -437,10 +437,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -437,10 +437,7 @@ def forward(
-        logger.debug(
-            f"output_ids: {(output_prob if output_prob.dim() == 2 else output_prob.unsqueeze(0)).argmax(dim=1).tolist()}"
-        )
-        logger.info(f'output shape: {output_prob.shape}')
+        logger.debug(f'output shape: {output_prob.shape}')
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3590 - feat: trtllm-serve multimodal support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3590
- Status/date: merged / 2025-04-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `5460d18b1019`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +665/-41, 827 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -312,7 +312,7 @@ def __call__(; symbols: __call__, touching `__call__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -312,7 +312,7 @@ def __call__(; symbols: __call__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -312,7 +312,7 @@ def __call__(
-                        inputs.get("multi_modal_data"), inputs.get("mm_processor_kwargs", {})
+                        inputs.get("multi_modal_data", {}), inputs.get("mm_processor_kwargs", {})
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3383 - feat: llama4 multimodal input processor

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3383
- Status/date: merged / 2025-04-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `362a8272f80f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +147/-33, 359 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-1 (3 lines); hunks: -417,7 +417,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-1 (3 lines); hunks: -417,7 +417,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -417,7 +417,8 @@ def forward(
-        input_ids, input_embeds = fuse_input_embeds(self, input_ids, mm_embed)
+        input_ids, input_embeds = fuse_input_embeds(self.llm.model.embed_tokens,
+                                                    input_ids, mm_embed)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3855 - feat: Add multimodal embedding field in LlmRequest

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3855
- Status/date: merged / 2025-05-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `7dbe61868376`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +290/-164, 1086 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -336,7 +336,7 @@ def __call__(; symbols: __call__, touching `__call__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -336,7 +336,7 @@ def __call__(; symbols: __call__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -336,7 +336,7 @@ def __call__(
-            "prompt_tuning_config": [mm_features, None, None],
+            "mm_embedding": mm_features,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3757 - feat: enhance trtllm serve multimodal

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3757
- Status/date: merged / 2025-05-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `c6e2111f4ed7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +617/-147, 1068 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-6 (14 lines); hunks: -318,12 +318,14 @@ def __call__(; symbols: __call__, touching `__call__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-6 (14 lines); hunks: -318,12 +318,14 @@ def __call__(; symbols: __call__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -318,12 +318,14 @@ def __call__(
-        mm_features = self._process(
-            processed_inputs.get('pixel_values', None),
-            processed_inputs.get('pixel_values_videos', None),
-            processed_inputs.get('image_grid_thw', None),
-            processed_inputs.get('video_grid_thw', None))
+        if mm_data:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-6
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4506 - [TRTLLM-5053] Refactoring and Unifying the Multimodal input preparation

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4506
- Status/date: merged / 2025-06-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `d0eb47d33a71`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +418/-391, 1116 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-2 (4 lines); hunks: -445,12 +445,12 @@ def forward(; symbols: forward, Qwen2VLModel, Qwen2_5_VLModel, touching `forward, Qwen2VLModel, Qwen2_5_VLModel`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-2 (4 lines); hunks: -445,12 +445,12 @@ def forward(; symbols: forward, Qwen2VLModel, Qwen2_5_VLModel
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -445,12 +445,12 @@ def forward(
-@register_input_processor(Qwen2VLInputProcessor)
+@register_input_processor(Qwen2VLInputProcessor, model_type="qwen2_vl")
-@register_input_processor(Qwen2_5_VLInputProcessor)
+@register_input_processor(Qwen2_5_VLInputProcessor, model_type="qwen2_5_vl")
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4632 - chore: Change the type annotations of input_ids and position_ids to int32.

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4632
- Status/date: merged / 2025-06-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `f414a079ad84`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +120/-120, 809 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-5 (10 lines); hunks: -44,7 +44,7 @@ def get_model_class(cls) -> type[PreTrainedModel]:; -256,7 +256,7 @@ def _process(self, pixel_values: torch.Tensor,; symbols: get_model_class, get_rope_index, _process, _postprocess, touching `get_model_class, get_rope_index, _process`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-5 (10 lines); hunks: -44,7 +44,7 @@ def get_model_class(cls) -> type[PreTrainedModel]:; -256,7 +256,7 @@ def _process(self, pixel_values: torch.Tensor,; symbols: get_model_class, get_rope_index, _process, _postprocess
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -44,7 +44,7 @@ def get_model_class(cls) -> type[PreTrainedModel]:
-        input_ids: Optional[torch.LongTensor] = None,
+        input_ids: Optional[torch.IntTensor] = None,
@@ -256,7 +256,7 @@ def _process(self, pixel_values: torch.Tensor,
-    def _postprocess(self, input_ids: torch.LongTensor) -> torch.LongTensor:
+    def _postprocess(self, input_ids: torch.IntTensor) -> torch.IntTensor:
@@ -269,7 +269,7 @@ def _postprocess(self, input_ids: torch.LongTensor) -> torch.LongTensor:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-5
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4799 - feat: add HyperCLOVAX-SEED-Vision support in refactored way

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4799
- Status/date: merged / 2025-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `8b4104d34ab5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +1060/-72, 1528 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +22/-10 (32 lines); hunks: -20,12 +20,18; -230,10 +236,18 @@ def _post_init_(self):; symbols: Qwen2VLInputProcessorBase, __init__, _post_init_, _preprocess, touching `Qwen2VLInputProcessorBase, __init__, _post_init_`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +22/-10 (32 lines); hunks: -20,12 +20,18; -230,10 +236,18 @@ def _post_init_(self):; symbols: Qwen2VLInputProcessorBase, __init__, _post_init_, _preprocess
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -20,12 +20,18 @@
-    def __init__(self, model_path: str, model_config: PretrainedConfig,
-                 tokenizer: AutoTokenizer):
+    def __init__(self,
+                 model_path: str,
+                 model_config: PretrainedConfig,
+                 tokenizer: AutoTokenizer,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +22/-10
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4145 - [TRTLLM-5007][feat] Add multimodal hashing support (image hashing)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4145
- Status/date: merged / 2025-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `f70815c94533`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +879/-151, 1767 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-0 (33 lines); hunks: -5,6 +5,7; -234,6 +235,38 @@ def _post_init_(self):; symbols: _post_init_, get_num_tokens_per_image, _preprocess, touching `_post_init_, get_num_tokens_per_image, _preprocess`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-0 (33 lines); hunks: -5,6 +5,7; -234,6 +235,38 @@ def _post_init_(self):; symbols: _post_init_, get_num_tokens_per_image, _preprocess
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -5,6 +5,7 @@
+from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
@@ -234,6 +235,38 @@ def _post_init_(self):
+    def get_num_tokens_per_image(
+        self,
+        *,
+        image_width: int,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5522 - feat: add MultimodalParams & putting all multimodal params into it and refactor HyperCLOVAX & Qwen2/2.5-VL

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/5522
- Status/date: merged / 2025-07-08
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `5bc3a15f1009`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +792/-304, 1612 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +213/-78 (291 lines); hunks: -1,12 +1,15; -18,6 +21,8; symbols: Qwen2VLInputProcessorBase, __init__, get_model_class, get_rope_index, touching `Qwen2VLInputProcessorBase, __init__, get_model_class`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +213/-78 (291 lines); hunks: -1,12 +1,15; -18,6 +21,8; symbols: Qwen2VLInputProcessorBase, __init__, get_model_class, get_rope_index
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1,12 +1,15 @@
-from typing import Any, Dict, List, Optional, Tuple
+import os
+from typing import Any, Dict, List, Optional, Tuple, Union
+from tensorrt_llm.inputs.multimodal import MultimodalParams
@@ -18,6 +21,8 @@
+DISAGG = os.getenv('TLLM_MULTIMODAL_DISAGGREGATED', '0') == '1'
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +213/-78
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5029 - [NVBUG-5304516/5319741]Qwen2.5VL FP8 support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/5029
- Status/date: merged / 2025-07-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `74dca0aa7bfb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +373/-106, 864 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0 (4 lines); hunks: -598,6 +598,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0 (4 lines); hunks: -598,6 +598,10 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -598,6 +598,10 @@ def forward(
+        if 'mrope_position_deltas' in kwargs:
+            mrope_config['mrope_position_deltas'] = kwargs[
+                'mrope_position_deltas']
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5747 - Update transformers to 4.53.0

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/5747
- Status/date: merged / 2025-07-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `3f7cedec7c30`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +66/-40, 230 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0 (4 lines); hunks: -179,6 +179,8 @@ def get_rope_index(; -273,6 +275,8 @@ def _preprocess(self, text: dict[str, any], mm_data: dict[st...; symbols: get_rope_index, _preprocess, touching `get_rope_index, _preprocess`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0 (4 lines); hunks: -179,6 +179,8 @@ def get_rope_index(; -273,6 +275,8 @@ def _preprocess(self, text: dict[str, any], mm_data: dict[st...; symbols: get_rope_index, _preprocess
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -179,6 +179,8 @@ def get_rope_index(
+                    if isinstance(second_per_grid_t, torch.Tensor):
+                        second_per_grid_t = second_per_grid_t.item()
@@ -273,6 +275,8 @@ def _preprocess(self, text: dict[str, any], mm_data: dict[str, any],
+            # transformers=4.53.1 does not support GPU video tensors in Qwen2VL processor.
+            videos = [[frame.to("cpu") for frame in video] for video in videos]
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5444 - [TRTLLM-5059][feat] Add KV cache reuse support for multimodal models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/5444
- Status/date: merged / 2025-07-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `7381f1dba780`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +716/-12, 862 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-1 (5 lines); hunks: -18,7 +18,8; -601,6 +602,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-1 (5 lines); hunks: -18,7 +18,8; -601,6 +602,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -18,7 +18,8 @@
-from .modeling_multimodal_utils import fuse_input_embeds
+from .modeling_multimodal_utils import (find_uncached_mm_embeds,
+                                        fuse_input_embeds)
@@ -601,6 +602,8 @@ def forward(
+            mm_embeds = find_uncached_mm_embeds(
+                mm_embeds, multimodal_params[:num_context_requests])
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5994 - chore: set default device to cpu on Multimodal models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/5994
- Status/date: merged / 2025-07-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `83c3ed128b24`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +23/-36, 170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-5 (8 lines); hunks: -34,9 +34,7 @@ def __init__(self,; -226,7 +224,7 @@ def _post_init_(self):; symbols: __init__, _post_init_, __call__, touching `__init__, _post_init_, __call__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-5 (8 lines); hunks: -34,9 +34,7 @@ def __init__(self,; -226,7 +224,7 @@ def _post_init_(self):; symbols: __init__, _post_init_, __call__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -34,9 +34,7 @@ def __init__(self,
-        # TODO: change to True and also change the according test result
-        self.use_fast = False
-        self.device = 'cuda'
+        self.use_fast = True
@@ -226,7 +224,7 @@ def _post_init_(self):
-        self.rotary_cos_sin = torch.from_numpy(rotary_cos_sin).to(self.device)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-5
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #6004 - [PERF] Move calculation Qwen2-VL's rotary_cos_sin to LLM worker process

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6004
- Status/date: merged / 2025-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `25cd4f215eef`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +67/-44, 170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +67/-44 (111 lines); hunks: -10,6 +10,7; -41,7 +42,6 @@ def __init__(self,; symbols: __init__, get_rope_index, _post_init_, get_num_tokens_per_image, touching `__init__, get_rope_index, _post_init_`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +67/-44 (111 lines); hunks: -10,6 +10,7; -41,7 +42,6 @@ def __init__(self,; symbols: __init__, get_rope_index, _post_init_, get_num_tokens_per_image
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -10,6 +10,7 @@
+from ..._utils import nvtx_range_debug
@@ -41,7 +42,6 @@ def __init__(self,
-        self._post_init_()
@@ -217,22 +217,6 @@ def get_rope_index(
-    def _post_init_(self):
-        _, rotary_cos_sin = RopeEmbeddingUtils.create_sinusoidal_positions_for_attention_plugin(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +67/-44
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #6497 - [None][fix] Refactoring input prep to allow out-of-tree models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6497
- Status/date: merged / 2025-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `2923eb88a1a7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +747/-162, 1289 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +21/-3 (24 lines); hunks: -12,7 +12,9; -645,7 +647,16 @@ def forward(; symbols: forward, Qwen2VLModel, __init__, Qwen2_5_VLModel, touching `forward, Qwen2VLModel, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +21/-3 (24 lines); hunks: -12,7 +12,9; -645,7 +647,16 @@ def forward(; symbols: forward, Qwen2VLModel, __init__, Qwen2_5_VLModel
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -12,7 +12,9 @@
-from ...inputs import (ExtraProcessedInputs, InputProcessor, TextPrompt,
+from ...inputs import (ExtraProcessedInputs, InputProcessor,
+                       MultimodalPlaceholderMetadata,
+                       MultimodalPlaceholderPlacement, TextPrompt,
@@ -645,7 +647,16 @@ def forward(
-@register_input_processor(Qwen2VLInputProcessorBase, model_type="qwen2_vl")
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +21/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #6743 - [TRTLLM-7326][feat] Add standalone multimodal encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6743
- Status/date: merged / 2025-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `ce538326102e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +1499/-46, 2137 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +21/-8 (29 lines); hunks: -3,6 +3,7; -23,7 +24,7; symbols: __call__, Qwen2VisionModelBase, __init__, touching `__call__, Qwen2VisionModelBase, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +21/-8 (29 lines); hunks: -3,6 +3,7; -23,7 +24,7; symbols: __call__, Qwen2VisionModelBase, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -3,6 +3,7 @@
+import torch.nn as nn
@@ -23,7 +24,7 @@
-from .modeling_utils import register_auto_model
+from .modeling_utils import register_auto_model, register_vision_encoder
@@ -309,7 +310,8 @@ def __call__(
-            return fused_input_ids.to(torch.int32).tolist(), {}
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +21/-8
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7360 - [TRTLLM-7410][feat] Support hashing and KV cache reuse for videos

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/7360
- Status/date: merged / 2025-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `08a0e06621f2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +323/-84, 598 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +6/-36 (42 lines); hunks: -7,14 +7,13; -29,7 +28,7; symbols: Qwen2VLInputProcessorBase, __init__, get_rope_index, touching `Qwen2VLInputProcessorBase, __init__, get_rope_index`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +6/-36 (42 lines); hunks: -7,14 +7,13; -29,7 +28,7; symbols: Qwen2VLInputProcessorBase, __init__, get_rope_index
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -7,14 +7,13 @@
-from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
-from ...inputs import (ExtraProcessedInputs, InputProcessor,
-                       MultimodalPlaceholderMetadata,
+from ...inputs import (BaseMultimodalInputProcessor, ExtraProcessedInputs,
+                       InputProcessor, MultimodalPlaceholderMetadata,
@@ -29,7 +28,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +6/-36
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7280 - [TRTLLM-7440][fix] Split `fused_input_embed` to separate out host sync

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/7280
- Status/date: merged / 2025-09-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `99b98f1374ce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +331/-47, 530 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-1 (3 lines); hunks: -642,7 +642,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-1 (3 lines); hunks: -642,7 +642,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -642,7 +642,8 @@ def forward(
-                                                    input_ids, mm_embeds)
+                                                    input_ids, mm_embeds,
+                                                    **kwargs)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #6843 - [TRTLLM-6903][feat] Support chunked prefill for multimodal models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6843
- Status/date: merged / 2025-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `47e37755a341`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1241/-354, 1805 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +11/-10 (21 lines); hunks: -21,8 +21,8; -280,7 +280,6 @@ def __call__(; symbols: __call__, forward, touching `__call__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +11/-10 (21 lines); hunks: -21,8 +21,8; -280,7 +280,6 @@ def __call__(; symbols: __call__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -21,8 +21,8 @@
-from .modeling_multimodal_utils import (find_uncached_mm_embeds,
-                                        fuse_input_embeds)
+from .modeling_multimodal_utils import (find_input_mm_embeds, fuse_input_embeds,
+                                        get_multimodal_embeddings)
@@ -280,7 +280,6 @@ def __call__(
-            # Flatten the tensor to get a simple list of integers
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +11/-10
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7250 - [TRTLLM-7385][feat] Optimize Qwen2/2.5-VL performance

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/7250
- Status/date: merged / 2025-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `f77aca9f2cca`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +1615/-287, 2483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +563/-175 (738 lines); hunks: -4,28 +4,83; -242,8 +297,6 @@ def _preprocess(self, text: dict[str, any], mm_data: dict[st...; symbols: process_weights, Qwen2VLInputProcessorBase, _preprocess, _postprocess, touching `process_weights, Qwen2VLInputProcessorBase, _preprocess`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: Qwen2VLHfWeightMapper, filter_weights, touching `Qwen2VLHfWeightMapper, filter_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +563/-175 (738 lines); hunks: -4,28 +4,83; -242,8 +297,6 @@ def _preprocess(self, text: dict[str, any], mm_data: dict[st...; symbols: process_weights, Qwen2VLInputProcessorBase, _preprocess, _postprocess
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: Qwen2VLHfWeightMapper, filter_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -4,28 +4,83 @@
+from torch.nn import functional as F
-                          PreTrainedModel, Qwen2_5_VLForConditionalGeneration,
-                          Qwen2VLForConditionalGeneration)
+                          PreTrainedModel)
+from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
+    Qwen2_5_VisionPatchEmbed, Qwen2_5_VisionRotaryEmbedding,
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py
@@ -0,0 +1,22 @@
+from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import \
+    HfWeightMapper
+from tensorrt_llm._torch.models.modeling_utils import register_mapper
+@register_mapper("HF", "Qwen2VLForConditionalGeneration")
+class Qwen2VLHfWeightMapper(HfWeightMapper):
+    """
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +563/-175; `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` added +22/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8057 - [https://nvbugs/5547434][fix] Fix Qwen2.5-VL device_path error

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8057
- Status/date: merged / 2025-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `9587f099ac64`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-3, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-3 (6 lines); hunks: -979,7 +979,7 @@ def multimodal_data_device_paths(self) -> List[str]:; -1032,12 +1032,12 @@ def multimodal_data_device_paths(self) -> List[str]:; symbols: multimodal_data_device_paths, load_weights, touching `multimodal_data_device_paths, load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-3 (6 lines); hunks: -979,7 +979,7 @@ def multimodal_data_device_paths(self) -> List[str]:; -1032,12 +1032,12 @@ def multimodal_data_device_paths(self) -> List[str]:; symbols: multimodal_data_device_paths, load_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -979,7 +979,7 @@ def multimodal_data_device_paths(self) -> List[str]:
-            "multimodal_embedding", "mrope_config.mrope_position_ids"
+            "multimodal_embedding"
@@ -1032,12 +1032,12 @@ def multimodal_data_device_paths(self) -> List[str]:
-                "multimodal_embedding", "mrope_config.mrope_position_ids"
+                "multimodal_embedding"
-                "multimodal_embedding", "mrope_config.mrope_position_ids"
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7539 - [TRTLLM-6780][fix] Add multimodal data to dummy requests during memory profiling

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/7539
- Status/date: merged / 2025-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `46ee7acb332b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +287/-50, 535 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +90/-8 (98 lines); hunks: -2,8 +2,10; -25,9 +27,11; symbols: process_weights, Qwen2VLInputProcessorBase, __init__, get_rope_index, touching `process_weights, Qwen2VLInputProcessorBase, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +90/-8 (98 lines); hunks: -2,8 +2,10; -25,9 +27,11; symbols: process_weights, Qwen2VLInputProcessorBase, __init__, get_rope_index
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -2,8 +2,10 @@
+import numpy as np
+from PIL import Image
@@ -25,9 +27,11 @@
-from ...inputs import (BaseMultimodalInputProcessor, ExtraProcessedInputs,
-                       InputProcessor, MultimodalPlaceholderMetadata,
+from ...inputs import (BaseDummyInputsBuilder, BaseMultimodalInputProcessor,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +90/-8
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8528 - [TRTLLM-8737][feat] Support media_io_kwargs on trtllm-serve

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8528
- Status/date: merged / 2025-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `2d86d6be4006`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +262/-84, 820 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-5 (13 lines); hunks: -26,7 +26,7; -362,7 +362,11 @@ def get_dummy_prompt(self, input_seq_len: int):; symbols: get_dummy_prompt, _preprocess, __call__, touching `get_dummy_prompt, _preprocess, __call__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-5 (13 lines); hunks: -26,7 +26,7; -362,7 +362,11 @@ def get_dummy_prompt(self, input_seq_len: int):; symbols: get_dummy_prompt, _preprocess, __call__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -26,7 +26,7 @@
-from ..._utils import nvtx_range, nvtx_range_debug
+from ..._utils import nvtx_range
@@ -362,7 +362,11 @@ def get_dummy_prompt(self, input_seq_len: int):
-        videos = mm_data.get("video")
+        video_datas = mm_data.get("video")
+        if video_datas is not None:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-5
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8498 - [https://nvbugs/5596377][fix] Fix mm dummy calculation

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8498
- Status/date: merged / 2025-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `cf8a1d2ef9de`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +90/-116, 312 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-79 (81 lines); hunks: -2,10 +2,8; -31,7 +29,6; symbols: __init__, get_rope_index, get_dummy_text, get_dummy_image, touching `__init__, get_rope_index, get_dummy_text`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-79 (81 lines); hunks: -2,10 +2,8; -31,7 +29,6; symbols: __init__, get_rope_index, get_dummy_text, get_dummy_image
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -2,10 +2,8 @@
-import numpy as np
-from PIL import Image
@@ -31,7 +29,6 @@
-                       default_multimodal_input_loader,
@@ -95,6 +92,8 @@ def __init__(self,
+        super().__init__()
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-79
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8680 - [https://nvbugs/5549829][fix] Qwen2.5-VL TP > 1 + Quantized weight load fix

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8680
- Status/date: merged / 2025-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `bc26f4ce7c31`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +98/-97, 342 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +88/-92 (180 lines); hunks: -1,5 +1,6; -20,6 +21,8; symbols: __init__, __call__, post_config, load_weights, touching `__init__, __call__, post_config`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` modified +10/-5 (15 lines); hunks: -10,13 +10,18 @@ class Qwen2VLHfWeightMapper(HfWeightMapper):; symbols: Qwen2VLHfWeightMapper, filter_weights, preprocess_weights, touching `Qwen2VLHfWeightMapper, filter_weights, preprocess_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +88/-92 (180 lines); hunks: -1,5 +1,6; -20,6 +21,8; symbols: __init__, __call__, post_config, load_weights
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` modified +10/-5 (15 lines); hunks: -10,13 +10,18 @@ class Qwen2VLHfWeightMapper(HfWeightMapper):; symbols: Qwen2VLHfWeightMapper, filter_weights, preprocess_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1,5 +1,6 @@
+import re
@@ -20,6 +21,8 @@
+from tensorrt_llm._torch.models.checkpoints.hf.qwen2vl_weight_mapper import \
+    Qwen2VLHfWeightMapper
@@ -42,7 +45,8 @@
-from .modeling_utils import (ModelConfig, register_auto_model,
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py
@@ -10,13 +10,18 @@ class Qwen2VLHfWeightMapper(HfWeightMapper):
-    def filter_weights(self, prefix: str, weights: dict) -> dict:
+    def preprocess_weights(self, weights: dict) -> dict:
+        """
+        Preprocess weights to remove the 'model.language_model.' and 'model.visual.' prefixes.
+        """
-        language_model_prefix = "model.language_model."
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +88/-92; `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` modified +10/-5
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8453 - [TRTLLM-6928][fix] Refactor multimodal unittest

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8453
- Status/date: merged / 2025-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `f48968b6cca7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +1244/-808, 2503 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-5 (10 lines); hunks: -840,8 +840,13 @@ def __init__(; -947,14 +952,10 @@ def forward(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-5 (10 lines); hunks: -840,8 +840,13 @@ def __init__(; -947,14 +952,10 @@ def forward(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -840,8 +840,13 @@ def __init__(
+        self._supports_sdpa = True
+        if not disabble_fuse_rope:
+            self.init_mrope_embedding(model_config)
@@ -947,14 +952,10 @@ def forward(
-        logger.debug(
-            f"num_context_requests: {num_context_requests}, num_generation_requests: {num_generation_requests}"
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-5
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8705 - [None][fix] InputProcessor config naming convention fix

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8705
- Status/date: merged / 2025-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `67208f151269`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +606/-355, 1581 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +46/-28 (74 lines); hunks: -28,8 +28,8; -88,36 +88,55 @@ def process_weights(weights: Dict,; symbols: process_weights, Qwen2VLInputProcessorBase, __init__, config, touching `process_weights, Qwen2VLInputProcessorBase, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +46/-28 (74 lines); hunks: -28,8 +28,8; -88,36 +88,55 @@ def process_weights(weights: Dict,; symbols: process_weights, Qwen2VLInputProcessorBase, __init__, config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -28,8 +28,8 @@
-from ...inputs import (BaseDummyInputsBuilder, BaseMultimodalInputProcessor,
-                       ExtraProcessedInputs, InputProcessor,
+from ...inputs import (BaseMultimodalDummyInputsBuilder,
+                       BaseMultimodalInputProcessor, ExtraProcessedInputs,
@@ -88,36 +88,55 @@ def process_weights(weights: Dict,
-class Qwen2VLInputProcessorBase(BaseDummyInputsBuilder,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +46/-28
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8916 - [None][fix] Multimodal InputProcessor dummy builder fix

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8916
- Status/date: merged / 2025-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `d5622b268911`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +93/-33, 288 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-4 (11 lines); hunks: -95,10 +95,13 @@ def __init__(self,; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-4 (11 lines); hunks: -95,10 +95,13 @@ def __init__(self,; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -95,10 +95,13 @@ def __init__(self,
-                 trust_remote_code: bool = True):
-        super().__init__()
-        self._config = config
+                 trust_remote_code: bool = True,
+                 **kwargs):
+        super().__init__(model_path=model_path,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-4
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9689 - [TRTLLM-8310][feat] Add Qwen3-VL-MoE

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/9689
- Status/date: merged / 2025-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; associated commits `8ba8699f66b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 31 files, +1630/-160, 2437 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` added +992/-0 (992 lines); hunks: -0,0 +1,992; symbols: Qwen3VLInputProcessorBase, __init__, config, tokenizer, touching `Qwen3VLInputProcessorBase, __init__, config`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +75/-87 (162 lines); hunks: -1,5 +1,4; -10,8 +9,8; symbols: process_weights, Qwen2VLInputProcessorBase, get_rope_index, _preprocess, touching `process_weights, Qwen2VLInputProcessorBase, get_rope_index`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: Qwen3MoeVLModel, __init__, multimodal_data_device_paths, load_weights, touching `Qwen3MoeVLModel, __init__, multimodal_data_device_paths`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` added +24/-0 (24 lines); hunks: -0,0 +1,24; symbols: Qwen3VLMoeHfWeightMapper, handle_special_instance_module, touching `Qwen3VLMoeHfWeightMapper, handle_special_instance_module`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` added +992/-0 (992 lines); hunks: -0,0 +1,992; symbols: Qwen3VLInputProcessorBase, __init__, config, tokenizer
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +75/-87 (162 lines); hunks: -1,5 +1,4; -10,8 +9,8; symbols: process_weights, Qwen2VLInputProcessorBase, get_rope_index, _preprocess
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: Qwen3MoeVLModel, __init__, multimodal_data_device_paths, load_weights
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` added +24/-0 (24 lines); hunks: -0,0 +1,24; symbols: Qwen3VLMoeHfWeightMapper, handle_special_instance_module
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` added +283/-0 (283 lines); hunks: -0,0 +1,283; symbols: TestQwen3VLMoeScenario, __repr__, TestQwen3VLMoe, get_model_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -0,0 +1,992 @@
+import copy
+import re
+from typing import Any, Dict, List, Optional, Tuple, Union
+import torch
+import torch.nn as nn
+from transformers import AutoProcessor, AutoTokenizer, PretrainedConfig, PreTrainedModel
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1,5 +1,4 @@
-import os
@@ -10,8 +9,8 @@
-    Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLMLP,
-    Qwen2_5_VLVisionBlock, apply_rotary_pos_emb_vision)
+    Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLVisionBlock,
+    apply_rotary_pos_emb_vision)
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py
@@ -0,0 +1,64 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` added +992/-0; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +75/-87; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` added +64/-0; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` added +24/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` added +283/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #9758 - [TRTLLM-9409][feat] Pass MRoPE tensors for EPD disagg

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/9758
- Status/date: merged / 2025-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `a6a88985cf94`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +271/-97, 683 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +104/-11 (115 lines); hunks: -32,7 +32,8; -865,6 +866,8 @@ def __init__(; symbols: __init__, init_mrope_embedding, forward, _get_requests_with_mm_data, touching `__init__, init_mrope_embedding, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +104/-11 (115 lines); hunks: -32,7 +32,8; -865,6 +866,8 @@ def __init__(; symbols: __init__, init_mrope_embedding, forward, _get_requests_with_mm_data
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -32,7 +32,8 @@
-                       register_input_processor)
+                       register_input_processor,
+                       support_multimodal_disaggregated)
@@ -865,6 +866,8 @@ def __init__(
+        else:
+            self.mm_encoder = None
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +104/-11
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9060 - [None][feat] support Qwen3-VL dense model in pytorch backend

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/9060
- Status/date: merged / 2025-12-31
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `73870ae4ad12`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +360/-23, 479 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +58/-2 (60 lines); hunks: -21,7 +21,10; -33,14 +36,23; symbols: Qwen3VLInputProcessorBase, __init__, forward, Qwen3VLModel, touching `Qwen3VLInputProcessorBase, __init__, forward`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` added +8/-0 (8 lines); hunks: -0,0 +1,8; symbols: Qwen3VLHfWeightMapper, preprocess_weights, touching `Qwen3VLHfWeightMapper, preprocess_weights`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` added +272/-0 (272 lines); hunks: -0,0 +1,272; symbols: TestQwen3VLScenario, __repr__, TestQwen3VL, get_model_config, touching `TestQwen3VLScenario, __repr__, TestQwen3VL`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +58/-2 (60 lines); hunks: -21,7 +21,10; -33,14 +36,23; symbols: Qwen3VLInputProcessorBase, __init__, forward, Qwen3VLModel
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` added +8/-0 (8 lines); hunks: -0,0 +1,8; symbols: Qwen3VLHfWeightMapper, preprocess_weights
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` added +272/-0 (272 lines); hunks: -0,0 +1,272; symbols: TestQwen3VLScenario, __repr__, TestQwen3VL, get_model_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -21,7 +21,10 @@
+    MultimodalPlaceholderMetadata,
+    MultimodalPlaceholderPlacement,
+    register_input_processor,
@@ -33,14 +36,23 @@
+from .checkpoints.base_weight_mapper import BaseWeightMapper
+from .checkpoints.hf.qwen3vl_weight_mapper import Qwen3VLHfWeightMapper
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py
@@ -0,0 +1,8 @@
+from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import HfWeightMapper
+from tensorrt_llm._torch.models.modeling_utils import register_mapper
+@register_mapper("HF", "Qwen3VLForConditionalGeneration")
+class Qwen3VLHfWeightMapper(HfWeightMapper):
+    def preprocess_weights(self, weights: dict) -> dict:
+        return weights
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -0,0 +1,272 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +58/-2; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` added +8/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` added +272/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #10470 - [None][feat] EPD for Qwen3 VL

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/10470
- Status/date: merged / 2026-01-08
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `c0ae6bbdbea3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +132/-13, 224 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +101/-9 (110 lines); hunks: -25,6 +25,7; -350,6 +351,85 @@ def __call__(; symbols: __call__, get_prompt_token_ids, when, Qwen3VLVisionAttention, touching `__call__, get_prompt_token_ids, when`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +19/-0 (19 lines); hunks: -1,3 +1,8; -6,3 +11,17; symbols: Qwen3VLHfWeightMapper, preprocess_weights, _head_dim, touching `Qwen3VLHfWeightMapper, preprocess_weights, _head_dim`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +101/-9 (110 lines); hunks: -25,6 +25,7; -350,6 +351,85 @@ def __call__(; symbols: __call__, get_prompt_token_ids, when, Qwen3VLVisionAttention
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +19/-0 (19 lines); hunks: -1,3 +1,8; -6,3 +11,17; symbols: Qwen3VLHfWeightMapper, preprocess_weights, _head_dim
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -25,6 +25,7 @@
+    support_multimodal_disaggregated,
@@ -350,6 +351,85 @@ def __call__(
+    def get_prompt_token_ids(
+        self, inputs: TextPrompt, mm_handles: List[Dict[str, Any]]
+    ) -> Tuple[List[int], List[int], List[int]]:
+        """
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py
@@ -1,3 +1,8 @@
+from transformers.models.qwen3_vl.configuration_qwen3_vl import (
+    Qwen3VLTextConfig,
+    Qwen3VLVisionConfig,
+)
@@ -6,3 +11,17 @@
+    @property
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +101/-9; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +19/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10435 - [None][fix] Enable AttentionDP on Qwen3-VL and fix test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/10435
- Status/date: merged / 2026-01-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `7295af68ba9a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +90/-17, 251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +33/-6 (39 lines); hunks: -15,6 +15,7; -439,7 +440,13 @@ def __init__(self, model_config, layer_idx):; symbols: __init__, Qwen3VLVisionMLP, Qwen3VLVisionBlock, touching `__init__, Qwen3VLVisionMLP, Qwen3VLVisionBlock`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-2 (7 lines); hunks: -502,8 +502,10 @@ def forward(self, multimodal_params: List[MultimodalParams]):; -518,6 +520,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],; symbols: forward, Qwen2_5_VLVisionAttention, __init__, touching `forward, Qwen2_5_VLVisionAttention, __init__`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +8/-6 (14 lines); hunks: -237,12 +237,6 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:; -259,6 +253,14 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:; symbols: get_scenarios, touching `get_scenarios`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +33/-6 (39 lines); hunks: -15,6 +15,7; -439,7 +440,13 @@ def __init__(self, model_config, layer_idx):; symbols: __init__, Qwen3VLVisionMLP, Qwen3VLVisionBlock
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-2 (7 lines); hunks: -502,8 +502,10 @@ def forward(self, multimodal_params: List[MultimodalParams]):; -518,6 +520,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],; symbols: forward, Qwen2_5_VLVisionAttention, __init__
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +8/-6 (14 lines); hunks: -237,12 +237,6 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:; -259,6 +253,14 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:; symbols: get_scenarios
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -15,6 +15,7 @@
+from tensorrt_llm.mapping import Mapping
@@ -439,7 +440,13 @@ def __init__(self, model_config, layer_idx):
-        super().__init__(model_config, layer_idx)
+        super().__init__(
+            model_config,
+            layer_idx=layer_idx,
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -502,8 +502,10 @@ def forward(self, multimodal_params: List[MultimodalParams]):
-    def __init__(self, model_config: ModelConfig[PretrainedConfig],
-                 layer_idx: int) -> None:
+    def __init__(self,
+                 model_config: ModelConfig[PretrainedConfig],
+                 layer_idx: int,
+                 reduce_output: bool = True) -> None:
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -237,12 +237,6 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +33/-6; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-2
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +8/-6
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #10962 - [https://nvbugs/5835925][fix] Add EPD disagg support for Qwen3 VL MoE

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/10962
- Status/date: merged / 2026-01-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`; associated commits `abb8106c016a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +134/-13, 268 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +21/-0 (21 lines); hunks: -1,4 +1,8; -22,3 +26,20 @@ def handle_special_instance_module(; symbols: handle_special_instance_module, _num_kv_heads, touching `handle_special_instance_module, _num_kv_heads`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +9/-0 (9 lines); hunks: -9,6 +9,7; -21,6 +22,14.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +21/-0 (21 lines); hunks: -1,4 +1,8; -22,3 +26,20 @@ def handle_special_instance_module(; symbols: handle_special_instance_module, _num_kv_heads
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +9/-0 (9 lines); hunks: -9,6 +9,7; -21,6 +22,14
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py
@@ -1,4 +1,8 @@
+from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import (
+    Qwen3VLMoeTextConfig,
+    Qwen3VLMoeVisionConfig,
+)
@@ -22,3 +26,20 @@ def handle_special_instance_module(
+    @property
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py
@@ -9,6 +9,7 @@
+    support_multimodal_disaggregated,
@@ -21,6 +22,14 @@
+# NOTE: this is technically not strictly necessary, since the underlying mechanism for registering
+# support is tacked onto the input processor class (`Qwen3VLInputProcessorBase`). Given that
+# the `Qwen3VLModel` (defined via the import of `modeling_qwen3vl.py` in this file) has that
+# decorator applied to it, and uses the same input processor class, we get it "for free" here.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +21/-0; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +9/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11065 - [None][fix] Add missing absolute pe in Qwen3-VL Vision Encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11065
- Status/date: merged / 2026-01-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `144b61715fd2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-0, 12 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-0 (2 lines); hunks: -739,9 +739,11 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-0 (2 lines); hunks: -739,9 +739,11 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -739,9 +739,11 @@ def forward(
+        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
+        hidden_states = hidden_states + pos_embeds
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11134 - [https://nvbugs/5854419][fix] Fix Qwen3-VL-Dense/MoE accuracy drop

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11134
- Status/date: merged / 2026-02-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`; associated commits `ebd859cf6165`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +4/-0, 28 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +3/-0 (3 lines); hunks: -739,9 +739,11 @@ def forward(; -1139,6 +1141,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: forward, _get_requests_with_mm_data, Qwen3VLModel, touching `forward, _get_requests_with_mm_data, Qwen3VLModel`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-0 (1 lines); hunks: -41,6 +41,7; symbols: Qwen3MoeVLModel, touching `Qwen3MoeVLModel`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +3/-0 (3 lines); hunks: -739,9 +739,11 @@ def forward(; -1139,6 +1141,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: forward, _get_requests_with_mm_data, Qwen3VLModel
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-0 (1 lines); hunks: -41,6 +41,7; symbols: Qwen3MoeVLModel
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -739,9 +739,11 @@ def forward(
+        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
+        hidden_states = hidden_states + pos_embeds
@@ -1139,6 +1141,7 @@ def _get_requests_with_mm_data(self, multimodal_params):
+        placeholders_separator="",
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py
@@ -41,6 +41,7 @@
+        placeholders_separator="",
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +3/-0; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11264 - [TRTLLM-10858][feat] Multi-image support for EPD disagg

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11264
- Status/date: merged / 2026-02-12
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `ca9537e17ccd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +128/-80, 462 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-10 (17 lines); hunks: -360,7 +360,7 @@ def get_prompt_token_ids(; -376,19 +376,16 @@ def get_prompt_token_ids(; symbols: get_prompt_token_ids, touching `get_prompt_token_ids`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-7 (15 lines); hunks: -1061,7 +1061,7 @@ def get_prompt_token_ids(; -1077,12 +1077,13 @@ def get_prompt_token_ids(; symbols: get_prompt_token_ids, touching `get_prompt_token_ids`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-10 (17 lines); hunks: -360,7 +360,7 @@ def get_prompt_token_ids(; -376,19 +376,16 @@ def get_prompt_token_ids(; symbols: get_prompt_token_ids
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-7 (15 lines); hunks: -1061,7 +1061,7 @@ def get_prompt_token_ids(; -1077,12 +1077,13 @@ def get_prompt_token_ids(; symbols: get_prompt_token_ids
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -360,7 +360,7 @@ def get_prompt_token_ids(
-            mm_handles: List of multimodal embedding handles. Currently only a single handle is supported.
+            mm_handles: List of multimodal embedding handles.
@@ -376,19 +376,16 @@ def get_prompt_token_ids(
-        if len(mm_handles) > 1:
-            # TODO: only support single multimodal item within a request for now
-            raise NotImplementedError("Only one mm_handle is supported for Qwen3 VL for now")
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1061,7 +1061,7 @@ def get_prompt_token_ids(
-            mm_handles: List of multimodal embedding handles. Currently only a single handle is supported.
+            mm_handles: List of multimodal embedding handles.
@@ -1077,12 +1077,13 @@ def get_prompt_token_ids(
-        if len(mm_handles) != 1:
-            # TODO: only support single multimodal item within a request for now
-            raise NotImplementedError(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-10; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-7
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11573 - [https://nvbugs/5911143][fix] add async worker to MTP/Eagle3 sampler,…

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11573
- Status/date: merged / 2026-02-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `3fd5fafb58d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +441/-251, 1900 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-2 (6 lines); hunks: -27,7 +27,7; -775,7 +775,9 @@ def get_window_index(self, grid_thw):; symbols: get_window_index, prepare_attn_metadata, touching `get_window_index, prepare_attn_metadata`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-2 (4 lines); hunks: -17,7 +17,7; -716,7 +716,7 @@ def prepare_attn_metadata(self, seq_lens, attn_metadata: Att...; symbols: prepare_attn_metadata, touching `prepare_attn_metadata`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-2 (6 lines); hunks: -27,7 +27,7; -775,7 +775,9 @@ def get_window_index(self, grid_thw):; symbols: get_window_index, prepare_attn_metadata
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-2 (4 lines); hunks: -17,7 +17,7; -716,7 +716,7 @@ def prepare_attn_metadata(self, seq_lens, attn_metadata: Att...; symbols: prepare_attn_metadata
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -27,7 +27,7 @@
-from ..._utils import nvtx_range
+from ..._utils import nvtx_range, prefer_pinned
@@ -775,7 +775,9 @@ def get_window_index(self, grid_thw):
-        seq_lens = torch.tensor(seq_lens, dtype=torch.int, pin_memory=True)
+        seq_lens = torch.tensor(seq_lens,
+                                dtype=torch.int,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -17,7 +17,7 @@
-from ..._utils import nvtx_range, nvtx_range_debug
+from ..._utils import nvtx_range, nvtx_range_debug, prefer_pinned
@@ -716,7 +716,7 @@ def prepare_attn_metadata(self, seq_lens, attn_metadata: AttentionMetadata):
-        seq_lens = torch.tensor(seq_lens, dtype=torch.int, pin_memory=True)
+        seq_lens = torch.tensor(seq_lens, dtype=torch.int, pin_memory=prefer_pinned())
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-2; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11805 - [https://nvbugs/5938603][fix] Fix E/PD disagg chunked prefill bug

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11805
- Status/date: merged / 2026-03-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `9c9d00dcaa02`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +65/-2, 85 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -1010,7 +1010,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: _get_requests_with_mm_data, touching `_get_requests_with_mm_data`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1119,7 +1119,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: _get_requests_with_mm_data, touching `_get_requests_with_mm_data`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -1010,7 +1010,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: _get_requests_with_mm_data
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1119,7 +1119,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: _get_requests_with_mm_data
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1010,7 +1010,7 @@ def _get_requests_with_mm_data(self, multimodal_params):
-                    or data.get("multimodal_embedding")):
+                    or data.get("multimodal_embedding") is not None):
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1119,7 +1119,7 @@ def _get_requests_with_mm_data(self, multimodal_params):
-                or data.get("multimodal_embedding")
+                or data.get("multimodal_embedding") is not None
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12336 - [TRTLLM-11523][feat] Handle different chat template types

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12336
- Status/date: merged / 2026-04-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`; associated commits `82c510251b68`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +868/-123, 1407 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-2 (6 lines); hunks: -29,8 +29,8; -1028,6 +1028,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: _get_requests_with_mm_data, Qwen2VLModel, get_prompt_token_ids, Qwen2_5_VLModel, touching `_get_requests_with_mm_data, Qwen2VLModel, get_prompt_token_ids`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-0 (2 lines); hunks: -21,6 +21,7; -1139,6 +1140,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: _get_requests_with_mm_data, Qwen3VLModel, touching `_get_requests_with_mm_data, Qwen3VLModel`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0 (2 lines); hunks: -6,6 +6,7; -42,6 +43,7; symbols: Qwen3MoeVLModel, touching `Qwen3MoeVLModel`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-2 (6 lines); hunks: -29,8 +29,8; -1028,6 +1028,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: _get_requests_with_mm_data, Qwen2VLModel, get_prompt_token_ids, Qwen2_5_VLModel
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-0 (2 lines); hunks: -21,6 +21,7; -1139,6 +1140,7 @@ def _get_requests_with_mm_data(self, multimodal_params):; symbols: _get_requests_with_mm_data, Qwen3VLModel
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0 (2 lines); hunks: -6,6 +6,7; -42,6 +43,7; symbols: Qwen3MoeVLModel
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -29,8 +29,8 @@
-                       BaseMultimodalInputProcessor, ExtraProcessedInputs,
-                       MultimodalPlaceholderMetadata,
+                       BaseMultimodalInputProcessor, ContentFormat,
+                       ExtraProcessedInputs, MultimodalPlaceholderMetadata,
@@ -1028,6 +1028,7 @@ def _get_requests_with_mm_data(self, multimodal_params):
+        content_format=ContentFormat.STRING,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -21,6 +21,7 @@
+    ContentFormat,
@@ -1139,6 +1140,7 @@ def _get_requests_with_mm_data(self, multimodal_params):
+        content_format=ContentFormat.STRING,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py
@@ -6,6 +6,7 @@
+    ContentFormat,
@@ -42,6 +43,7 @@
+        content_format=ContentFormat.STRING,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-2; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-0; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12284 - [None][fix] Fix VLM guided decoding startup crash due to missing vocab_size_padded property

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12284
- Status/date: merged / 2026-04-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `2dff08920421`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +149/-0, 213 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0 (4 lines); hunks: -897,6 +897,10 @@ def init_mrope_embedding(self, model_config: ModelConfig[Pr...; symbols: init_mrope_embedding, load_weights, vocab_size_padded, infer_max_seq_len, touching `init_mrope_embedding, load_weights, vocab_size_padded`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-0 (4 lines); hunks: -951,6 +951,10 @@ def post_config(self):; symbols: post_config, vocab_size_padded, infer_max_seq_len, touching `post_config, vocab_size_padded, infer_max_seq_len`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0 (4 lines); hunks: -897,6 +897,10 @@ def init_mrope_embedding(self, model_config: ModelConfig[Pr...; symbols: init_mrope_embedding, load_weights, vocab_size_padded, infer_max_seq_len
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-0 (4 lines); hunks: -951,6 +951,10 @@ def post_config(self):; symbols: post_config, vocab_size_padded, infer_max_seq_len
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -897,6 +897,10 @@ def init_mrope_embedding(self, model_config: ModelConfig[PretrainedConfig]):
+    @property
+    def vocab_size_padded(self) -> int:
+        return self.llm.vocab_size_padded
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -951,6 +951,10 @@ def post_config(self):
+    @property
+    def vocab_size_padded(self) -> int:
+        return self.llm.vocab_size_padded
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +4/-0; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12944 - [TRTLLM-11951][feat] Chunked prefill for non-contiguous multimodal data + preproc fixes

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12944
- Status/date: merged / 2026-04-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; associated commits `6fe2860c0afc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +1558/-983, 3832 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +34/-0 (34 lines); hunks: -4,6 +4,7; -256,6 +257,39 @@ def get_rope_index(; symbols: get_rope_index, get_num_tokens_per_video, default, _preprocess, touching `get_rope_index, get_num_tokens_per_video, default`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +7/-2 (9 lines); hunks: -1,6 +1,6; -114,9 +114,14 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs, touching `get_trtllm_inputs`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +7/-2 (9 lines); hunks: -1,6 +1,6; -121,9 +121,14 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs, touching `get_trtllm_inputs`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +34/-0 (34 lines); hunks: -4,6 +4,7; -256,6 +257,39 @@ def get_rope_index(; symbols: get_rope_index, get_num_tokens_per_video, default, _preprocess
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +7/-2 (9 lines); hunks: -1,6 +1,6; -114,9 +114,14 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +7/-2 (9 lines); hunks: -1,6 +1,6; -121,9 +121,14 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -4,6 +4,7 @@
+from PIL import Image
@@ -256,6 +257,39 @@ def get_rope_index(
+    def get_num_tokens_per_video(
+        self,
+        *,
+        video: List[Image.Image],
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -1,6 +1,6 @@
-from typing import List
+from typing import List, Optional
@@ -114,9 +114,14 @@ def get_trtllm_inputs(
+        total_prompt_len: Optional[int] = None,
-            input_ids, multimodal_params_list, is_gen, num_cached_tokens_per_seq
+            input_ids,
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py
@@ -1,6 +1,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +34/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +7/-2; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +7/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #12829 - [None][feat] Upgrade transformers dependency to 5.3.0

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12829
- Status/date: merged / 2026-05-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `0a6090d9296a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 122 files, +1931/-523, 4535 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +62/-24 (86 lines); hunks: -42,7 +42,8; -286,13 +287,22 @@ def _preprocess(self, text: Dict[str, any], mm_data: Dict[...; symbols: _preprocess, _postprocess, __init__, forward, touching `_preprocess, _postprocess, __init__`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +34/-9 (43 lines); hunks: -44,6 +44,7; -304,15 +305,24 @@ def _preprocess(; symbols: _preprocess, _postprocess, forward, Qwen3VLModelBase, touching `_preprocess, _postprocess, forward`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +18/-0 (18 lines); hunks: -19,8 +19,26 @@ def handle_special_instance_module(; symbols: handle_special_instance_module, touching `handle_special_instance_module`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +22/-1 (23 lines); hunks: -10,7 +10,7; -269,6 +269,27 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:; symbols: get_scenarios, get_hf_inputs, already, setup_scenario, touching `get_scenarios, get_hf_inputs, already`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +62/-24 (86 lines); hunks: -42,7 +42,8; -286,13 +287,22 @@ def _preprocess(self, text: Dict[str, any], mm_data: Dict[...; symbols: _preprocess, _postprocess, __init__, forward
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +34/-9 (43 lines); hunks: -44,6 +44,7; -304,15 +305,24 @@ def _preprocess(; symbols: _preprocess, _postprocess, forward, Qwen3VLModelBase
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +18/-0 (18 lines); hunks: -19,8 +19,26 @@ def handle_special_instance_module(; symbols: handle_special_instance_module
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +22/-1 (23 lines); hunks: -10,7 +10,7; -269,6 +269,27 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:; symbols: get_scenarios, get_hf_inputs, already, setup_scenario
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -42,7 +42,8 @@
-from .modeling_multimodal_utils import (find_input_mm_embeds, fuse_input_embeds,
+from .modeling_multimodal_utils import (bypass_processor_output_validation,
+                                        find_input_mm_embeds, fuse_input_embeds,
@@ -286,13 +287,22 @@ def _preprocess(self, text: Dict[str, any], mm_data: Dict[str, any],
-        return self.processor(text=[text],
-                              images=images,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -44,6 +44,7 @@
+    bypass_processor_output_validation,
@@ -304,15 +305,24 @@ def _preprocess(
-        return self.processor(
-            text=[text],
-            images=images,
-            videos=videos,
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py
@@ -19,8 +19,26 @@ def handle_special_instance_module(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +62/-24; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +34/-9; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +18/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +22/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #13994 - [None][feat] Upgrade transformers dependency to 5.5.3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13994
- Status/date: merged / 2026-05-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; associated commits `da9ce581162d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +739/-140, 1314 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +9/-0 (9 lines); hunks: -968,6 +968,15 @@ def __init__(; symbols: __init__, touching `__init__`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-0 (1 lines); hunks: -40,6 +40,7; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-0 (1 lines); hunks: -47,6 +47,7.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +9/-0 (9 lines); hunks: -968,6 +968,15 @@ def __init__(; symbols: __init__
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-0 (1 lines); hunks: -40,6 +40,7
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-0 (1 lines); hunks: -47,6 +47,7
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -968,6 +968,15 @@ def __init__(
+        # transformers>=5.5 flipped the ``Qwen3VL[Moe]TextConfig`` class-level
+        # default for ``tie_word_embeddings`` from inherited ``False`` to
+        # ``True``. Real checkpoints set it only on the top-level config, so
+        # the nested ``text_config`` silently picks up the new default and
+        # ties lm_head to embed_tokens, producing systematic logits drift.
+        # Mirror the top-level value onto ``text_config`` to stay aligned.
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -40,6 +40,7 @@
+        "tie_word_embeddings": False,
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py
@@ -47,6 +47,7 @@
+        "tie_word_embeddings": False,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +9/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-0; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #12873 - [None][feat] EXAONE-4.5 Support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12873
- Status/date: merged / 2026-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; associated commits `7279d6322d72`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +1269/-338, 2020 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +323/-145 (468 lines); hunks: -1,5 +1,9; -8,9 +12,7; symbols: __init__, get_vocab_size, config, _preprocess, touching `__init__, get_vocab_size, config`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +180/-125 (305 lines); hunks: -1,7 +1,9; -10,9 +12,6; symbols: get_prompt_token_ids, Qwen3VLVisionAttention, __init__, forward, touching `get_prompt_token_ids, Qwen3VLVisionAttention, __init__`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +38/-19 (57 lines); hunks: -11,6 +11,7; -243,31 +244,49 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:; symbols: get_scenarios, get_hf_inputs, touching `get_scenarios, get_hf_inputs`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +38/-19 (57 lines); hunks: -13,6 +13,7; -252,31 +253,49 @@ def get_scenarios(self) -> List[TestQwen3VLMoeScenario]:; symbols: get_scenarios, setup_scenario, touching `get_scenarios, setup_scenario`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +323/-145 (468 lines); hunks: -1,5 +1,9; -8,9 +12,7; symbols: __init__, get_vocab_size, config, _preprocess
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +180/-125 (305 lines); hunks: -1,7 +1,9; -10,9 +12,6; symbols: get_prompt_token_ids, Qwen3VLVisionAttention, __init__, forward
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +38/-19 (57 lines); hunks: -11,6 +11,7; -243,31 +244,49 @@ def get_scenarios(self) -> List[TestQwen3VLScenario]:; symbols: get_scenarios, get_hf_inputs
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +38/-19 (57 lines); hunks: -13,6 +13,7; -252,31 +253,49 @@ def get_scenarios(self) -> List[TestQwen3VLMoeScenario]:; symbols: get_scenarios, setup_scenario
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1,5 +1,9 @@
+# SPDX-License-Identifier: Apache-2.0
+# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+from functools import lru_cache
@@ -8,9 +12,7 @@
-    Qwen2_5_VisionPatchEmbed, Qwen2_5_VisionRotaryEmbedding,
-    Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLVisionBlock,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1,7 +1,9 @@
+from functools import lru_cache
+import numpy as np
@@ -10,9 +12,6 @@
-from transformers.models.qwen3_vl.modeling_qwen3_vl import (
-    Qwen3VLVisionRotaryEmbedding as HFQwen3VLVisionRotaryEmbedding,
-)
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -11,6 +11,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +323/-145; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +180/-125
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +38/-19; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +38/-19
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14164 - [TRTLLM-12500][feat] Add support for Qwen3.5 VL MoE - REVERTED by #14599

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14164
- Status/date: merged / 2026-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `96a4a0937e37`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1037/-173, 1420 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +6/-1 (7 lines); hunks: -998,6 +998,8 @@ def __init__(; -1035,9 +1037,12 @@ def init_mrope_embedding(self, model_config: ModelConfig[...; symbols: __init__, init_mrope_embedding, touching `__init__, init_mrope_embedding`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +6/-1 (7 lines); hunks: -998,6 +998,8 @@ def __init__(; -1035,9 +1037,12 @@ def init_mrope_embedding(self, model_config: ModelConfig[...; symbols: __init__, init_mrope_embedding
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -998,6 +998,8 @@ def __init__(
+        elif self.original_arch == "Qwen3_5MoeForConditionalGeneration":
+            llm_model_config.pretrained_config.architectures = ["Qwen3_5MoeForCausalLM"]
@@ -1035,9 +1037,12 @@ def init_mrope_embedding(self, model_config: ModelConfig[PretrainedConfig]):
+        head_dim = getattr(config, "head_dim", None)
+        if not isinstance(head_dim, int):
+            head_dim = config.hidden_size // config.num_attention_heads
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14465 - [None][feat] Revert Add support for Qwen3.5 VL MoE (#14164)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14465
- Status/date: merged / 2026-05-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `751be5d9b516`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +173/-1037, 1420 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-6 (7 lines); hunks: -1053,8 +1053,6 @@ def __init__(; -1092,12 +1090,9 @@ def init_mrope_embedding(self, model_config: ModelConfig[...; symbols: __init__, init_mrope_embedding, touching `__init__, init_mrope_embedding`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-6 (7 lines); hunks: -1053,8 +1053,6 @@ def __init__(; -1092,12 +1090,9 @@ def init_mrope_embedding(self, model_config: ModelConfig[...; symbols: __init__, init_mrope_embedding
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1053,8 +1053,6 @@ def __init__(
-        elif self.original_arch == "Qwen3_5MoeForConditionalGeneration":
-            llm_model_config.pretrained_config.architectures = ["Qwen3_5MoeForCausalLM"]
@@ -1092,12 +1090,9 @@ def init_mrope_embedding(self, model_config: ModelConfig[PretrainedConfig]):
-        head_dim = getattr(config, "head_dim", None)
-        if not isinstance(head_dim, int):
-            head_dim = config.hidden_size // config.num_attention_heads
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-6
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12851 - [None][fix] Exclude Qwen3 VL vision model from quantization

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12851
- Status/date: merged / 2026-05-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `5a5d093131d5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-4, 15 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-4 (8 lines); hunks: -875,10 +875,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-4 (8 lines); hunks: -875,10 +875,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -875,10 +875,10 @@ def __init__(
-        # NOTE: Re-setting QuantConfig to exclude vision encoder weights from quantization load.
-        self.model_config.quant_config = QuantConfig(
-            kv_cache_quant_algo=self.model_config.quant_config.kv_cache_quant_algo
-        )
+        # NOTE: Re-setting QuantConfig to exclude vision encoder from quantization,
+        # including KV cache quantization (vision encoder head dims may not be
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14370 - [TRTLLM-12535][chore] Refactor fast path (token ID space) preprocessing logic out to the input preprocessor methods only

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14370
- Status/date: merged / 2026-05-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `1f02e96aa46b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +246/-191, 712 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -353,7 +353,7 @@ def get_mrope_config(; symbols: get_mrope_config, __call__, call_with_text_prompt, touching `get_mrope_config, __call__, call_with_text_prompt`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -351,7 +351,7 @@ def get_mrope_config(; symbols: get_mrope_config, __call__, call_with_text_prompt, touching `get_mrope_config, __call__, call_with_text_prompt`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -353,7 +353,7 @@ def get_mrope_config(; symbols: get_mrope_config, __call__, call_with_text_prompt
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -351,7 +351,7 @@ def get_mrope_config(; symbols: get_mrope_config, __call__, call_with_text_prompt
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -353,7 +353,7 @@ def get_mrope_config(
-    def __call__(
+    def call_with_text_prompt(
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -351,7 +351,7 @@ def get_mrope_config(
-    def __call__(
+    def call_with_text_prompt(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14766 - [None][fix] Fix config sharing issue for Qwen3-VL

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14766
- Status/date: merged / 2026-06-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `7374d1f3a6ed`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +31/-1, 68 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1060,7 +1060,7 @@ def __init__(; symbols: __init__, touching `__init__`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +29/-0 (29 lines); hunks: -1,17 +1,22; -318,3 +323,27 @@ def setup_scenario(self, scenario: TestQwen3VLScenario):; symbols: setup_scenario, test_qwen3vl_init_preserves_caller_quant_config, touching `setup_scenario, test_qwen3vl_init_preserves_caller_quant_config`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1060,7 +1060,7 @@ def __init__(; symbols: __init__
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +29/-0 (29 lines); hunks: -1,17 +1,22; -318,3 +323,27 @@ def setup_scenario(self, scenario: TestQwen3VLScenario):; symbols: setup_scenario, test_qwen3vl_init_preserves_caller_quant_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1060,7 +1060,7 @@ def __init__(
-                model_config, kwargs.get("vision_model_class", None)
+                copy.deepcopy(model_config), kwargs.get("vision_model_class", None)
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -1,17 +1,22 @@
+import copy
+import pytest
+from tensorrt_llm._torch.model_config import ModelConfig
+from tensorrt_llm.models.modeling_utils import QuantConfig
+from tensorrt_llm.quantization.mode import QuantAlgo
@@ -318,3 +323,27 @@ def setup_scenario(self, scenario: TestQwen3VLScenario):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +29/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #13864 - [TRTLLM-12467][feat] EPD improvements

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13864
- Status/date: merged / 2026-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `680c6c4c582c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 40 files, +2094/-392, 3549 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +146/-80 (226 lines); hunks: -13,7 +13,7; -29,7 +29,7; symbols: _expand_prompt_token_ids_for_mm_handoff, Qwen3VLInputProcessorBase, __init__, get_num_tokens_per_video, touching `_expand_prompt_token_ids_for_mm_handoff, Qwen3VLInputProcessorBase, __init__`; `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: _FakeTokenizer, __init__, __call__, test_qwen3vl_disagg_video_prompt_expands_video_placeholder, touching `_FakeTokenizer, __init__, __call__`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-17 (50 lines); hunks: -22,12 +22,13; -55,6 +56,7; symbols: __init__, forward, multimodal_data_device_paths, load_weights, touching `__init__, forward, multimodal_data_device_paths`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-3 (4 lines); hunks: -3,8 +3,6; -64,7 +62,7 @@ def multimodal_data_device_paths(self) -> List[str]:; symbols: multimodal_data_device_paths, load_weights, touching `multimodal_data_device_paths, load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +146/-80 (226 lines); hunks: -13,7 +13,7; -29,7 +29,7; symbols: _expand_prompt_token_ids_for_mm_handoff, Qwen3VLInputProcessorBase, __init__, get_num_tokens_per_video
  - `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: _FakeTokenizer, __init__, __call__, test_qwen3vl_disagg_video_prompt_expands_video_placeholder
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-17 (50 lines); hunks: -22,12 +22,13; -55,6 +56,7; symbols: __init__, forward, multimodal_data_device_paths, load_weights
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-3 (4 lines); hunks: -3,8 +3,6; -64,7 +62,7 @@ def multimodal_data_device_paths(self) -> List[str]:; symbols: multimodal_data_device_paths, load_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -13,7 +13,7 @@
-from tensorrt_llm._torch.models.modeling_multimodal_utils import _is_disagg
+from tensorrt_llm._torch.models.modeling_multimodal_utils import _is_mm_disagg
@@ -29,7 +29,7 @@
-from ...inputs.multimodal import MultimodalParams
+from ...inputs.multimodal import DisaggPrefillMultimodalInputs, MultimodalParams
@@ -46,6 +46,7 @@
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -0,0 +1,143 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+from types import SimpleNamespace
+import pytest
+import torch
+from tensorrt_llm._torch.models.modeling_qwen3vl import (
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -22,12 +22,13 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +146/-80; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-17; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-3
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` added +143/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14832 - [None][fix] Install processor-output validation filter at module import

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14832
- Status/date: merged / 2026-06-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `d19b6a8d31ca`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +69/-72, 232 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +17/-15 (32 lines); hunks: -51,13 +51,14; -74,6 +75,7 @@ def __init__(self,; symbols: __init__, _preprocess, _postprocess, touching `__init__, _preprocess, _postprocess`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +15/-14 (29 lines); hunks: -43,7 +43,7; -162,6 +162,7 @@ def __init__(; symbols: __init__, _preprocess, _postprocess, touching `__init__, _preprocess, _postprocess`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +17/-15 (32 lines); hunks: -51,13 +51,14; -74,6 +75,7 @@ def __init__(self,; symbols: __init__, _preprocess, _postprocess
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +15/-14 (29 lines); hunks: -43,7 +43,7; -162,6 +162,7 @@ def __init__(; symbols: __init__, _preprocess, _postprocess
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -51,13 +51,14 @@
-from .modeling_multimodal_utils import (bypass_processor_output_validation,
-                                        find_input_mm_embeds, fuse_input_embeds,
-                                        get_attached_multimodal_embeddings,
-                                        get_multimodal_embeddings)
+from .modeling_multimodal_utils import (
+    _install_processor_output_validation_filter, find_input_mm_embeds,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -43,7 +43,7 @@
-    bypass_processor_output_validation,
+    _install_processor_output_validation_filter,
@@ -162,6 +162,7 @@ def __init__(
+        _install_processor_output_validation_filter()
@@ -387,20 +388,20 @@ def _preprocess(
-        # ``model_input_names`` and trip it with ``TypeError:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +17/-15; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +15/-14
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11943 - [TRTLLM-12427][perf] Qwen2.5/3/3.5-VL Performance Optimization

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11943
- Status/date: merged / 2026-06-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; associated commits `1283c6b31976`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +2386/-938, 4324 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +489/-496 (985 lines); hunks: -1,3 +1,6; -6,8 +9,10; symbols: _expand_prompt_token_ids_for_mm_handoff, Qwen3VLInputProcessorBase, __init__, touching `_expand_prompt_token_ids_for_mm_handoff, Qwen3VLInputProcessorBase, __init__`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +544/-228 (772 lines); hunks: -6,6 +6,7; -30,7 +31,7; symbols: _prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, processor, touching `_prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0 (2 lines); hunks: -59,6 +59,8 @@ def multimodal_data_device_paths(self) -> List[str]:; symbols: multimodal_data_device_paths, load_weights, touching `multimodal_data_device_paths, load_weights`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +679/-6 (685 lines); hunks: -1,3 +1,6; -13,7 +16,12; symbols: get_trtllm_inputs, test_qwen3vl_init_preserves_caller_quant_config, _vit_pos_embed_native_reference, test_vit_pos_embed_triton_matches_native, touching `get_trtllm_inputs, test_qwen3vl_init_preserves_caller_quant_config, _vit_pos_embed_native_reference`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +489/-496 (985 lines); hunks: -1,3 +1,6; -6,8 +9,10; symbols: _expand_prompt_token_ids_for_mm_handoff, Qwen3VLInputProcessorBase, __init__
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +544/-228 (772 lines); hunks: -6,6 +6,7; -30,7 +31,7; symbols: _prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, processor
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0 (2 lines); hunks: -59,6 +59,8 @@ def multimodal_data_device_paths(self) -> List[str]:; symbols: multimodal_data_device_paths, load_weights
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +679/-6 (685 lines); hunks: -1,3 +1,6; -13,7 +16,12; symbols: get_trtllm_inputs, test_qwen3vl_init_preserves_caller_quant_config, _vit_pos_embed_native_reference, test_vit_pos_embed_triton_matches_native
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +22/-5 (27 lines); hunks: -1,3 +1,6; -154,16 +157,30 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1,3 +1,6 @@
+# SPDX-License-Identifier: Apache-2.0
+# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
@@ -6,8 +9,10 @@
+import triton
+import triton.language as tl
-from transformers import AutoProcessor, AutoTokenizer, PretrainedConfig, PreTrainedModel
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -6,6 +6,7 @@
+import numpy as np
@@ -30,7 +31,7 @@
-from ..._utils import nvtx_range, prefer_pinned
+from ..._utils import async_tensor_h2d, nvtx_range, prefer_pinned
@@ -52,9 +53,19 @@
+# Vision RoPE on Qwen2-VL/2.5-VL/3-VL uses head_dim 72/80 which doesn't satisfy
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py
@@ -59,6 +59,8 @@ def multimodal_data_device_paths(self) -> List[str]:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +489/-496; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +544/-228; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +679/-6; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +22/-5
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14702 - [None][feat] Qwen3-VL: support per-request mm_processor_kwargs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14702
- Status/date: merged / 2026-06-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`; associated commits `81e57e07606a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +245/-0, 268 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +43/-0 (43 lines); hunks: -228,6 +228,49 @@ def get_rope_index(; symbols: get_rope_index, _preprocess, get_num_tokens_per_video, touching `get_rope_index, _preprocess, get_num_tokens_per_video`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` added +149/-0 (149 lines); hunks: -0,0 +1,149; symbols: _fake_video, _call_preprocess, TestVideoMetadataForwarding, test_metadata_forwarded_when_opted_in, touching `_fake_video, _call_preprocess, TestVideoMetadataForwarding`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +43/-0 (43 lines); hunks: -228,6 +228,49 @@ def get_rope_index(; symbols: get_rope_index, _preprocess, get_num_tokens_per_video
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` added +149/-0 (149 lines); hunks: -0,0 +1,149; symbols: _fake_video, _call_preprocess, TestVideoMetadataForwarding, test_metadata_forwarded_when_opted_in
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -228,6 +228,49 @@ def get_rope_index(
+    def _preprocess(
+        self,
+        text: Dict[str, Any],
+        mm_data: Dict[str, Any],
+        mm_processor_kwargs: Dict[str, Any],
+    ):
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py
@@ -0,0 +1,149 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +43/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` added +149/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15117 - [None][feat] Cosmos3 reasoner only support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15117
- Status/date: merged / 2026-06-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `287465ac8800`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +640/-37, 885 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-0 (1 lines); hunks: -1106,6 +1106,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-0 (1 lines); hunks: -1106,6 +1106,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1106,6 +1106,7 @@ def __init__(
+            "Cosmos3ForConditionalGeneration": "Qwen3ForCausalLM",
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13503 - [TRTLLM-8997][feat] Add encoder_max_batch_size & encoder_max_num_tokens and deterministic dummy sizing

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13503
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `0d10ebe25b34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +1743/-349, 2984 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +348/-16 (364 lines); hunks: -2,6 +2,7; -62,9 +63,13; symbols: _prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, processor, touching `_prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +61/-17 (78 lines); hunks: -43,6 +43,7; -202,6 +203,12 @@ def _build_temporal_block(; symbols: _build_temporal_block, get_rope_index, _triton_pos_embed_interpolate, Qwen3VisionModel, touching `_build_temporal_block, get_rope_index, _triton_pos_embed_interpolate`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +348/-16 (364 lines); hunks: -2,6 +2,7; -62,9 +63,13; symbols: _prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, processor
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +61/-17 (78 lines); hunks: -43,6 +43,7; -202,6 +203,12 @@ def _build_temporal_block(; symbols: _build_temporal_block, get_rope_index, _triton_pos_embed_interpolate, Qwen3VisionModel
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -2,6 +2,7 @@
+import math
@@ -62,9 +63,13 @@
+from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
+from .modeling_multimodal_encoder import (_ENCODER_FALLBACK_MAX_NUM_REQUESTS,
+                                          MultimodalEncoderMixin)
@@ -109,7 +114,12 @@ def _prepare_qwen_vl_vision_attn_metadata(
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -43,6 +43,7 @@
+from .modeling_multimodal_encoder import MultimodalEncoderMixin
@@ -202,6 +203,12 @@ def _build_temporal_block(
+    # Deterministic dummy-input sizing (`spatial_merge_unit`,
+    # `_num_vision_tokens`, `get_size_for_max_tokens`) and the
+    # `get_num_tokens_per_image` override are inherited unchanged from
+    # `Qwen2VLInputProcessorBase` -- the grid math and the HF `smart_resize`
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +348/-16; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +61/-17
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14384 - [None][perf] Eliminate torch.where host sync in multimodal fuse_input_embeds path

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14384
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `cd66b84a04e3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +575/-144, 1264 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +51/-20 (71 lines); hunks: -187,7 +187,6 @@ def __init__(self,; -443,19 +442,27 @@ def _preprocess(self, text: Dict[str, any], mm_data: Dict[...; symbols: __init__, _preprocess, _postprocess, get_mm_token_ids, touching `__init__, _preprocess, _postprocess`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +20/-4 (24 lines); hunks: -74,13 +74,13 @@ def _expand_prompt_token_ids_for_mm_handoff(; -128,7 +128,7 @@ def _expand_prompt_token_ids_for_mm_handoff(; symbols: _expand_prompt_token_ids_for_mm_handoff, build_disagg_prefill_multimodal_inputs, __init__, mm_token_ids, touching `_expand_prompt_token_ids_for_mm_handoff, build_disagg_prefill_multimodal_inputs, __init__`; `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +11/-12 (23 lines); hunks: -15,7 +15,6; -41,19 +40,20 @@ def test_qwen3vl_disagg_video_prompt_expands_video_placehold...; symbols: _FakeTokenizer, test_qwen3vl_disagg_video_prompt_expands_video_placeholder, test_qwen3vl_disagg_mixed_prompt_layout_preserves_item_order, test_qwen3vl_disagg_prompt_layout_requires_handle_per_placeholder, touching `_FakeTokenizer, test_qwen3vl_disagg_video_prompt_expands_video_placeholder, test_qwen3vl_disagg_mixed_prompt_layout_preserves_item_order`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +51/-20 (71 lines); hunks: -187,7 +187,6 @@ def __init__(self,; -443,19 +442,27 @@ def _preprocess(self, text: Dict[str, any], mm_data: Dict[...; symbols: __init__, _preprocess, _postprocess, get_mm_token_ids
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +20/-4 (24 lines); hunks: -74,13 +74,13 @@ def _expand_prompt_token_ids_for_mm_handoff(; -128,7 +128,7 @@ def _expand_prompt_token_ids_for_mm_handoff(; symbols: _expand_prompt_token_ids_for_mm_handoff, build_disagg_prefill_multimodal_inputs, __init__, mm_token_ids
  - `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +11/-12 (23 lines); hunks: -15,7 +15,6; -41,19 +40,20 @@ def test_qwen3vl_disagg_video_prompt_expands_video_placehold...; symbols: _FakeTokenizer, test_qwen3vl_disagg_video_prompt_expands_video_placeholder, test_qwen3vl_disagg_mixed_prompt_layout_preserves_item_order, test_qwen3vl_disagg_prompt_layout_requires_handle_per_placeholder
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -187,7 +187,6 @@ def __init__(self,
-        self.tllm_multimodal_token_id = self.get_vocab_size() + 1
@@ -443,19 +442,27 @@ def _preprocess(self, text: Dict[str, any], mm_data: Dict[str, any],
-        token_ids = [
-            tid
-            for attr in ("image_token_id", "vision_token_id", "video_token_id")
-            if (tid := getattr(self.config, attr, None)) is not None
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -74,13 +74,13 @@ def _expand_prompt_token_ids_for_mm_handoff(
-    placeholder_id: int,
-    handoff handle, then returns the sparse layout metadata.
+    handoff handle using the original in-vocab placeholder token, then returns
+    the sparse layout metadata.
@@ -128,7 +128,7 @@ def _expand_prompt_token_ids_for_mm_handoff(
-        expanded_ids[write_pos : write_pos + mm_token_num] = placeholder_id
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -15,7 +15,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +51/-20; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +20/-4
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +11/-12
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14599 - [TRTLLM-12500][feat] Add support for Qwen3.5 VL MoE (with the MTP fixes)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14599
- Status/date: merged / 2026-07-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `21260bbc0b34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +1140/-256, 1669 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +19/-2 (21 lines); hunks: -1150,6 +1150,7 @@ def __init__(; -1238,9 +1239,12 @@ def init_mrope_embedding(self, model_config: ModelConfig[...; symbols: __init__, init_mrope_embedding, forward, _get_requests_with_mm_data, touching `__init__, init_mrope_embedding, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +19/-2 (21 lines); hunks: -1150,6 +1150,7 @@ def __init__(; -1238,9 +1239,12 @@ def init_mrope_embedding(self, model_config: ModelConfig[...; symbols: __init__, init_mrope_embedding, forward, _get_requests_with_mm_data
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1150,6 +1150,7 @@ def __init__(
+            "Qwen3_5MoeForConditionalGeneration": "Qwen3_5MoeForCausalLM",
@@ -1238,9 +1239,12 @@ def init_mrope_embedding(self, model_config: ModelConfig[PretrainedConfig]):
+        head_dim = getattr(config, "head_dim", None)
+        if not isinstance(head_dim, int):
+            head_dim = config.hidden_size // config.num_attention_heads
-            head_dim=config.hidden_size // config.num_attention_heads,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +19/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15598 - [None][perf] Improve Qwen3-VL Preprocessing Perf

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15598
- Status/date: merged / 2026-07-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`; associated commits `a0bb252ea329`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +573/-159, 1095 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +97/-13 (110 lines); hunks: -2,6 +2,7; -161,6 +162,61 @@ def _expand_prompt_token_ids_for_mm_handoff(; symbols: _expand_prompt_token_ids_for_mm_handoff, _decide_do_sample_frames, default, Qwen3VLInputProcessorBase, touching `_expand_prompt_token_ids_for_mm_handoff, _decide_do_sample_frames, default`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +102/-98 (200 lines); hunks: -12,32 +12,31; -52,98 +51,103 @@ def _call_preprocess(mm_data, mm_processor_kwargs):; symbols: _fake_video, _call_preprocess, TestVideoMetadataForwarding, touching `_fake_video, _call_preprocess, TestVideoMetadataForwarding`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +97/-13 (110 lines); hunks: -2,6 +2,7; -161,6 +162,61 @@ def _expand_prompt_token_ids_for_mm_handoff(; symbols: _expand_prompt_token_ids_for_mm_handoff, _decide_do_sample_frames, default, Qwen3VLInputProcessorBase
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +102/-98 (200 lines); hunks: -12,32 +12,31; -52,98 +51,103 @@ def _call_preprocess(mm_data, mm_processor_kwargs):; symbols: _fake_video, _call_preprocess, TestVideoMetadataForwarding
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -2,6 +2,7 @@
+import math
@@ -161,6 +162,61 @@ def _expand_prompt_token_ids_for_mm_handoff(
+def _decide_do_sample_frames(
+    video_datas: Optional[List[Any]],
+    mm_processor_kwargs: Dict[str, Any],
+) -> bool:
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py
@@ -12,32 +12,31 @@
-"""Unit tests for Qwen3VLInputProcessorBase._preprocess kwargs handling.
-Covers the per-request ``mm_processor_kwargs`` plumbing added to Qwen3-VL:
-  * Video metadata from the IO loader is forwarded to the HF processor so
-    sample_frames sees the real source fps (rather than HF's 24 fps default).
-  * ``num_frames`` and ``fps`` are mutually exclusive in HF's sample_frames; if
-    the caller sets ``num_frames`` without ``fps``, ``_preprocess`` must
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +97/-13
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +102/-98
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15249 - [TRTLLM-13383][feat] Add support for Qwen3.5 VL Dense

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15249
- Status/date: merged / 2026-07-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `7a56db988648`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +594/-26, 731 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +21/-0 (21 lines); hunks: -1151,6 +1151,7 @@ def __init__(; -1225,6 +1226,26 @@ def vocab_size_padded(self) -> int:; symbols: __init__, vocab_size_padded, infer_max_seq_len, draft_config, touching `__init__, vocab_size_padded, infer_max_seq_len`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +21/-0 (21 lines); hunks: -1151,6 +1151,7 @@ def __init__(; -1225,6 +1226,26 @@ def vocab_size_padded(self) -> int:; symbols: __init__, vocab_size_padded, infer_max_seq_len, draft_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1151,6 +1151,7 @@ def __init__(
+            "Qwen3_5ForConditionalGeneration": "Qwen3_5ForCausalLM",
@@ -1225,6 +1226,26 @@ def vocab_size_padded(self) -> int:
+    # Draft-model (two-model speculative decoding, e.g. DFlash / Eagle3)
+    # delegation: `ModelLoader.load` reads `draft_config` / `draft_model` and
+    # calls `load_draft_weights` on the *outer* model it resolved, but the
+    # spec-decoding wrapper (`SpecDecOneEngineForCausalLM`) is applied to the
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +21/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15997 - [None][fix] Fix Qwen2-VL Transformers 5 compatibility

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15997
- Status/date: merged / 2026-07-08
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `b62f605e5922`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +76/-4, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +9/-3 (12 lines); hunks: -13,6 +13,7; -1080,11 +1081,15 @@ def forward(self, multimodal_params: List[MultimodalPara...; symbols: forward, multimodal_data_device_paths, load_weights, touching `forward, multimodal_data_device_paths, load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +9/-3 (12 lines); hunks: -13,6 +13,7; -1080,11 +1081,15 @@ def forward(self, multimodal_params: List[MultimodalPara...; symbols: forward, multimodal_data_device_paths, load_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -13,6 +13,7 @@
+from transformers.modeling_outputs import BaseModelOutputWithPooling
@@ -1080,11 +1081,15 @@ def forward(self, multimodal_params: List[MultimodalParams]):
+            if isinstance(embed, BaseModelOutputWithPooling):
+                embed = embed.pooler_output
-            embeds.append(
-                self.visual(pixel_values_videos, grid_thw=video_grid_thw))
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +9/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16250 - [https://nvbugs/6405760][fix] Do not load the multimodal encoder for text-only trtllm-bench runs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16250
- Status/date: merged / 2026-07-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `573bd5f0b841`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +86/-4, 177 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +9/-2 (11 lines); hunks: -1253,11 +1253,18 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +9/-2 (11 lines); hunks: -1253,11 +1253,18 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1253,11 +1253,18 @@ def __init__(
-        # Normal workers own the encoder. MM E/P handoff uses attached embeddings.
-        if not _is_mm_disagg():
+        # Normal workers own the encoder. MM E/P handoff uses attached
+        # embeddings; disable_mm_encoder serves the checkpoint text-only and
+        # saves the encoder's GPU memory for the KV cache pool.
+        if not (_is_mm_disagg() or model_config.disable_mm_encoder):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +9/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15852 - [None][feat] Qwen3-VL: support mixed image+video modality requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15852
- Status/date: merged / 2026-07-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`; associated commits `e2874ec8a70a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +583/-73, 1009 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` added +231/-0 (231 lines); hunks: -0,0 +1,231; symbols: _FakeVisual, __init__, __call__, _make_encoder, touching `_FakeVisual, __init__, __call__`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +77/-4 (81 lines); hunks: -1062,6 +1062,27 @@ def load_weights(self, weights: Dict[str, torch.Tensor]):; -1111,19 +1132,71 @@ def _parse_and_batch_multimodal_data(; symbols: load_weights, _parse_and_batch_multimodal_data, _interleave_multimodal_data, forward, touching `load_weights, _parse_and_batch_multimodal_data, _interleave_multimodal_data`.
- Code diff details:
  - `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` added +231/-0 (231 lines); hunks: -0,0 +1,231; symbols: _FakeVisual, __init__, __call__, _make_encoder
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +77/-4 (81 lines); hunks: -1062,6 +1062,27 @@ def load_weights(self, weights: Dict[str, torch.Tensor]):; -1111,19 +1132,71 @@ def _parse_and_batch_multimodal_data(; symbols: load_weights, _parse_and_batch_multimodal_data, _interleave_multimodal_data, forward
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py
@@ -0,0 +1,231 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Encoder-level tests for Qwen3-VL mixed-modality interleaving.
+Exercises `Qwen3VisionModelBase._parse_and_batch_multimodal_data` and
+`forward` directly by constructing an instance without invoking __init__ and
+stubbing `self.visual` with a marker function whose output row values encode
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1062,6 +1062,27 @@ def load_weights(self, weights: Dict[str, torch.Tensor]):
+        # Only the request itself knows how its image and video items
+        # interleave in the prompt, so a mixed request must carry a manifest.
+        for mp in multimodal_params:
+            data = mp.multimodal_data or {}
+            if (
+                data.get("image") is not None
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` added +231/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +77/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16537 - [https://nvbugs/6395830][fix] Qwen-VL mRoPE: move seq-slot delta cach…

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16537
- Status/date: merged / 2026-07-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `a95cd0f81888`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +14/-1, 33 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-1 (9 lines); hunks: -154,7 +154,14 @@ def _prepare_qwen_vl_mrope_config(; symbols: _prepare_qwen_vl_mrope_config, touching `_prepare_qwen_vl_mrope_config`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-1 (9 lines); hunks: -154,7 +154,14 @@ def _prepare_qwen_vl_mrope_config(; symbols: _prepare_qwen_vl_mrope_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -154,7 +154,14 @@ def _prepare_qwen_vl_mrope_config(
-        deltas = torch.cat(delta_tensors, dim=0)
+        # `delta_tensors` originate from per-request `multimodal_data` and may
+        # be CPU-resident when the owning model's `multimodal_data_device_paths`
+        # does not cover `mrope_config.*` (or a path skips the engine's H2D
+        # move), while the seq-slot cache and `seq_slots` live on the model
+        # device. `index_copy_` requires all tensors on the same device.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +8/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16069 - [https://nvbugs/6422318][fix] Cast cos_sin_cache to float32 at cat-time to satisfy flashinfer's contract…

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16069
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `9cd6a493bf64`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +5/-16, 84 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-2 (7 lines); hunks: -1160,7 +1160,10 @@ def apply_rope(self,; -1170,7 +1173,7 @@ def apply_rope(self,; symbols: apply_rope, touching `apply_rope`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-2 (7 lines); hunks: -1160,7 +1160,10 @@ def apply_rope(self,; -1170,7 +1173,7 @@ def apply_rope(self,; symbols: apply_rope
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1160,7 +1160,10 @@ def apply_rope(self,
-                cos_sin_cache = torch.cat([cos, sin], dim=-1).contiguous()
+                # flashinfer requires cos_sin_cache in float32; upstream may cache
+                # cos/sin in the vision tower dtype (e.g. bf16) as a perf hint.
+                cos_sin_cache = torch.cat([cos, sin], dim=-1).to(
+                    torch.float32).contiguous()
@@ -1170,7 +1173,7 @@ def apply_rope(self,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +5/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16337 - [None][feat] Generic Mixed Modality Support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16337
- Status/date: merged / 2026-07-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`; associated commits `cfeca001e2ae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +712/-371, 1298 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +233/-195 (428 lines); hunks: -1,231 +1,269; symbols: _FakeVisual, __init__, __call__, _make_encoder, touching `_FakeVisual, __init__, __call__`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +96/-168 (264 lines); hunks: -4,7 +4,7; -45,7 +45,11; symbols: _preprocess, get_num_tokens_per_video, get_preferred_media_io_kwargs, build_disagg_prefill_multimodal_inputs, touching `_preprocess, get_num_tokens_per_video, get_preferred_media_io_kwargs`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-0 (7 lines); hunks: -305,6 +305,9 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:; -320,6 +323,10 @@ def get_num_tokens_per_video(self, *, video, **kwargs) -> int:; symbols: get_num_tokens_per_image, get_num_tokens_per_video, touching `get_num_tokens_per_image, get_num_tokens_per_video`.
- Code diff details:
  - `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +233/-195 (428 lines); hunks: -1,231 +1,269; symbols: _FakeVisual, __init__, __call__, _make_encoder
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +96/-168 (264 lines); hunks: -4,7 +4,7; -45,7 +45,11; symbols: _preprocess, get_num_tokens_per_video, get_preferred_media_io_kwargs, build_disagg_prefill_multimodal_inputs
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-0 (7 lines); hunks: -305,6 +305,9 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:; -320,6 +323,10 @@ def get_num_tokens_per_video(self, *, video, **kwargs) -> int:; symbols: get_num_tokens_per_image, get_num_tokens_per_video
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py
@@ -1,231 +1,269 @@
-"""Encoder-level tests for Qwen3-VL mixed-modality interleaving.
+"""Encoder-level tests for Qwen3-VL through the generic mm-encoder-group path.
-Exercises `Qwen3VisionModelBase._parse_and_batch_multimodal_data` and
-`forward` directly by constructing an instance without invoking __init__ and
-stubbing `self.visual` with a marker function whose output row values encode
-input row identities. This lets us assert that mixed image+video requests
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -4,7 +4,7 @@
-from functools import lru_cache
+from functools import lru_cache, partial
@@ -45,7 +45,11 @@
-from .modeling_multimodal_mixin import MultimodalModelMixin
+from .modeling_multimodal_mixin import (
+    EncoderGroup,
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -305,6 +305,9 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +233/-195
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +96/-168; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16944 - [None][fix] Keep MRoPE delta read slots dense across mixed batches

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16944
- Status/date: merged / 2026-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `4b2e48b2b2a0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +307/-38, 426 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +17/-12 (29 lines); hunks: -873,18 +873,18 @@ def call_with_text_prompt(; -904,7 +904,8 @@ def call_with_text_prompt(; symbols: call_with_text_prompt, forward, touching `call_with_text_prompt, forward`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +6/-2 (8 lines); hunks: -1410,8 +1410,12 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +17/-12 (29 lines); hunks: -873,18 +873,18 @@ def call_with_text_prompt(; -904,7 +904,8 @@ def call_with_text_prompt(; symbols: call_with_text_prompt, forward
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +6/-2 (8 lines); hunks: -1410,8 +1410,12 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -873,18 +873,18 @@ def call_with_text_prompt(
-        # while still populating mrope_config since the LM is M-RoPE.
+        # and emit no multimodal data at all. Without vision spans the M-RoPE
+        # coordinates degenerate to the scalar token positions on all three
+        # axes and the position delta is zero, which is exactly what the model
+        # engine falls back to for a request carrying no `mrope_config`.
+        # Synthesizing them would cost an O(seq_len) (3, 1, N) tensor per
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1410,8 +1410,12 @@ def forward(
-        # NOTE: Qwen*-VL series has mrope_config even on the text-only prompts,
-        # so we need to separate the mm_multimodal_params from the text-only prompts.
+        # `multimodal_params` holds one entry per request that carried any
+        # multimodal data, context entries first, followed by the generation
+        # entries that only seed the MRoPE delta cache. The slice bounds the
+        # scan to the context prefix; `_get_requests_with_mm_data` is what
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +17/-12; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16662 - [None][feat] Enable MM encoder cache on Qwen3.x and Gemma4 VLMs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16662
- Status/date: merged / 2026-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `a2df74eef602`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +826/-744, 2024 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +162/-154 (316 lines); hunks: -4,8 +4,8; -19,7 +19,10; symbols: forward, Qwen3VLModelBase, encode_multimodal_inputs, _check_and_adjust_experts_implementation, touching `forward, Qwen3VLModelBase, encode_multimodal_inputs`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0 (2 lines); hunks: -45,6 +45,8; symbols: Qwen3MoeVLModel, __init__, touching `Qwen3MoeVLModel, __init__`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +98/-0 (98 lines); hunks: -351,6 +351,104 @@ def setup_scenario(self, scenario: TestQwen3VLScenario):; symbols: setup_scenario, test_qwen3vl_deepstack_fusion_reuses_registered_buffer, test_qwen3vl_init_preserves_caller_quant_config, touching `setup_scenario, test_qwen3vl_deepstack_fusion_reuses_registered_buffer, test_qwen3vl_init_preserves_caller_quant_config`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +162/-154 (316 lines); hunks: -4,8 +4,8; -19,7 +19,10; symbols: forward, Qwen3VLModelBase, encode_multimodal_inputs, _check_and_adjust_experts_implementation
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0 (2 lines); hunks: -45,6 +45,8; symbols: Qwen3MoeVLModel, __init__
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +98/-0 (98 lines); hunks: -351,6 +351,104 @@ def setup_scenario(self, scenario: TestQwen3VLScenario):; symbols: setup_scenario, test_qwen3vl_deepstack_fusion_reuses_registered_buffer, test_qwen3vl_init_preserves_caller_quant_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -4,8 +4,8 @@
-from functools import lru_cache, partial
-from typing import Any, Dict, List, Optional, Tuple, Union
+from functools import lru_cache
+from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
@@ -19,7 +19,10 @@
-from tensorrt_llm._torch.models.modeling_multimodal_utils import _is_mm_disagg
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py
@@ -45,6 +45,8 @@
+    supports_encoder_cache = True
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -351,6 +351,104 @@ def setup_scenario(self, scenario: TestQwen3VLScenario):
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
+def test_qwen3vl_deepstack_fusion_reuses_registered_buffer():
+    hidden_size = 4
+    num_tokens = 5
+    mm_token_id = 7
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +162/-154; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +2/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +98/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16642 - [TRTLLM-14497][feat] Add BF16/FP8 refit for qwen3.5_397b

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16642
- Status/date: merged / 2026-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `1c797cf7ab69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1062/-159, 1560 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-2 (13 lines); hunks: -1073,7 +1073,11 @@ def __init__(; -1098,7 +1102,12 @@ def load_weights(self, weights: Dict[str, torch.Tensor]):; symbols: __init__, post_config, load_weights, touching `__init__, post_config, load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-2 (13 lines); hunks: -1073,7 +1073,11 @@ def __init__(; -1098,7 +1102,12 @@ def load_weights(self, weights: Dict[str, torch.Tensor]):; symbols: __init__, post_config, load_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1073,7 +1073,11 @@ def __init__(
-    def load_weights(self, weights: Dict[str, torch.Tensor]):
+    def load_weights(
+        self,
+        weights: Dict[str, torch.Tensor],
+        allow_partial_loading: bool = False,
+    ):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16568 - [https://nvbugs/6442073][fix] Enforce a fixed max_seq_len for Qwen's AttentionOp caching purposes

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16568
- Status/date: merged / 2026-08-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `603da8f4ac0f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +265/-19, 478 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +44/-10 (54 lines); hunks: -84,8 +84,8; -97,6 +97,17 @@ def _prepare_qwen_vl_vision_attn_metadata(; symbols: _prepare_qwen_vl_vision_attn_metadata, __init__, setup_attn_metadata, touching `_prepare_qwen_vl_vision_attn_metadata, __init__, setup_attn_metadata`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +13/-2 (15 lines); hunks: -809,6 +809,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; -834,6 +835,7 @@ def setup_attn_metadata(self, max_num_requests: int, max_num...; symbols: __init__, setup_attn_metadata, set_attn_max_seq_len, rot_pos_ids, touching `__init__, setup_attn_metadata, set_attn_max_seq_len`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +51/-0 (51 lines); hunks: -4,6 +4,7; -15,6 +16,7; symbols: test_qwen3vl_init_preserves_caller_quant_config, test_qwen3_vision_prepare_metadata_passes_fixed_max_seq_len, capture_prepare_attn_metadata, test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity, touching `test_qwen3vl_init_preserves_caller_quant_config, test_qwen3_vision_prepare_metadata_passes_fixed_max_seq_len, capture_prepare_attn_metadata`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +44/-10 (54 lines); hunks: -84,8 +84,8; -97,6 +97,17 @@ def _prepare_qwen_vl_vision_attn_metadata(; symbols: _prepare_qwen_vl_vision_attn_metadata, __init__, setup_attn_metadata
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +13/-2 (15 lines); hunks: -809,6 +809,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; -834,6 +835,7 @@ def setup_attn_metadata(self, max_num_requests: int, max_num...; symbols: __init__, setup_attn_metadata, set_attn_max_seq_len, rot_pos_ids
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +51/-0 (51 lines); hunks: -4,6 +4,7; -15,6 +16,7; symbols: test_qwen3vl_init_preserves_caller_quant_config, test_qwen3_vision_prepare_metadata_passes_fixed_max_seq_len, capture_prepare_attn_metadata, test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -84,8 +84,8 @@
-        seq_lens: List[int],
-        attn_metadata: AttentionMetadata) -> AttentionMetadata:
+        seq_lens: List[int], attn_metadata: AttentionMetadata, *,
+        max_seq_len: int) -> AttentionMetadata:
@@ -97,6 +97,17 @@ def _prepare_qwen_vl_vision_attn_metadata(
+    if max_seq_len <= 0:
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -809,6 +809,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]):
+        self._fixed_max_seq_len = self.model_config.max_num_tokens
@@ -834,6 +835,7 @@ def setup_attn_metadata(self, max_num_requests: int, max_num_tokens: int) -> Non
+        self.set_attn_max_seq_len(max_num_tokens)
@@ -843,6 +845,13 @@ def setup_attn_metadata(self, max_num_requests: int, max_num_tokens: int) -> Non
+    def set_attn_max_seq_len(self, max_seq_len: int) -> None:
+        if max_seq_len <= 0:
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -4,6 +4,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +44/-10; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +13/-2
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +51/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17290 - [TRTLLM-13696][test] Part2.2: Migrate CPU only tests - generic, models, disagg

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17290
- Status/date: merged / 2026-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `a6aeaff46c19`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 84 files, +335/-62, 1832 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +3/-0 (3 lines); hunks: -11,6 +11,9; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +4/-0 (4 lines); hunks: -28,11 +28,15; symbols: _fake_video, touching `_fake_video`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-0 (1 lines); hunks: -798,6 +798,7 @@ def test_rot_pos_ids_matches_gpu_reference(grid_thw_list):; symbols: test_rot_pos_ids_matches_gpu_reference, test_rot_pos_ids_lru_cache_hit, touching `test_rot_pos_ids_matches_gpu_reference, test_rot_pos_ids_lru_cache_hit`.
- Code diff details:
  - `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +3/-0 (3 lines); hunks: -11,6 +11,9
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +4/-0 (4 lines); hunks: -28,11 +28,15; symbols: _fake_video
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-0 (1 lines); hunks: -798,6 +798,7 @@ def test_rot_pos_ids_matches_gpu_reference(grid_thw_list):; symbols: test_rot_pos_ids_matches_gpu_reference, test_rot_pos_ids_lru_cache_hit
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -11,6 +11,9 @@
+pytestmark = pytest.mark.cpu_only
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py
@@ -28,11 +28,15 @@
+import pytest
+pytestmark = pytest.mark.cpu_only
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -798,6 +798,7 @@ def test_rot_pos_ids_matches_gpu_reference(grid_thw_list):
+@pytest.mark.cpu_only
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +3/-0; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +4/-0; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16051 - [TRTLLM-13023][feat] Enforce multimodal encoder runtime budgets with budgeted output storage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16051
- Status/date: merged / 2026-08-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `b3e681391832`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +4900/-701, 7247 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +524/-115 (639 lines); hunks: -5,7 +5,7; -32,6 +32,7; symbols: _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, processor, dtype, touching `_prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, processor`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +90/-14 (104 lines); hunks: -261,11 +261,62 @@ def _build_temporal_block(; -819,19 +870,27 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: _build_temporal_block, _get_dummy_grid_for_modality, get_mm_encoder_attention_metadata_capacity, get_rope_index, touching `_build_temporal_block, _get_dummy_grid_for_modality, get_mm_encoder_attention_metadata_capacity`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +524/-115 (639 lines); hunks: -5,7 +5,7; -32,6 +32,7; symbols: _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, processor, dtype
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +90/-14 (104 lines); hunks: -261,11 +261,62 @@ def _build_temporal_block(; -819,19 +870,27 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: _build_temporal_block, _get_dummy_grid_for_modality, get_mm_encoder_attention_metadata_capacity, get_rope_index
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -5,7 +5,7 @@
-from typing import Any, Dict, List, Optional, Tuple, Union
+from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
@@ -32,6 +32,7 @@
+from tensorrt_llm.inputs.registry import MultimodalEncoderItemMetadata
@@ -69,8 +70,7 @@
-from .modeling_multimodal_encoder import (_ENCODER_FALLBACK_MAX_NUM_REQUESTS,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -261,11 +261,62 @@ def _build_temporal_block(
-    # Deterministic dummy-input sizing (`spatial_merge_unit`,
-    # `_num_vision_tokens`, `get_size_for_max_tokens`) and the
-    # `get_num_tokens_per_image` override are inherited unchanged from
-    # `Qwen2VLInputProcessorBase` -- the grid math and the HF `smart_resize`
-    # it defers to are identical for Qwen3-VL.
+    def _get_dummy_grid_for_modality(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +524/-115; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +90/-14
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17777 - [TRTLLM-14957][refactor] split the MoE base class by responsibility and converge the loader owner gate

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17777
- Status/date: merged / 2026-08-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`; associated commits `0c667398b163`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +412/-241, 983 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +2/-2 (4 lines); hunks: -6,7 +6,7; -18,7 +18,7 @@ def handle_special_instance_module(; symbols: handle_special_instance_module, touching `handle_special_instance_module`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +2/-2 (4 lines); hunks: -6,7 +6,7; -18,7 +18,7 @@ def handle_special_instance_module(; symbols: handle_special_instance_module
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py
@@ -6,7 +6,7 @@
-from tensorrt_llm._torch.modules.fused_moe.interface import MoE
+from tensorrt_llm._torch.modules.fused_moe.weight_owner import is_moe_weight_owner
@@ -18,7 +18,7 @@ def handle_special_instance_module(
-        if isinstance(module, MoE):
+        if is_moe_weight_owner(module):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17827 - [TRTLLM-15108][test] clean obsolete qwen tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17827
- Status/date: merged / 2026-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py`; associated commits `64ca8adacf58`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 79 files, +313/-3368, 4985 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py` renamed +7/-19 (26 lines); hunks: -1,6 +1,6; -15,20 +15,10; symbols: _FakeTokenizer, __call__, _make_processor, touching `_FakeTokenizer, __call__, _make_processor`; `tensorrt_llm/inputs/multimodal.py` modified +6/-1 (7 lines); hunks: -1041,7 +1041,12 @@ def find_mm_token_lengths(; symbols: find_mm_token_lengths, touching `find_mm_token_lengths`.
- Code diff details:
  - `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py` renamed +7/-19 (26 lines); hunks: -1,6 +1,6; -15,20 +15,10; symbols: _FakeTokenizer, __call__, _make_processor
  - `tensorrt_llm/inputs/multimodal.py` modified +6/-1 (7 lines); hunks: -1041,7 +1041,12 @@ def find_mm_token_lengths(; symbols: find_mm_token_lengths
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py
@@ -1,6 +1,6 @@
-"""Text-only prompts on the Qwen VL input processors carry no MRoPE metadata.
+"""Text-only prompts on the Qwen3-VL input processor carry no MRoPE metadata.
@@ -15,20 +15,10 @@
-from tensorrt_llm._torch.models.modeling_qwen2vl import (
-    Qwen2_5VLInputProcessorBase,
-    Qwen2VLInputProcessorBase,
diff -- tensorrt_llm/inputs/multimodal.py
@@ -1041,7 +1041,12 @@ def find_mm_token_lengths(
-                assert isinstance(item, list), "Video must be a list of frames"
+                if isinstance(item, np.ndarray):
+                    item = list(item)
+                if not isinstance(item, list):
+                    raise ValueError(
+                        "Video must be decoded frames represented as a list "
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py` renamed +7/-19
  - runtime: `tensorrt_llm/inputs/multimodal.py` modified +6/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17952 - [TRTLLM-14843][chore] Establish _torch/moe/ and relocate MoE modules, custom ops, and communication

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17952
- Status/date: merged / 2026-08-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`; associated commits `c5c985c4a15d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 198 files, +870/-848, 4282 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py
@@ -6,7 +6,7 @@
-from tensorrt_llm._torch.modules.fused_moe.weight_owner import is_moe_weight_owner
+from tensorrt_llm._torch.moe.fused_moe.weight_owner import is_moe_weight_owner
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18585 - [None][feat] add Qwen3.8-Flash-Next support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18585
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `02746c52d0b1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +14598/-43, 15436 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +16/-2 (18 lines); hunks: -2,6 +2,7; -527,8 +528,12 @@ def __init__(self, model_config, layer_idx):; symbols: __init__, select_multimodal_params, touching `__init__, select_multimodal_params`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +16/-2 (18 lines); hunks: -2,6 +2,7; -527,8 +528,12 @@ def __init__(self, model_config, layer_idx):; symbols: __init__, select_multimodal_params
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -2,6 +2,7 @@
+import dataclasses
@@ -527,8 +528,12 @@ def __init__(self, model_config, layer_idx):
+        # Sparse-attention configurations describe the language decoder. A
+        # composite VLM shares ModelConfig with its vision tower, so clear the
+        # language-only setting before generic Attention selects its hooks.
+        vision_model_config = dataclasses.replace(model_config, sparse_attention_config=None)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +16/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17968 - [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17968
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `a56ec2039670`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 336 files, +1079/-925, 5855 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +6/-6 (12 lines); hunks: -19,14 +19,14; -43,9 +43,9; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-4 (8 lines); hunks: -38,14 +38,14; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1090,7 +1090,7 @@ def test_qwen3vl_vision_block_forward_end_to_end():; symbols: test_qwen3vl_vision_block_forward_end_to_end, touching `test_qwen3vl_vision_block_forward_end_to_end`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +6/-6 (12 lines); hunks: -19,14 +19,14; -43,9 +43,9
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-4 (8 lines); hunks: -38,14 +38,14
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1090,7 +1090,7 @@ def test_qwen3vl_vision_block_forward_end_to_end():; symbols: test_qwen3vl_vision_block_forward_end_to_end
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -19,14 +19,14 @@
-from tensorrt_llm._torch.attention_backend.interface import \
+from tensorrt_llm._torch.attention.attention import Attention
+from tensorrt_llm._torch.attention.backends.interface import \
-from tensorrt_llm._torch.modules.attention import Attention
@@ -43,9 +43,9 @@
-from ..attention_backend import AttentionMetadata
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -38,14 +38,14 @@
-from ..attention_backend import AttentionMetadata
-from ..attention_backend.interface import PositionalEmbeddingParams, RopeParams
-from ..attention_backend.utils import get_attention_backend
+from ..attention.backends import AttentionMetadata
+from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
+from ..attention.backends.utils import get_attention_backend
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -1090,7 +1090,7 @@ def test_qwen3vl_vision_block_forward_end_to_end():
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +6/-6; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-4
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18784 - [TRTLLM-15757][refactor] Land the ModelRunner contract with the no-KVCache families

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18784
- Status/date: merged / 2026-09-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `94330e9d5c9e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +2710/-870, 4128 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-2 (4 lines); hunks: -1227,7 +1227,7 @@ def mm_encoder_groups(self) -> Tuple[EncoderGroup, ...]:; -1388,7 +1388,7 @@ def __init__(; symbols: mm_encoder_groups, forward, __init__, touching `mm_encoder_groups, forward, __init__`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -2210,7 +2210,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-2 (4 lines); hunks: -1227,7 +1227,7 @@ def mm_encoder_groups(self) -> Tuple[EncoderGroup, ...]:; -1388,7 +1388,7 @@ def __init__(; symbols: mm_encoder_groups, forward, __init__
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -2210,7 +2210,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1227,7 +1227,7 @@ def mm_encoder_groups(self) -> Tuple[EncoderGroup, ...]:
-        `_forward_step_mm_encoder_only` invokes this and then splits the
+        `runners.mm_encoder.MultimodalEncoderRunner._forward_step` invokes this and then splits the
@@ -1388,7 +1388,7 @@ def __init__(
-        # engine's ``_prepare_multimodal_indices`` so it selects the
+        # ``runners.prepare_multimodal_indices`` so it selects the
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -2210,7 +2210,7 @@ def __init__(
-        # model engine's ``_prepare_multimodal_indices`` so it selects the
+        # ``runners.prepare_multimodal_indices`` so it selects the
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-2; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19028 - [None][chore] BREAKING: Remove AutoDeploy from TensorRT-LLM

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19028
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `3195913ffd2f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 684 files, +179/-125603, 116776 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -1580,7 +1580,7 @@ def apply_rope(self,; symbols: apply_rope, touching `apply_rope`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -1580,7 +1580,7 @@ def apply_rope(self,; symbols: apply_rope
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1580,7 +1580,7 @@ def apply_rope(self,
-        # auto_deploy custom op rope docs / flashinfer tests). Qwen2.5-VL vision
+        # custom op RoPE docs / FlashInfer tests). Qwen2.5-VL vision
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19892 - [None][fix] route Qwen3.6/3.8 VLM checkpoints to the generic Qwen3.5 VLM wrapper

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19892
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `2e2a3cb925ee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +40/-456, 671 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +0/-1 (1 lines); hunks: -1329,7 +1329,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +0/-1 (1 lines); hunks: -1329,7 +1329,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1329,7 +1329,6 @@ def __init__(
-            "QwenImageBenchForConditionalGeneration": "Qwen3_5ForCausalLM",
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19896 - [TRTLLM-15762][refactor] Migrate decoder execution and private resources into the runner family

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19896
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `2681ed10c9cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +7354/-6367, 5235 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-2 (4 lines); hunks: -1558,7 +1558,7 @@ def __init__(self,; -2189,7 +2189,7 @@ def __init__(; symbols: __init__, touching `__init__`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1341,7 +1341,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-2 (4 lines); hunks: -1558,7 +1558,7 @@ def __init__(self,; -2189,7 +2189,7 @@ def __init__(; symbols: __init__
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1341,7 +1341,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1558,7 +1558,7 @@ def __init__(self,
-        # that slot is populated by `model_engine.model_forward` with
+        # that slot is populated by `DecoderRunner.model_forward` with
@@ -2189,7 +2189,7 @@ def __init__(
-        # `extra_attrs` that `model_engine.model_forward` binds via
+        # `extra_attrs` that `DecoderRunner.model_forward` binds via
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1341,7 +1341,7 @@ def __init__(
-        # the same per-layer metadata as model_engine.model_forward.
+        # the same per-layer metadata as DecoderRunner.model_forward.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-2; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19797 - [None][perf] use GEMM patch projection and reuse fused QKV in Qwen vision encoders

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19797
- Status/date: merged / 2026-10-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `55279c109fe6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +391/-11, 445 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-10 (43 lines); hunks: -1613,14 +1613,14 @@ def apply_rope(self,; -1661,7 +1661,20 @@ def forward(; symbols: apply_rope, forward, device, touching `apply_rope, forward, device`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-1 (12 lines); hunks: -11,6 +11,7; -1074,7 +1075,16 @@ def forward(; symbols: forward, touching `forward`; `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` added +308/-0 (308 lines); hunks: -0,0 +1,308; symbols: test_qwen2_5_vision_patch_projection_matches_conv3d, _make_vision_attention, forward_impl, test_qwen2_5_vision_attention_reuses_fused_qkv, touching `test_qwen2_5_vision_patch_projection_matches_conv3d, _make_vision_attention, forward_impl`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +39/-0 (39 lines); hunks: -507,6 +507,45 @@ def capture_prepare_attn_metadata(; symbols: capture_prepare_attn_metadata, test_qwen3_vision_patch_projection_matches_conv3d, test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity, touching `capture_prepare_attn_metadata, test_qwen3_vision_patch_projection_matches_conv3d, test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-10 (43 lines); hunks: -1613,14 +1613,14 @@ def apply_rope(self,; -1661,7 +1661,20 @@ def forward(; symbols: apply_rope, forward, device
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-1 (12 lines); hunks: -11,6 +11,7; -1074,7 +1075,16 @@ def forward(; symbols: forward
  - `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` added +308/-0 (308 lines); hunks: -0,0 +1,308; symbols: test_qwen2_5_vision_patch_projection_matches_conv3d, _make_vision_attention, forward_impl, test_qwen2_5_vision_attention_reuses_fused_qkv
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +39/-0 (39 lines); hunks: -507,6 +507,45 @@ def capture_prepare_attn_metadata(; symbols: capture_prepare_attn_metadata, test_qwen3_vision_patch_projection_matches_conv3d, test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1613,14 +1613,14 @@ def apply_rope(self,
-            q = RotaryEmbedding.apply_rotary_pos_emb(q.unsqueeze(0),
-                                                     cos,
-                                                     sin,
-                                                     unsqueeze_dim=1).squeeze(0)
-            k = RotaryEmbedding.apply_rotary_pos_emb(k.unsqueeze(0),
-                                                     cos,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -11,6 +11,7 @@
+import torch.nn.functional as F
@@ -1074,7 +1075,16 @@ def forward(
-        hidden_states = self.patch_embed(pixel_values)
+        # `patch_embed.proj` is a Conv3d with kernel_size == stride == one
+        # patch, and each row of `pixel_values` is one flattened patch, so the
+        # convolution is exactly a linear projection with the same weight and
diff -- tests/unittest/_torch/modeling/test_modeling_qwen2vl.py
@@ -0,0 +1,308 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +33/-10; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-1
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` added +308/-0; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +39/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19867 - [None][chore] Remove is_first_draft dead code

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19867
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; associated commits `c226e2d77c0a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +35/-103, 499 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -233,7 +233,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph:...; symbols: run_trtllm_forward, touching `run_trtllm_forward`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-1 (2 lines); hunks: -226,7 +226,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph:...; symbols: run_trtllm_forward, touching `run_trtllm_forward`; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` modified +1/-42 (43 lines); hunks: -180,7 +180,6 @@ def _make_single_token_context_graph_batch(; -199,7 +198,6 @@ def _make_single_token_context_graph_batch(; symbols: _make_single_token_context_graph_batch, _prepare_tp_inputs, _helix_pack_extend, touching `_make_single_token_context_graph_batch, _prepare_tp_inputs, _helix_pack_extend`; `tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py` modified +2/-9 (11 lines); hunks: -61,7 +61,6 @@ def get_mrope_dummy_seq_slot(max_num_tokens: int, pp_size: int...; -340,11 +339,6 @@ def _get_seq_len_mode(; symbols: get_mrope_dummy_seq_slot, KeyType, _get_seq_len_mode, get_graph_key, touching `get_mrope_dummy_seq_slot, KeyType, _get_seq_len_mode`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -233,7 +233,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph:...; symbols: run_trtllm_forward
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-1 (2 lines); hunks: -226,7 +226,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph:...; symbols: run_trtllm_forward
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` modified +1/-42 (43 lines); hunks: -180,7 +180,6 @@ def _make_single_token_context_graph_batch(; -199,7 +198,6 @@ def _make_single_token_context_graph_batch(; symbols: _make_single_token_context_graph_batch, _prepare_tp_inputs, _helix_pack_extend
  - `tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py` modified +2/-9 (11 lines); hunks: -61,7 +61,6 @@ def get_mrope_dummy_seq_slot(max_num_tokens: int, pp_size: int...; -340,11 +339,6 @@ def _get_seq_len_mode(; symbols: get_mrope_dummy_seq_slot, KeyType, _get_seq_len_mode, get_graph_key
  - `tensorrt_llm/_torch/speculative/eagle3.py` modified +0/-4 (4 lines); hunks: -101,8 +101,6 @@ def __init__(self,; -130,8 +128,6 @@ def prepare_resources(self, scheduled_batch: ScheduledReques...; symbols: __init__, prepare_resources, update_resources
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -233,7 +233,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph: bool = False):
-            key = (1, 0, False)
+            key = (1, 0)
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py
@@ -226,7 +226,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph: bool = False):
-            key = (1, 0, False)
+            key = (1, 0)
diff -- tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py
@@ -180,7 +180,6 @@ def _make_single_token_context_graph_batch(
-            or request.py_is_first_draft
@@ -199,7 +198,6 @@ def _make_single_token_context_graph_batch(
-            or request.py_is_first_draft
@@ -3465,7 +3463,6 @@ def _prepare_tp_inputs(
-        first_draft_requests = []
@@ -3495,8 +3492,6 @@ def _prepare_tp_inputs(
diff -- tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py
@@ -61,7 +61,6 @@ def get_mrope_dummy_seq_slot(max_num_tokens: int, pp_size: int) -> int:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-1
  - runtime: `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` modified +1/-42; `tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py` modified +2/-9; `tensorrt_llm/_torch/speculative/eagle3.py` modified +0/-4; `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +0/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20253 - [TRTLLM-17054][refactor] Remove obsolete warmup paths and test-only runtime switches

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20253
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; associated commits `1c7fadcfbe50`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +210/-159, 888 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -233,7 +234,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph:...; symbols: run_trtllm_forward, touching `run_trtllm_forward`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -226,7 +227,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph:...; symbols: run_trtllm_forward, touching `run_trtllm_forward`; `tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py` modified +73/-56 (129 lines); hunks: -5428,7 +5428,6 @@ def add_dummy_requests(; -5437,6 +5436,26 @@ def add_dummy_requests(; symbols: add_dummy_requests, release_resources, touching `add_dummy_requests, release_resources`; `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +30/-14 (44 lines); hunks: -1402,7 +1402,6 @@ def add_dummy_requests(; -1413,6 +1412,25 @@ def add_dummy_requests(; symbols: add_dummy_requests, touching `add_dummy_requests`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -233,7 +234,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph:...; symbols: run_trtllm_forward
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -226,7 +227,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph:...; symbols: run_trtllm_forward
  - `tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py` modified +73/-56 (129 lines); hunks: -5428,7 +5428,6 @@ def add_dummy_requests(; -5437,6 +5436,26 @@ def add_dummy_requests(; symbols: add_dummy_requests, release_resources
  - `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +30/-14 (44 lines); hunks: -1402,7 +1402,6 @@ def add_dummy_requests(; -1413,6 +1412,25 @@ def add_dummy_requests(; symbols: add_dummy_requests
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/graphs.py` modified +0/-18 (18 lines); hunks: -598,24 +598,6 @@ def _get_graphs_to_capture(self, cuda_graph_batch_sizes: li...; symbols: _get_graphs_to_capture
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -24,6 +24,7 @@
+from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
@@ -233,7 +234,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph: bool = False):
-            key = (1, 0)
+            key = KeyType(batch_size=1, draft_len=0)
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py
@@ -16,6 +16,7 @@
+from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
@@ -226,7 +227,7 @@ def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph: bool = False):
-            key = (1, 0)
+            key = KeyType(batch_size=1, draft_len=0)
diff -- tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py
@@ -5428,7 +5428,6 @@ def add_dummy_requests(
-        prepare_resource: bool = True,
@@ -5437,6 +5436,26 @@ def add_dummy_requests(
+        """Create dummy requests with allocated target and optional draft KV caches.
+        ``token_nums`` specifies history plus input length, excluding draft
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +2/-1; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +2/-1
  - runtime: `tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py` modified +73/-56; `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +30/-14; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/graphs.py` modified +0/-18; `tensorrt_llm/_torch/attention/backends/sparse/rocket/cache_manager.py` modified +6/-7; `tensorrt_llm/_torch/pyexecutor/kv_cache/mamba_cache_manager.py` modified +1/-5; `tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py` modified +0/-5
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20307 - [None][feat] Add Cosmos3-Edge Reasoner support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20307
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `39a44fab74f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +2177/-30, 2425 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +26/-8 (34 lines); hunks: -495,7 +495,9 @@ def build_disagg_prefill_multimodal_inputs(; -601,15 +603,26 @@ def forward(; symbols: build_disagg_prefill_multimodal_inputs, forward, Qwen3VLVisionPatchMerger, __init__, touching `build_disagg_prefill_multimodal_inputs, forward, Qwen3VLVisionPatchMerger`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +26/-8 (34 lines); hunks: -495,7 +495,9 @@ def build_disagg_prefill_multimodal_inputs(; -601,15 +603,26 @@ def forward(; symbols: build_disagg_prefill_multimodal_inputs, forward, Qwen3VLVisionPatchMerger, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -495,7 +495,9 @@ def build_disagg_prefill_multimodal_inputs(
-        num_deepstack_levels = len(self.config.vision_config.deepstack_visual_indexes)
+        # Edge has no deepstack indexes. A missing field is zero levels.
+        deepstack_indexes = getattr(self.config.vision_config, "deepstack_visual_indexes", None)
+        num_deepstack_levels = len(deepstack_indexes or [])
@@ -601,15 +603,26 @@ def forward(
-        self, model_config: ModelConfig[PretrainedConfig], use_postshuffle_norm: bool = False
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +26/-8
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20270 - [TRTLLM-15763][refactor] Narrow the runner surface, slim engine state, and make the engine's executor interface explicit

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20270
- Status/date: merged / 2026-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `87342f447486`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +887/-838, 4455 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-3 (6 lines); hunks: -1558,7 +1558,7 @@ def __init__(self,; -2212,8 +2212,8 @@ def __init__(; symbols: __init__, touching `__init__`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1351,7 +1351,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-3 (6 lines); hunks: -1558,7 +1558,7 @@ def __init__(self,; -2212,8 +2212,8 @@ def __init__(; symbols: __init__
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1351,7 +1351,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1558,7 +1558,7 @@ def __init__(self,
-        # that slot is populated by `DecoderRunner.model_forward` with
+        # that slot is populated by `DecoderRunner._model_forward` with
@@ -2212,8 +2212,8 @@ def __init__(
-        # `extra_attrs` that `DecoderRunner.model_forward` binds via
-        # `with_model_extra_attrs(self.model.extra_attrs)` -- the
+        # `extra_attrs` that `DecoderRunner._model_forward` binds via
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1351,7 +1351,7 @@ def __init__(
-        # the same per-layer metadata as DecoderRunner.model_forward.
+        # the same per-layer metadata as DecoderRunner._model_forward.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-3; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20213 - [None][perf] enable Qwen3.*-VL encoder CUDA graphs via shared setup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20213
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `7d391a06d7fb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +1754/-392, 2974 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +172/-18 (190 lines); hunks: -6,7 +6,8; -50,7 +51,7; symbols: _expand_prompt_token_ids_for_mm_handoff, _triton_pos_embed_interpolate, Qwen3VisionModel, __init__, touching `_expand_prompt_token_ids_for_mm_handoff, _triton_pos_embed_interpolate, Qwen3VisionModel`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-55 (58 lines); hunks: -34,7 +34,7; -71,6 +71,8; symbols: _prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config, touching `_prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +170/-1 (171 lines); hunks: -26,6 +26,7; -495,7 +496,7 @@ def capture_prepare_attn_metadata(; symbols: capture_prepare_attn_metadata, test_qwen3_vision_patch_projection_matches_conv3d, test_qwen3_vision_run_blocks_uses_encoder_graph, FakeGraphRunner, touching `capture_prepare_attn_metadata, test_qwen3_vision_patch_projection_matches_conv3d, test_qwen3_vision_run_blocks_uses_encoder_graph`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +172/-18 (190 lines); hunks: -6,7 +6,8; -50,7 +51,7; symbols: _expand_prompt_token_ids_for_mm_handoff, _triton_pos_embed_interpolate, Qwen3VisionModel, __init__
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-55 (58 lines); hunks: -34,7 +34,7; -71,6 +71,8; symbols: _prepare_qwen_vl_vision_attn_metadata, _prepare_qwen_vl_mrope_config
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +170/-1 (171 lines); hunks: -26,6 +26,7; -495,7 +496,7 @@ def capture_prepare_attn_metadata(; symbols: capture_prepare_attn_metadata, test_qwen3_vision_patch_projection_matches_conv3d, test_qwen3_vision_run_blocks_uses_encoder_graph, FakeGraphRunner
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -6,7 +6,8 @@
-from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
+from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union
+from typing import Mapping as TypingMapping
@@ -50,7 +51,7 @@
-from .modeling_multimodal_encoder import MultimodalEncoderMixin
+from .modeling_multimodal_encoder import MultimodalEncoderMixin, prepare_encoder_attn_metadata
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -34,7 +34,7 @@
-from ..._utils import async_tensor_h2d, nvtx_range, prefer_pinned
+from ..._utils import async_tensor_h2d, nvtx_range
@@ -71,6 +71,8 @@
+from .modeling_multimodal_encoder import \
+    prepare_encoder_attn_metadata as _prepare_qwen_vl_vision_attn_metadata
@@ -83,60 +85,6 @@
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -26,6 +26,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +172/-18; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +3/-55
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +170/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20391 - [TRTLLM-14477][refactor] unify multimodal request data and item metadata

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20391
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`; associated commits `9ffa6f439576`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +4130/-1417, 8404 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +166/-20 (186 lines); hunks: -10,6 +10,10; -44,14 +48,15 @@ def test_qwen3vl_disagg_video_prompt_expands_video_placehold...; symbols: test_qwen3vl_disagg_video_prompt_expands_video_placeholder, test_qwen3vl_disagg_mixed_prompt_layout_preserves_item_order, touching `test_qwen3vl_disagg_video_prompt_expands_video_placeholder, test_qwen3vl_disagg_mixed_prompt_layout_preserves_item_order`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31 (165 lines); hunks: -30,9 +30,9; -194,11 +194,11 @@ def processor(self) -> AutoProcessor:; symbols: processor, dtype, get_mm_encoder_item_metadata, _build_mm_item_metadata, touching `processor, dtype, get_mm_encoder_item_metadata`; `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +15/-64 (79 lines); hunks: -10,17 +10,20; -43,15 +46,22 @@ def _param(; symbols: _encode_batched, _param, _patches, test_mixed_image_video_image_prompt_order, touching `_encode_batched, _param, _patches`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +32/-15 (47 lines); hunks: -38,7 +38,7; -62,6 +62,7; symbols: _expand_prompt_token_ids_for_mm_handoff, _decide_do_sample_frames, touching `_expand_prompt_token_ids_for_mm_handoff, _decide_do_sample_frames`.
- Code diff details:
  - `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +166/-20 (186 lines); hunks: -10,6 +10,10; -44,14 +48,15 @@ def test_qwen3vl_disagg_video_prompt_expands_video_placehold...; symbols: test_qwen3vl_disagg_video_prompt_expands_video_placeholder, test_qwen3vl_disagg_mixed_prompt_layout_preserves_item_order
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31 (165 lines); hunks: -30,9 +30,9; -194,11 +194,11 @@ def processor(self) -> AutoProcessor:; symbols: processor, dtype, get_mm_encoder_item_metadata, _build_mm_item_metadata
  - `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +15/-64 (79 lines); hunks: -10,17 +10,20; -43,15 +46,22 @@ def _param(; symbols: _encode_batched, _param, _patches, test_mixed_image_video_image_prompt_order
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +32/-15 (47 lines); hunks: -38,7 +38,7; -62,6 +62,7; symbols: _expand_prompt_token_ids_for_mm_handoff, _decide_do_sample_frames
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -10,6 +10,10 @@
+from tensorrt_llm.disaggregated_params import DisaggregatedParams
+from tensorrt_llm.inputs.multimodal import MultimodalParams
+from tensorrt_llm.llmapi.llm import BaseLLM
+from tensorrt_llm.sampling_params import SamplingParams
@@ -44,14 +48,15 @@ def test_qwen3vl_disagg_video_prompt_expands_video_placeholder():
-    handoff = processor.build_disagg_prefill_multimodal_inputs(
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -30,9 +30,9 @@
-from tensorrt_llm.inputs.multimodal import (DisaggPrefillMultimodalInputs,
-                                            MultimodalParams)
-from tensorrt_llm.inputs.registry import MultimodalEncoderItemMetadata
+from tensorrt_llm.inputs.multimodal import (
+    MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalItemMetadata,
+    MultimodalItemPartition, MultimodalParams)
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py
@@ -10,17 +10,20 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +166/-20; `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +15/-64
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +32/-15
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20996 - [TRTLLM-15765][refactor] Remove the ModelEngine ABC and settle the executor interface

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20996
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; associated commits `0ba9f945f09b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +165/-169, 1194 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -169,7 +169,7 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs, touching `get_trtllm_inputs`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-1 (2 lines); hunks: -163,7 +163,7 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs, touching `get_trtllm_inputs`; `tensorrt_llm/_torch/models/modeling_multimodal_encoder.py` modified +1/-1 (2 lines); hunks: -132,7 +132,7 @@ class MultimodalEncoderMixin:; symbols: MultimodalEncoderMixin, touching `MultimodalEncoderMixin`; `tensorrt_llm/_torch/models/modeling_vila.py` modified +1/-1 (2 lines); hunks: -1313,7 +1313,7 @@ def get_llm(self):; symbols: get_llm, llm_checkpoint_dir, load_weights, touching `get_llm, llm_checkpoint_dir, load_weights`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -169,7 +169,7 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-1 (2 lines); hunks: -163,7 +163,7 @@ def get_trtllm_inputs(; symbols: get_trtllm_inputs
  - `tensorrt_llm/_torch/models/modeling_multimodal_encoder.py` modified +1/-1 (2 lines); hunks: -132,7 +132,7 @@ class MultimodalEncoderMixin:; symbols: MultimodalEncoderMixin
  - `tensorrt_llm/_torch/models/modeling_vila.py` modified +1/-1 (2 lines); hunks: -1313,7 +1313,7 @@ def get_llm(self):; symbols: get_llm, llm_checkpoint_dir, load_weights
  - `tensorrt_llm/_torch/pyexecutor/model_engine.py` modified +23/-34 (57 lines); hunks: -4,7 +4,6; -79,30 +78,6; symbols: ModelEngine, get_max_num_sequences, forward, warmup
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -169,7 +169,7 @@ def get_trtllm_inputs(
-            # mirror production `PyTorchModelEngine` behavior and slice the
+            # mirror production `ModelEngine` behavior and slice the
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py
@@ -163,7 +163,7 @@ def get_trtllm_inputs(
-            # mirror production `PyTorchModelEngine` behavior and slice the
+            # mirror production `ModelEngine` behavior and slice the
diff -- tensorrt_llm/_torch/models/modeling_multimodal_encoder.py
@@ -132,7 +132,7 @@ class MultimodalEncoderMixin:
-    ``AttentionMetadata`` is built by ``PyTorchModelEngine`` after model load
+    ``AttentionMetadata`` is built by ``ModelEngine`` after model load
diff -- tensorrt_llm/_torch/models/modeling_vila.py
@@ -1313,7 +1313,7 @@ def get_llm(self):
-        """Return the directory of the LLM checkpoint. Workaround for multimodal models that config is in root directory but llm checkpoint is in subdirectory. Without this, PyTor
+        """Return the directory of the LLM checkpoint. Workaround for multimodal models that config is in root directory but llm checkpoint is in subdirectory. Without this, Model
diff -- tensorrt_llm/_torch/pyexecutor/model_engine.py
@@ -4,7 +4,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py` modified +1/-1
  - runtime: `tensorrt_llm/_torch/models/modeling_multimodal_encoder.py` modified +1/-1; `tensorrt_llm/_torch/models/modeling_vila.py` modified +1/-1; `tensorrt_llm/_torch/pyexecutor/model_engine.py` modified +23/-34; `tensorrt_llm/_torch/pyexecutor/_util.py` modified +9/-11; `tensorrt_llm/_torch/pyexecutor/py_executor_creator.py` modified +5/-6; `tensorrt_llm/_torch/pyexecutor/engine/runners/encoder.py` modified +5/-5
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20932 - [None][perf] Qwen: one-launch vision RoPE and batched mRoPE prep

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20932
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `55f7033f7144`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +408/-118, 656 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +19/-2 (21 lines); hunks: -1523,7 +1523,8 @@ def apply_rope(self,; -1569,6 +1570,15 @@ def apply_rope(self,; symbols: apply_rope, forward, touching `apply_rope, forward`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +196/-1 (197 lines); hunks: -6,17 +6,19; -716,6 +718,199 @@ def fail_eager_fallback(*args: object, **kwargs: object) -...; symbols: fail_eager_fallback, test_qwen2_5_vision_attention_reuses_fused_qkv, flash_attn_rope, flashinfer_rope, touching `fail_eager_fallback, test_qwen2_5_vision_attention_reuses_fused_qkv, flash_attn_rope`; `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` modified +1/-103 (104 lines); hunks: -79,109 +79,6 @@ def forward_impl(**kwargs) -> torch.Tensor:; -198,6 +95,7 @@ def apply_rope(; symbols: forward_impl, test_qwen2_5_vision_attention_reuses_fused_qkv, flash_attn_rope, flashinfer_rope, touching `forward_impl, test_qwen2_5_vision_attention_reuses_fused_qkv, flash_attn_rope`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +19/-2 (21 lines); hunks: -1523,7 +1523,8 @@ def apply_rope(self,; -1569,6 +1570,15 @@ def apply_rope(self,; symbols: apply_rope, forward
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +196/-1 (197 lines); hunks: -6,17 +6,19; -716,6 +718,199 @@ def fail_eager_fallback(*args: object, **kwargs: object) -...; symbols: fail_eager_fallback, test_qwen2_5_vision_attention_reuses_fused_qkv, flash_attn_rope, flashinfer_rope
  - `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` modified +1/-103 (104 lines); hunks: -79,109 +79,6 @@ def forward_impl(**kwargs) -> torch.Tensor:; -198,6 +95,7 @@ def apply_rope(; symbols: forward_impl, test_qwen2_5_vision_attention_reuses_fused_qkv, flash_attn_rope, flashinfer_rope
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1523,7 +1523,8 @@ def apply_rope(self,
-                                                       torch.Tensor]] = None):
+                                                       torch.Tensor]] = None,
+                   packed_qk: Optional[torch.Tensor] = None):
@@ -1569,6 +1570,15 @@ def apply_rope(self,
+        elif packed_qk is not None:
+            # The caller supplies the Q/K prefix of the fused projection, so
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -6,17 +6,19 @@
+from unittest.mock import patch
+from test_modeling_qwen2vl import _make_vision_attention
-from tensorrt_llm._torch.models import modeling_qwen3vl
+from tensorrt_llm._torch.models import modeling_qwen2vl, modeling_qwen3vl
@@ -716,6 +718,199 @@ def fail_eager_fallback(*args: object, **kwargs: object) -> None:
+@pytest.mark.cpu_only
diff -- tests/unittest/_torch/modeling/test_modeling_qwen2vl.py
@@ -79,109 +79,6 @@ def forward_impl(**kwargs) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +19/-2
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +196/-1; `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` modified +1/-103
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20764 - [TRTLLM-14892][feat] Qualify the Qwen3.5 dense vision-language root for MX

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20764
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `df5fe6d0ca10`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +1754/-95, 2390 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-1 (5 lines); hunks: -1508,9 +1508,12 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-1 (5 lines); hunks: -1508,9 +1508,12 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1508,9 +1508,12 @@ def __init__(
+            # Zero-filled so that every rank and role starts from identical
+            # buffer bytes; weight manifests and staged-receiver checks hash
+            # and compare buffers byte for byte.
-                torch.empty(
+                torch.zeros(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20815 - [None][perf] Qwen3.5 GB300: upstream the AgentX side-branch optimizations

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20815
- Status/date: merged / 2026-11-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `5d86481f60bd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 223 files, +29353/-836, 31775 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-0 (15 lines); hunks: -145,11 +145,14 @@ def _prepare_qwen_vl_mrope_config(; -160,6 +163,12 @@ def __init__(self,; symbols: _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, __init__, call_with_text_prompt, touching `_prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-0 (15 lines); hunks: -145,11 +145,14 @@ def _prepare_qwen_vl_mrope_config(; -160,6 +163,12 @@ def __init__(self,; symbols: _prepare_qwen_vl_mrope_config, Qwen2VLInputProcessorBase, __init__, call_with_text_prompt
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -145,11 +145,14 @@ def _prepare_qwen_vl_mrope_config(
+    supports_tokenization_cache = True
+                 enable_tokenization_cache: bool = False,
@@ -160,6 +163,12 @@ def __init__(self,
+        # The text-only path tokenizes with special tokens and the cache
+        # without, so their ids match only for a tokenizer that adds none.
+        self._init_tokenization_cache(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21037 - [None][perf] Bound OpenEngine image preparation and reuse prefill state

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21037
- Status/date: merged / 2026-11-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `309426dd94d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1059/-42, 1368 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +84/-0 (84 lines); hunks: -1,6 +1,7; -147,6 +148,89 @@ class Qwen2VLInputProcessorBase(BaseMultimodalInputProcessor,; symbols: Qwen2VLInputProcessorBase, export_decode_state, restore_decode_state, __init__, touching `Qwen2VLInputProcessorBase, export_decode_state, restore_decode_state`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +84/-0 (84 lines); hunks: -1,6 +1,7; -147,6 +148,89 @@ class Qwen2VLInputProcessorBase(BaseMultimodalInputProcessor,; symbols: Qwen2VLInputProcessorBase, export_decode_state, restore_decode_state, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1,6 +1,7 @@
+import base64
@@ -147,6 +148,89 @@ class Qwen2VLInputProcessorBase(BaseMultimodalInputProcessor,
+    def export_decode_state(
+            self, multimodal_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
+        config = multimodal_data.get("mrope_config")
+        if config is None:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +84/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21339 - [None][chore] Reject per-layer KV-head configs in the generic HF weight mapper

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21339
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py`; associated commits `a962b94f2b47`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +140/-39, 226 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +14/-19 (33 lines); hunks: -1,8 +1,17; -11,17 +20,3; symbols: Qwen3VLHfWeightMapper, preprocess_weights, _head_dim, touching `Qwen3VLHfWeightMapper, preprocess_weights, _head_dim`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +14/-19 (33 lines); hunks: -1,8 +1,17; -11,17 +20,3; symbols: Qwen3VLHfWeightMapper, preprocess_weights, _head_dim
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py
@@ -1,8 +1,17 @@
-from transformers.models.qwen3_vl.configuration_qwen3_vl import (
-    Qwen3VLTextConfig,
-    Qwen3VLVisionConfig,
-)
+# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +14/-19
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20973 - [None][perf] Move vision pixel normalization from CPU to GPU

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20973
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`; associated commits `0160bf7a89f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +1500/-29, 2013 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +81/-2 (83 lines); hunks: -23,8 +23,11; -428,7 +431,13 @@ def _preprocess(; symbols: _preprocess, _get_vision_normalization, get_num_tokens_per_video, setup_attn_metadata, touching `_preprocess, _get_vision_normalization, get_num_tokens_per_video`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-4 (19 lines); hunks: -1394,17 +1394,28 @@ def call_with_text_prompt(; symbols: call_with_text_prompt, touching `call_with_text_prompt`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +646/-2 (648 lines); hunks: -4,22 +4,30; -28,6 +36,7; symbols: test_qwen3vl_vision_block_forward_end_to_end, _metadata_fixture, test_normalization_startup_follows_encoder_dtype, test_normalization_processor_uses_config, touching `test_qwen3vl_vision_block_forward_end_to_end, _metadata_fixture, test_normalization_startup_follows_encoder_dtype`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +6/-2 (8 lines); hunks: -25,7 +25,7; -45,7 +45,11 @@ def _fake_video(metadata, *, n_frames=8):; symbols: _fake_video, _call_preprocess, touching `_fake_video, _call_preprocess`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +81/-2 (83 lines); hunks: -23,8 +23,11; -428,7 +431,13 @@ def _preprocess(; symbols: _preprocess, _get_vision_normalization, get_num_tokens_per_video, setup_attn_metadata
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-4 (19 lines); hunks: -1394,17 +1394,28 @@ def call_with_text_prompt(; symbols: call_with_text_prompt
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +646/-2 (648 lines); hunks: -4,22 +4,30; -28,6 +36,7; symbols: test_qwen3vl_vision_block_forward_end_to_end, _metadata_fixture, test_normalization_startup_follows_encoder_dtype, test_normalization_processor_uses_config
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +6/-2 (8 lines); hunks: -25,7 +25,7; -45,7 +45,11 @@ def _fake_video(metadata, *, n_frames=8):; symbols: _fake_video, _call_preprocess
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -23,8 +23,11 @@
+    VisionNormalization,
+    normalize_vision_pixels,
+    vision_normalization_from_processor,
@@ -428,7 +431,13 @@ def _preprocess(
-        return self.processor(
+        do_rescale = proc_kwargs.pop("do_rescale", do_rescale)
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1394,17 +1394,28 @@ def call_with_text_prompt(
-                "pixel_values": pixel_values.to(self.dtype),
-                "image_grid_thw": processed_inputs.get('image_grid_thw')
+                "pixel_values":
+                pixel_values.to(torch.uint8 if "image" in processed_inputs.get(
+                    "vision_normalization", {}) else self.dtype),
+                "image_grid_thw":
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -4,22 +4,30 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +81/-2; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-4
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +646/-2; `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py` modified +6/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl_preprocess.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20703 - [TRTLLM-16725][refactor] BREAKING: Use a string enum for checkpoint formats and simplify checkpoint I/O helpers

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20703
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py`; associated commits `14365676e684`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +408/-181, 1649 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` modified +5/-1 (6 lines); hunks: -1,9 +1,13; symbols: Qwen2VLHfWeightMapper, touching `Qwen2VLHfWeightMapper`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +5/-1 (6 lines); hunks: -1,3 +1,6; -7,9 +10,10; symbols: Qwen3VLMoeHfWeightMapper, handle_special_instance_module, touching `Qwen3VLMoeHfWeightMapper, handle_special_instance_module`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +2/-1 (3 lines); hunks: -14,9 +14,10; symbols: Qwen3VLHfWeightMapper, preprocess_weights, touching `Qwen3VLHfWeightMapper, preprocess_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` modified +5/-1 (6 lines); hunks: -1,9 +1,13; symbols: Qwen2VLHfWeightMapper
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +5/-1 (6 lines); hunks: -1,3 +1,6; -7,9 +10,10; symbols: Qwen3VLMoeHfWeightMapper, handle_special_instance_module
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +2/-1 (3 lines); hunks: -14,9 +14,10; symbols: Qwen3VLHfWeightMapper, preprocess_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py
@@ -1,9 +1,13 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+from tensorrt_llm.checkpoint_format import CheckpointFormat
-@register_mapper("HF", "Qwen2VLForConditionalGeneration")
+@register_mapper(CheckpointFormat.HF, "Qwen2VLForConditionalGeneration")
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py
@@ -1,3 +1,6 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
@@ -7,9 +10,10 @@
+from tensorrt_llm.checkpoint_format import CheckpointFormat
-@register_mapper("HF", "Qwen3VLMoeForConditionalGeneration")
+@register_mapper(CheckpointFormat.HF, "Qwen3VLMoeForConditionalGeneration")
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py
@@ -14,9 +14,10 @@
+from tensorrt_llm.checkpoint_format import CheckpointFormat
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py` modified +5/-1; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py` modified +5/-1; `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/qwen2vl_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_moe_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen3vl_weight_mapper.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20497 - [#20138][fix] Preserve Qwen3-VL video layout across E/PD

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20497
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `28551175775f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +758/-14, 992 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +417/-3 (420 lines); hunks: -1,7 +1,11; -11,8 +15,16; symbols: test_disagg_preprocess_keeps_processor_params_and_mrope, test_qwen3vl_video_token_count_sums_single_video_grid_rows, video_handoff, test_encoder_handoff_preserves_video_timestamps, touching `test_disagg_preprocess_keeps_processor_params_and_mrope, test_qwen3vl_video_token_count_sums_single_video_grid_rows, video_handoff`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +117/-3 (120 lines); hunks: -41,7 +41,15; -536,27 +544,101 @@ def get_preferred_media_io_kwargs(self) -> Dict[str, Dict...; symbols: get_preferred_media_io_kwargs, get_disagg_prefill_inputs, build_disagg_prefill_multimodal_inputs, touching `get_preferred_media_io_kwargs, get_disagg_prefill_inputs, build_disagg_prefill_multimodal_inputs`.
- Code diff details:
  - `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +417/-3 (420 lines); hunks: -1,7 +1,11; -11,8 +15,16; symbols: test_disagg_preprocess_keeps_processor_params_and_mrope, test_qwen3vl_video_token_count_sums_single_video_grid_rows, video_handoff, test_encoder_handoff_preserves_video_timestamps
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +117/-3 (120 lines); hunks: -41,7 +41,15; -536,27 +544,101 @@ def get_preferred_media_io_kwargs(self) -> Dict[str, Dict...; symbols: get_preferred_media_io_kwargs, get_disagg_prefill_inputs, build_disagg_prefill_multimodal_inputs
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -1,7 +1,11 @@
+import json
+import pickle
+from dataclasses import asdict
+from unittest.mock import Mock, patch
@@ -11,8 +15,16 @@
-from tensorrt_llm.inputs.multimodal import MultimodalParams
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -41,7 +41,15 @@
-from ...inputs.multimodal import MultimodalItemMetadata, MultimodalItemPartition, MultimodalParams
+from ...inputs.multimodal import (
+    MultimodalInputLayout,
+    MultimodalItemMetadata,
+    MultimodalItemPartition,
+    MultimodalParams,
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +417/-3
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +117/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20802 - [None][feat] Let users choose the attention backend for each multimodal encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20802
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `ed33911e7de4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +1097/-14, 1633 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-0 (15 lines); hunks: -1461,6 +1461,13 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; -2317,6 +2324,10 @@ def _qwen_vision_input_partitions(; symbols: __init__, _qwen_vision_input_partitions, Qwen2VLModelBase, get_multimodal_item_partitions, touching `__init__, _qwen_vision_input_partitions, Qwen2VLModelBase`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-1 (8 lines); hunks: -1516,7 +1516,7 @@ def __init__(; -1617,6 +1617,10 @@ def forward(self, multimodal_params: List[MultimodalParam...; symbols: __init__, forward, Qwen3VLModelBase, _get_requests_with_mm_data, touching `__init__, forward, Qwen3VLModelBase`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +5/-0 (5 lines); hunks: -1,3 +1,6; -45,6 +48,8; symbols: Qwen3MoeVLModel, __init__, touching `Qwen3MoeVLModel, __init__`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +77/-1 (78 lines); hunks: -16,7 +16,7; -28,13 +28,17; symbols: encode, _RecordingVisionEncoder, __init__, test_qwen_encoder_backend_preserves_decoder, touching `encode, _RecordingVisionEncoder, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-0 (15 lines); hunks: -1461,6 +1461,13 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; -2317,6 +2324,10 @@ def _qwen_vision_input_partitions(; symbols: __init__, _qwen_vision_input_partitions, Qwen2VLModelBase, get_multimodal_item_partitions
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-1 (8 lines); hunks: -1516,7 +1516,7 @@ def __init__(; -1617,6 +1617,10 @@ def forward(self, multimodal_params: List[MultimodalParam...; symbols: __init__, forward, Qwen3VLModelBase, _get_requests_with_mm_data
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +5/-0 (5 lines); hunks: -1,3 +1,6; -45,6 +48,8; symbols: Qwen3MoeVLModel, __init__
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +77/-1 (78 lines); hunks: -16,7 +16,7; -28,13 +28,17; symbols: encode, _RecordingVisionEncoder, __init__, test_qwen_encoder_backend_preserves_decoder
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1461,6 +1461,13 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],
+            vision_config = self.model_config.with_encoder_attention_backend(
+                "vision")
+            if vision_config is not self.model_config:
+                # The encoder keeps no KV cache, and FlashInfer rejects FP8
+                # KV-cache quantization without one.
+                vision_config.quant_config = QuantConfig()
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1516,7 +1516,7 @@ def __init__(
-        self.model_config = model_config
+        self.model_config = model_config.with_encoder_attention_backend("vision")
@@ -1617,6 +1617,10 @@ def forward(self, multimodal_params: List[MultimodalParams]) -> List[torch.Tenso
+    supported_encoder_attention_backends = {
+        "vision": frozenset({"VANILLA", "TRTLLM", "FLASHINFER"})
+    }
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py
@@ -1,3 +1,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +15/-0; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-1; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +5/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +77/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22320 - [None][test] Reduce CPU L0 duplicate cases and pytest launches

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22320
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `eb73f14c461d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +124/-145, 365 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +20/-4 (24 lines); hunks: -1622,8 +1622,16 @@ def test_normalization_startup_follows_encoder_dtype(; -1777,8 +1785,16 @@ def test_normalization_metadata_survives_processor_output(; symbols: test_normalization_startup_follows_encoder_dtype, test_normalization_metadata_survives_processor_output, test_normalization_enabled_operations, touching `test_normalization_startup_follows_encoder_dtype, test_normalization_metadata_survives_processor_output, test_normalization_enabled_operations`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +20/-4 (24 lines); hunks: -1622,8 +1622,16 @@ def test_normalization_startup_follows_encoder_dtype(; -1777,8 +1785,16 @@ def test_normalization_metadata_survives_processor_output(; symbols: test_normalization_startup_follows_encoder_dtype, test_normalization_metadata_survives_processor_output, test_normalization_enabled_operations
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -1622,8 +1622,16 @@ def test_normalization_startup_follows_encoder_dtype(
-@pytest.mark.parametrize("enabled", [None, False, True])
-@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
+@pytest.mark.parametrize(
+    "enabled,dtype",
+    [
+        (None, torch.bfloat16),
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +20/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22442 - [TRTLLM-17964][test] Mark -k-hidden modeling/multimodal and follow-up unit tests cpu_only (batch #19)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22442
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py`; associated commits `6d1068b60fd0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +47/-27, 278 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +3/-0 (3 lines); hunks: -12,6 +12,7; -25,6 +26,8; symbols: _encode_batched, touching `_encode_batched`; `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py` modified +2/-0 (2 lines); hunks: -17,6 +17,8.
- Code diff details:
  - `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +3/-0 (3 lines); hunks: -12,6 +12,7; -25,6 +26,8; symbols: _encode_batched
  - `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py` modified +2/-0 (2 lines); hunks: -17,6 +17,8
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py
@@ -12,6 +12,7 @@
+import pytest
@@ -25,6 +26,8 @@
+pytestmark = pytest.mark.cpu_only
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py
@@ -17,6 +17,8 @@
+pytestmark = pytest.mark.cpu_only
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py` modified +3/-0; `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_mixed_modality_encoder.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_text_only_prompt.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22328 - [None][fix] BREAKING: Fix wrong Qwen-VL image positions (mRoPE) with image embeddings by passing the image grid

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22328
- Status/date: merged / 2026-11-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `33d42fadb9a6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +473/-51, 733 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +61/-40 (101 lines); hunks: -33,7 +33,7; -441,6 +441,7 @@ def get_mm_item_metadata(; symbols: get_mm_item_metadata, get_mrope_config, _infer_image_grid_thw, _attach_multimodal_embeddings_impl, touching `get_mm_item_metadata, get_mrope_config, _infer_image_grid_thw`; `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +6/-2 (8 lines); hunks: -275,15 +275,19 @@ def test_external_embeddings_reuse_common_item_metadata(mo...; symbols: test_external_embeddings_reuse_common_item_metadata, touching `test_external_embeddings_reuse_common_item_metadata`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +293/-3 (296 lines); hunks: -23,6 +23,8; -40,10 +42,15; symbols: test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity, _make_qwen_vl_embedding_processor, test_qwen_vl_embeddings_with_image_grid_match_processor_path, hf_processor_outputs, touching `test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity, _make_qwen_vl_embedding_processor, test_qwen_vl_embeddings_with_image_grid_match_processor_path`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +61/-40 (101 lines); hunks: -33,7 +33,7; -441,6 +441,7 @@ def get_mm_item_metadata(; symbols: get_mm_item_metadata, get_mrope_config, _infer_image_grid_thw, _attach_multimodal_embeddings_impl
  - `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +6/-2 (8 lines); hunks: -275,15 +275,19 @@ def test_external_embeddings_reuse_common_item_metadata(mo...; symbols: test_external_embeddings_reuse_common_item_metadata
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +293/-3 (296 lines); hunks: -23,6 +23,8; -40,10 +42,15; symbols: test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity, _make_qwen_vl_embedding_processor, test_qwen_vl_embeddings_with_image_grid_match_processor_path, hf_processor_outputs
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -33,7 +33,7 @@
-    MultimodalItemPartition, MultimodalParams)
+    MultimodalItemPartition, MultimodalParams, split_multimodal_embedding_items)
@@ -441,6 +441,7 @@ def get_mm_item_metadata(
+            item_grids = {}
@@ -449,6 +450,20 @@ def get_mm_item_metadata(
+                    item_grids[modality] = [{
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -275,15 +275,19 @@ def test_external_embeddings_reuse_common_item_metadata(model):
+    items = [
+        {"mm_embeddings": embeddings[0], "image_grid_thw": [1, 4, 4]},
+        {"mm_embeddings": embeddings[1], "image_grid_thw": [1, 6, 6]},
+    ]
-        {"prompt": "video prompt"}, {"image": embeddings}, SamplingParams()
+        {"prompt": "video prompt"}, {"image": items}, SamplingParams()
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -23,6 +23,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +61/-40
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +6/-2; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +293/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22646 - [None][fix] Tie lm_head for Qwen2-VL/Qwen2.5-VL checkpoints with tied word embeddings

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22646
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py`; associated commits `678cdbf0ee71`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +33/-0, 53 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-0 (7 lines); hunks: -2348,6 +2348,13 @@ def __init__(; symbols: __init__, touching `__init__`; `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` modified +26/-0 (26 lines); hunks: -3,8 +3,10; -204,3 +206,27 @@ def checked_rope(*args, **kwargs) -> None:; symbols: checked_rope, test_language_model_inherits_top_level_tie_word_embeddings, capture, touching `checked_rope, test_language_model_inherits_top_level_tie_word_embeddings, capture`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-0 (7 lines); hunks: -2348,6 +2348,13 @@ def __init__(; symbols: __init__
  - `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` modified +26/-0 (26 lines); hunks: -3,8 +3,10; -204,3 +206,27 @@ def checked_rope(*args, **kwargs) -> None:; symbols: checked_rope, test_language_model_inherits_top_level_tie_word_embeddings, capture
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -2348,6 +2348,13 @@ def __init__(
+        # Checkpoints set tie_word_embeddings only at the top level, but the LM
+        # is built from text_config, which lacks it in transformers>=5.
+        text_config = getattr(model_config.pretrained_config, 'text_config',
+                              None)
+        if text_config is not None:
+            text_config.tie_word_embeddings = (
diff -- tests/unittest/_torch/modeling/test_modeling_qwen2vl.py
@@ -3,8 +3,10 @@
+from transformers import Qwen2_5_VLConfig
+from tensorrt_llm._torch.model_config import ModelConfig
@@ -204,3 +206,27 @@ def checked_rope(*args, **kwargs) -> None:
+@pytest.mark.cpu_only
+@pytest.mark.parametrize("tie_word_embeddings", [True, False])
+def test_language_model_inherits_top_level_tie_word_embeddings(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py` modified +26/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen2vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22561 - [https://nvbugs/7081623][fix] Key attached multimodal embeddings for KV cache reuse

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22561
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `e9be23de678d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +590/-36, 868 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +7/-3 (10 lines); hunks: -268,9 +268,10 @@ def test_external_embeddings_reuse_common_item_metadata(mod...; -283,13 +284,16 @@ def test_external_embeddings_reuse_common_item_metadata(mo...; symbols: test_external_embeddings_reuse_common_item_metadata, test_qwen3vl_video_token_count_sums_single_video_grid_rows, touching `test_external_embeddings_reuse_common_item_metadata, test_qwen3vl_video_token_count_sums_single_video_grid_rows`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -974,7 +974,7 @@ def _make_qwen_vl_embedding_processor(model: str, prompt_ids...; symbols: _make_qwen_vl_embedding_processor, touching `_make_qwen_vl_embedding_processor`; `tensorrt_llm/inputs/multimodal_data.py` modified +42/-1 (43 lines); hunks: -4,13 +4,16; -78,6 +81,30 @@ def serialize_item(obj: object) -> bytes:; symbols: serialize_item, _numpy_has_dtype, _to_host, _array_payload, touching `serialize_item, _numpy_has_dtype, _to_host`; `tensorrt_llm/_torch/models/modeling_llava_next.py` modified +30/-8 (38 lines); hunks: -18,9 +18,9; -202,7 +202,21 @@ def expand_prompt_token_ids_for_mm(; symbols: expand_prompt_token_ids_for_mm, _postprocess, build_disagg_prefill_multimodal_inputs, _attach_multimodal_embeddings_impl, touching `expand_prompt_token_ids_for_mm, _postprocess, build_disagg_prefill_multimodal_inputs`.
- Code diff details:
  - `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +7/-3 (10 lines); hunks: -268,9 +268,10 @@ def test_external_embeddings_reuse_common_item_metadata(mod...; -283,13 +284,16 @@ def test_external_embeddings_reuse_common_item_metadata(mo...; symbols: test_external_embeddings_reuse_common_item_metadata, test_qwen3vl_video_token_count_sums_single_video_grid_rows
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -974,7 +974,7 @@ def _make_qwen_vl_embedding_processor(model: str, prompt_ids...; symbols: _make_qwen_vl_embedding_processor
  - `tensorrt_llm/inputs/multimodal_data.py` modified +42/-1 (43 lines); hunks: -4,13 +4,16; -78,6 +81,30 @@ def serialize_item(obj: object) -> bytes:; symbols: serialize_item, _numpy_has_dtype, _to_host, _array_payload
  - `tensorrt_llm/_torch/models/modeling_llava_next.py` modified +30/-8 (38 lines); hunks: -18,9 +18,9; -202,7 +202,21 @@ def expand_prompt_token_ids_for_mm(; symbols: expand_prompt_token_ids_for_mm, _postprocess, build_disagg_prefill_multimodal_inputs, _attach_multimodal_embeddings_impl
  - `tensorrt_llm/_torch/models/modeling_llama.py` modified +14/-4 (18 lines); hunks: -33,7 +33,9; -1471,9 +1473,17 @@ def _attach_multimodal_embeddings_impl(; symbols: _attach_multimodal_embeddings_impl
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -268,9 +268,10 @@ def test_external_embeddings_reuse_common_item_metadata(model):
-        text_config=SimpleNamespace(hidden_size=16),
+        text_config=SimpleNamespace(hidden_size=16, vocab_size=152064),
+    processor._processor = SimpleNamespace()
@@ -283,13 +284,16 @@ def test_external_embeddings_reuse_common_item_metadata(model):
-    params = MultimodalParams(multimodal_data=extra["multimodal_data"])
+    params = MultimodalParams(
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -974,7 +974,7 @@ def _make_qwen_vl_embedding_processor(model: str, prompt_ids: List[int]):
-        auto_processor.from_pretrained.return_value = MagicMock()
+        auto_processor.from_pretrained.return_value = MagicMock(mm_special_token_ids=None)
diff -- tensorrt_llm/inputs/multimodal_data.py
@@ -4,13 +4,16 @@
+from functools import lru_cache
+from tensorrt_llm._utils import prefer_pinned
@@ -78,6 +81,30 @@ def serialize_item(obj: object) -> bytes:
+@lru_cache(maxsize=None)
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +7/-3; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +1/-1
  - runtime: `tensorrt_llm/inputs/multimodal_data.py` modified +42/-1; `tensorrt_llm/_torch/models/modeling_llava_next.py` modified +30/-8; `tensorrt_llm/_torch/models/modeling_llama.py` modified +14/-4; `tensorrt_llm/inputs/multimodal.py` modified +10/-2; `tensorrt_llm/inputs/registry.py` modified +121/-8; `tensorrt_llm/inputs/data.py` modified +4/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22334 - [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22334
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `5f937b573483`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +744/-352, 2004 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +50/-12 (62 lines); hunks: -14,6 +14,7; -86,6 +87,46; symbols: _qwen_processor_for_media, scaled_arrays, _prepare_qwen_vl_mrope_config, _preprocess, touching `_qwen_processor_for_media, scaled_arrays, _prepare_qwen_vl_mrope_config`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-35 (42 lines); hunks: -73,6 +73,7; -384,24 +385,6 @@ def _preprocess(; symbols: _preprocess, get_num_tokens_per_video, default, touching `_preprocess, get_num_tokens_per_video, default`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +128/-1 (129 lines); hunks: -981,6 +981,131 @@ def _make_qwen_vl_embedding_processor(model: str, prompt_i...; -2032,7 +2157,9 @@ def test_normalization_processor_uses_config(; symbols: _make_qwen_vl_embedding_processor, _make_qwen_media_processor, test_qwen_mixed_media_rescale, test_qwen_raw_float_array_batch_rescale, touching `_make_qwen_vl_embedding_processor, _make_qwen_media_processor, test_qwen_mixed_media_rescale`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +50/-12 (62 lines); hunks: -14,6 +14,7; -86,6 +87,46; symbols: _qwen_processor_for_media, scaled_arrays, _prepare_qwen_vl_mrope_config, _preprocess
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-35 (42 lines); hunks: -73,6 +73,7; -384,24 +385,6 @@ def _preprocess(; symbols: _preprocess, get_num_tokens_per_video, default
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +128/-1 (129 lines); hunks: -981,6 +981,131 @@ def _make_qwen_vl_embedding_processor(model: str, prompt_i...; -2032,7 +2157,9 @@ def test_normalization_processor_uses_config(; symbols: _make_qwen_vl_embedding_processor, _make_qwen_media_processor, test_qwen_mixed_media_rescale, test_qwen_raw_float_array_batch_rescale
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -14,6 +14,7 @@
+from transformers.image_utils import is_scaled_image as _is_scaled_image
@@ -86,6 +87,46 @@
+def _qwen_processor_for_media(processor, kwargs, images, videos):
+    """Set per-request rescaling while keeping HF's other options in their original scope."""
+    if "do_rescale" in kwargs:
+        return processor
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -73,6 +73,7 @@
+    _qwen_processor_for_media,
@@ -384,24 +385,6 @@ def _preprocess(
-        # HF's Qwen3-VL processor takes a single `do_rescale` kwarg that is
-        # applied to both images and videos. Mixed pre-rescale states leave
-        # the raw side at 0-255 while the pre-rescaled side gets skipped —
-        # the ViT then produces garbage for the raw modality. Fail fast; the
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -981,6 +981,131 @@ def _make_qwen_vl_embedding_processor(model: str, prompt_ids: List[int]):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +50/-12; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +7/-35
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +128/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21333 - [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21333
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `b976c4136ca0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +2785/-211, 3881 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +49/-27 (76 lines); hunks: -184,6 +184,32 @@ def _prepare_qwen_vl_mrope_config(; -1721,22 +1747,18 @@ def __init__(self,; symbols: _prepare_qwen_vl_mrope_config, _pad_qwen_vl_mrope_deltas, Qwen2VLInputProcessorBase, __init__, touching `_prepare_qwen_vl_mrope_config, _pad_qwen_vl_mrope_deltas, Qwen2VLInputProcessorBase`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +23/-16 (39 lines); hunks: -55,7 +55,6; -72,6 +71,7; symbols: __init__, multimodal_token_ids, language_model, draft_model, touching `__init__, multimodal_token_ids, language_model`; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-0 (1 lines); hunks: -51,6 +51,7 @@ class Qwen3MoeVLModel(Qwen3VLModelBase):; symbols: Qwen3MoeVLModel, __init__, touching `Qwen3MoeVLModel, __init__`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +489/-0 (489 lines); hunks: -3,6 +3,7; -377,6 +378,494 @@ def setup_scenario(self, scenario: TestQwen3VLScenario):; symbols: setup_scenario, test_qwenvl_breakable_prefill_rejects_custom_decoder, CustomDecoder, CustomWrapper, touching `setup_scenario, test_qwenvl_breakable_prefill_rejects_custom_decoder, CustomDecoder`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +49/-27 (76 lines); hunks: -184,6 +184,32 @@ def _prepare_qwen_vl_mrope_config(; -1721,22 +1747,18 @@ def __init__(self,; symbols: _prepare_qwen_vl_mrope_config, _pad_qwen_vl_mrope_deltas, Qwen2VLInputProcessorBase, __init__
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +23/-16 (39 lines); hunks: -55,7 +55,6; -72,6 +71,7; symbols: __init__, multimodal_token_ids, language_model, draft_model
  - `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-0 (1 lines); hunks: -51,6 +51,7 @@ class Qwen3MoeVLModel(Qwen3VLModelBase):; symbols: Qwen3MoeVLModel, __init__
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +489/-0 (489 lines); hunks: -3,6 +3,7; -377,6 +378,494 @@ def setup_scenario(self, scenario: TestQwen3VLScenario):; symbols: setup_scenario, test_qwenvl_breakable_prefill_rejects_custom_decoder, CustomDecoder, CustomWrapper
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -184,6 +184,32 @@ def _prepare_qwen_vl_mrope_config(
+def _pad_qwen_vl_mrope_deltas(inputs: Dict[str, Any]) -> Dict[str, Any]:
+    """Pad the MRoPE generation deltas of breakable prefill graph inputs.
+    `_prepare_qwen_vl_mrope_config` gives one delta per generation request.
+    Pad them to the token count so their shape does not depend on the batch.
+    Updates and returns `inputs`.
+    """
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -55,7 +55,6 @@
-from ..modules.embedding import Embedding
@@ -72,6 +71,7 @@
+    _pad_qwen_vl_mrope_deltas,
@@ -1704,14 +1704,8 @@ def __init__(
-        llm_model_config = copy.deepcopy(model_config)
+        llm_model_config = model_config.deepcopy_with_shared_extra_attrs()
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py
@@ -51,6 +51,7 @@ class Qwen3MoeVLModel(Qwen3VLModelBase):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +49/-27; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +23/-16; `tensorrt_llm/_torch/models/modeling_qwen3vl_moe.py` modified +1/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +489/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17330 - [TRTLLM-8312][feat] Add multimodal encoder DP

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17330
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `373553556929`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 45 files, +5458/-316, 7190 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +26/-18 (44 lines); hunks: -75,11 +75,13; -2411,6 +2413,7 @@ class Qwen2VLModelBase(PreTrainedModel, MultimodalModelMix...; symbols: Qwen2VLModelBase, get_multimodal_item_partitions, __init__, mm_token_ids, touching `Qwen2VLModelBase, get_multimodal_item_partitions, __init__`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +8/-16 (24 lines); hunks: -30,7 +30,6; -67,6 +66,7; symbols: __init__, Qwen3VLModelBase, get_multimodal_item_partitions, touching `__init__, Qwen3VLModelBase, get_multimodal_item_partitions`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +622/-0 (622 lines); hunks: -21,6 +21,7; -49,6 +50,7; symbols: encode, test_qwen3vl_merger_mapping_is_unchanged, _make_qwen_vision_encoder, _make_qwen_vision_param, touching `encode, test_qwen3vl_merger_mapping_is_unchanged, _make_qwen_vision_encoder`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +26/-18 (44 lines); hunks: -75,11 +75,13; -2411,6 +2413,7 @@ class Qwen2VLModelBase(PreTrainedModel, MultimodalModelMix...; symbols: Qwen2VLModelBase, get_multimodal_item_partitions, __init__, mm_token_ids
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +8/-16 (24 lines); hunks: -30,7 +30,6; -67,6 +66,7; symbols: __init__, Qwen3VLModelBase, get_multimodal_item_partitions
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +622/-0 (622 lines); hunks: -21,6 +21,7; -49,6 +50,7; symbols: encode, test_qwen3vl_merger_mapping_is_unchanged, _make_qwen_vision_encoder, _make_qwen_vision_param
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -75,11 +75,13 @@
-from .modeling_multimodal_mixin import MultimodalModelMixin
+from .modeling_multimodal_mixin import (MultimodalModelMixin,
+                                        _encode_per_modality_tower,
+                                        _get_per_modality_tower_embeddings,
+                                        make_multimodal_encoder_model_config)
-    fuse_input_embeds, get_attached_multimodal_embeddings,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -30,7 +30,6 @@
-from tensorrt_llm.mapping import Mapping
@@ -67,6 +66,7 @@
+    make_multimodal_encoder_model_config,
@@ -781,19 +781,9 @@ def __init__(
-        overridden_tp_size = 1 if model_config.mapping.enable_attention_dp else None
-        if overridden_tp_size is not None:
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -21,6 +21,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +26/-18; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +8/-16
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +622/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21052 - [TRTLLM-13419][perf] Batch multimodal encoder inputs across requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21052
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `921ec5a63bba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 39 files, +2498/-917, 5240 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +66/-79 (145 lines); hunks: -6,7 +6,7; -75,9 +75,10; symbols: call_with_text_prompt, _qwen_vision_batch, _qwen_vision_groups, Qwen2VisionModelBase, touching `call_with_text_prompt, _qwen_vision_batch, _qwen_vision_groups`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +19/-51 (70 lines); hunks: -74,6 +74,8; -1435,40 +1437,22 @@ def refresh_in_place(; symbols: refresh_in_place, _qwen3vl_prepare_pixels, _qwen3vl_build_batched_input, Qwen3VisionModelBase, touching `refresh_in_place, _qwen3vl_prepare_pixels, _qwen3vl_build_batched_input`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +225/-45 (270 lines); hunks: -42,13 +42,17; -1022,6 +1026,20 @@ def capture_prepare_attn_metadata(; symbols: capture_prepare_attn_metadata, test_qwen2_5_vision_mixed_batch_attention_segments, test_qwen3_vision_patch_projection_matches_conv3d, test_qwen_vl_embeddings_on_model_without_support_raise, touching `capture_prepare_attn_metadata, test_qwen2_5_vision_mixed_batch_attention_segments, test_qwen3_vision_patch_projection_matches_conv3d`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +66/-79 (145 lines); hunks: -6,7 +6,7; -75,9 +75,10; symbols: call_with_text_prompt, _qwen_vision_batch, _qwen_vision_groups, Qwen2VisionModelBase
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +19/-51 (70 lines); hunks: -74,6 +74,8; -1435,40 +1437,22 @@ def refresh_in_place(; symbols: refresh_in_place, _qwen3vl_prepare_pixels, _qwen3vl_build_batched_input, Qwen3VisionModelBase
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +225/-45 (270 lines); hunks: -42,13 +42,17; -1022,6 +1026,20 @@ def capture_prepare_attn_metadata(; symbols: capture_prepare_attn_metadata, test_qwen2_5_vision_mixed_batch_attention_segments, test_qwen3_vision_patch_projection_matches_conv3d, test_qwen_vl_embeddings_on_model_without_support_raise
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -6,7 +6,7 @@
-from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
+from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union
@@ -75,9 +75,10 @@
-from .modeling_multimodal_mixin import (MultimodalModelMixin,
+from .modeling_multimodal_mixin import (EncoderGroup, MultimodalModelMixin,
+                                        encode_multimodal_by_groups,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -74,6 +74,8 @@
+    _qwen_vision_batch,
+    _qwen_vision_groups,
@@ -1435,40 +1437,22 @@ def refresh_in_place(
+def _qwen3vl_prepare_pixels(value: torch.Tensor, bucket: dict[str, Any]) -> torch.Tensor:
+    if value.dtype == torch.uint8:
+        shape = value.shape
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -42,13 +42,17 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +66/-79; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +19/-51
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +225/-45
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22847 - [TRTLLM-17998][feat] Precomputed Qwen-VL video embeddings

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22847
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `46cee037a583`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1490/-132, 1997 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +412/-65 (477 lines); hunks: -5,8 +5,10; -89,6 +91,9; symbols: _qwen_processor_for_media, _pad_qwen_vl_mrope_deltas, _AttachedItem, num_rows, touching `_qwen_processor_for_media, _pad_qwen_vl_mrope_deltas, _AttachedItem`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +113/-6 (119 lines); hunks: -71,6 +71,12; -95,6 +101,7; symbols: _expand_prompt_token_ids_for_mm_handoff, get_mm_encoder_attention_metadata_capacity, _external_embedding_width, _resolve_external_video_timing, touching `_expand_prompt_token_ids_for_mm_handoff, get_mm_encoder_attention_metadata_capacity, _external_embedding_width`; `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +22/-6 (28 lines); hunks: -268,11 +268,20 @@ def test_external_embeddings_reuse_common_item_metadata(mo...; -281,14 +290,21 @@ def test_external_embeddings_reuse_common_item_metadata(mo...; symbols: test_external_embeddings_reuse_common_item_metadata, touching `test_external_embeddings_reuse_common_item_metadata`; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +94/-14 (108 lines); hunks: -3,6 +3,7; -1473,7 +1474,12 @@ def _make_qwen_vl_embedding_processor(model: str, prompt_...; symbols: _make_qwen_vl_embedding_processor, test_qwen_vl_embeddings_with_image_grid_match_processor_path, tokenize, hf_processor_outputs, touching `_make_qwen_vl_embedding_processor, test_qwen_vl_embeddings_with_image_grid_match_processor_path, tokenize`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +412/-65 (477 lines); hunks: -5,8 +5,10; -89,6 +91,9; symbols: _qwen_processor_for_media, _pad_qwen_vl_mrope_deltas, _AttachedItem, num_rows
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +113/-6 (119 lines); hunks: -71,6 +71,12; -95,6 +101,7; symbols: _expand_prompt_token_ids_for_mm_handoff, get_mm_encoder_attention_metadata_capacity, _external_embedding_width, _resolve_external_video_timing
  - `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +22/-6 (28 lines); hunks: -268,11 +268,20 @@ def test_external_embeddings_reuse_common_item_metadata(mo...; -281,14 +290,21 @@ def test_external_embeddings_reuse_common_item_metadata(mo...; symbols: test_external_embeddings_reuse_common_item_metadata
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +94/-14 (108 lines); hunks: -3,6 +3,7; -1473,7 +1474,12 @@ def _make_qwen_vl_embedding_processor(model: str, prompt_...; symbols: _make_qwen_vl_embedding_processor, test_qwen_vl_embeddings_with_image_grid_match_processor_path, tokenize, hf_processor_outputs
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -5,8 +5,10 @@
+from dataclasses import dataclass
-from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union
+from typing import (TYPE_CHECKING, Any, Callable, ClassVar, Dict, FrozenSet,
+                    List, Mapping, Optional, Tuple, Union)
@@ -89,6 +91,9 @@
+if TYPE_CHECKING:
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -71,6 +71,12 @@
+    _as_float_tuple,
+    _as_int_tuple,
+    _as_positive_float,
+    _attached_length,
+    _AttachedItem,
+    _check_prompt_mrope_positions_fit_table,
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -268,11 +268,20 @@ def test_external_embeddings_reuse_common_item_metadata(model):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +412/-65; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +113/-6
  - tests: `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +22/-6; `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +94/-14
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22635 - [TRTLLM-18000][feat] Accept precomputed prompt_embeds on the PyTorch backend

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22635
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `e64b2cf2ce54`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +3671/-114, 5051 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +19/-4 (23 lines); hunks: -83,11 +83,11; -2732,6 +2732,14 @@ def _check_prompt_mrope_positions_fit_table(request: "Llm...; symbols: _check_prompt_mrope_positions_fit_table, Qwen2VLModelBase, prompt_embeds_config_unsupported_reason, forward, touching `_check_prompt_mrope_positions_fit_table, Qwen2VLModelBase, prompt_embeds_config_unsupported_reason`; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +8/-0 (8 lines); hunks: -89,6 +89,7; -1629,6 +1630,13 @@ def forward(self, multimodal_params: List[MultimodalParam...; symbols: forward, Qwen3VLModelBase, prompt_embeds_config_unsupported_reason, touching `forward, Qwen3VLModelBase, prompt_embeds_config_unsupported_reason`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +19/-4 (23 lines); hunks: -83,11 +83,11; -2732,6 +2732,14 @@ def _check_prompt_mrope_positions_fit_table(request: "Llm...; symbols: _check_prompt_mrope_positions_fit_table, Qwen2VLModelBase, prompt_embeds_config_unsupported_reason, forward
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +8/-0 (8 lines); hunks: -89,6 +89,7; -1629,6 +1630,13 @@ def forward(self, multimodal_params: List[MultimodalParam...; symbols: forward, Qwen3VLModelBase, prompt_embeds_config_unsupported_reason
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -83,11 +83,11 @@
-    _install_processor_output_validation_filter, find_input_mm_embeds,
-    fuse_input_embeds, get_attached_multimodal_embeddings)
+    _install_processor_output_validation_filter, apply_prompt_embeds_overlay,
+    find_input_mm_embeds, fuse_input_embeds, get_attached_multimodal_embeddings)
-                             filter_weights, register_auto_model,
-                             register_vision_encoder)
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -89,6 +89,7 @@
+    prompt_embeds_unsupported_reason,
@@ -1629,6 +1630,13 @@ def forward(self, multimodal_params: List[MultimodalParams]) -> List[torch.Tenso
+    # mRoPE positions of prompt-embedding rows are text positions.
+    supports_prompt_embeds = True
+    def prompt_embeds_config_unsupported_reason(self) -> Optional[str]:
+        """Refuse what the language model refuses."""
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +19/-4; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +8/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23476 - [None][feat] Add Qwen4-35B-A3B model support and RTX PRO 6000 recipes

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23476
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; associated commits `8629ecdf7d6b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +268/-20, 451 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -445,7 +445,7 @@ def __init__(self,; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1 (2 lines); hunks: -445,7 +445,7 @@ def __init__(self,; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -445,7 +445,7 @@ def __init__(self,
-            model_path)
+            model_path, trust_remote_code=trust_remote_code)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23620 - [None][fix] Preserve Qwen4 structured content parts and native token-ID multimodal expansion

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23620
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `b4030109e4b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +759/-58, 1162 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-2 (13 lines); hunks: -465,9 +465,11 @@ def get_rope_index(; -477,6 +479,10 @@ def _preprocess(; symbols: get_rope_index, _preprocess, touching `get_rope_index, _preprocess`; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-4 (11 lines); hunks: -1781,7 +1781,12 @@ def call_with_text_prompt(; -1809,7 +1814,7 @@ def call_with_text_prompt(; symbols: call_with_text_prompt, _package_processed_inputs, touching `call_with_text_prompt, _package_processed_inputs`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-2 (13 lines); hunks: -465,9 +465,11 @@ def get_rope_index(; -477,6 +479,10 @@ def _preprocess(; symbols: get_rope_index, _preprocess
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-4 (11 lines); hunks: -1781,7 +1781,12 @@ def call_with_text_prompt(; -1809,7 +1814,7 @@ def call_with_text_prompt(; symbols: call_with_text_prompt, _package_processed_inputs
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -465,9 +465,11 @@ def get_rope_index(
-        text: Dict[str, Any],
+        text: Optional[Any],
+        *,
+        input_ids: Optional[List[int]] = None,
@@ -477,6 +479,10 @@ def _preprocess(
+        reserved = {"text", "input_ids"} & mm_processor_kwargs.keys()
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1781,7 +1781,12 @@ def call_with_text_prompt(
+        return self._package_processed_inputs(processed_inputs)
+    def _package_processed_inputs(
+        self,
+        processed_inputs: Dict[str, Any],
+    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
@@ -1809,7 +1814,7 @@ def call_with_text_prompt(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +11/-2; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +7/-4
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tensorrt_llm/_torch/models/modeling_qwen2vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23666 - [None][test] Remove outdated and orphaned PyTorch modeling unit tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23666
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `ef3df2571107`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 47 files, +471/-10865, 6638 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +24/-1 (25 lines); hunks: -17,7 +17,6; -1248,6 +1247,30 @@ def fail_eager_fallback(*args: object, **kwargs: object)...; symbols: fail_eager_fallback, _make_vision_attention, forward_impl, touching `fail_eager_fallback, _make_vision_attention, forward_impl`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +24/-1 (25 lines); hunks: -17,7 +17,6; -1248,6 +1247,30 @@ def fail_eager_fallback(*args: object, **kwargs: object)...; symbols: fail_eager_fallback, _make_vision_attention, forward_impl
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -17,7 +17,6 @@
-from test_modeling_qwen2vl import _make_vision_attention
@@ -1248,6 +1247,30 @@ def fail_eager_fallback(*args: object, **kwargs: object) -> None:
+def _make_vision_attention(
+    fused_qkv: torch.Tensor, *, head_dim: int, support_fused_qkv: bool
+) -> tuple[modeling_qwen2vl.Qwen2_5_VLVisionAttention, dict[str, object]]:
+    attention = modeling_qwen2vl.Qwen2_5_VLVisionAttention.__new__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +24/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22950 - [None][fix] Release the encoder's exported embedding handles when EPD prefill rejects a request before opening them

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22950
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `a4c06cf5e4c3`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +806/-140, 1139 patch lines available.

- `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +462/-0 (462 lines); hunks: -14,6 +14,10; -727,3 +731,461 @@ def test_prefill_drops_consumed_layout_before_executor(vid...; symbols: test_prefill_drops_consumed_layout_before_executor, test_prefill_releases_each_handoff_export_it_does_not_submit, export, record_cpu_release
- `tensorrt_llm/inputs/multimodal.py` modified +18/-6 (24 lines); hunks: -1165,17 +1165,17 @@ def _apply_tensor_operation(; -1229,10 +1229,22 @@ def _apply_tensor_operation(; symbols: _apply_tensor_operation, _detach_handles, release_handles, to_handle
- `tensorrt_llm/llmapi/llm.py` modified +219/-119 (338 lines); hunks: -83,6 +83,55; -962,6 +1011,21 @@ def generate(; symbols: _handoff_exports, _release_unsubmitted_exports, RequestOutput, generate
- `tensorrt_llm/_torch/disaggregation/encoder_output.py` modified +18/-5 (23 lines); hunks: -219,12 +219,25 @@ def release_encoder_result(result: Any) -> bool:; -545,8 +558,8 @@ def prepare(; symbols: release_encoder_result, PrefillResultExports, __init__, prepare
- `tensorrt_llm/grpc/openengine/servicer.py` modified +6/-1 (7 lines); hunks: -680,7 +680,12 @@ def prepare_encoder_input() -> Any:; symbols: prepare_encoder_input
- `tensorrt_llm/_torch/disaggregation/encoder_nixl.py` modified +1/-1 (2 lines); hunks: -622,8 +622,8 @@ def prepare(; symbols: prepare

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -14,6 +14,10 @@
+from tensorrt_llm._torch.shared_tensor import (
+    SharedTensorContainer,
+    _SharedTensorRebuildMethodRegistry,
+)
@@ -727,3 +731,461 @@ def test_prefill_drops_consumed_layout_before_executor(video_handoff, preprocess
+@pytest.mark.parametrize(
diff -- tensorrt_llm/inputs/multimodal.py
@@ -1165,17 +1165,17 @@ def _apply_tensor_operation(
-            if operation in ("to_tensor", "release_handles"
+            if operation in ("to_tensor", "detach_handles"
+                if operation == "detach_handles":
+                    kwargs["detached"].append(input_data)
+                    return None
-                    if operation == "release_handles":
diff -- tensorrt_llm/llmapi/llm.py
@@ -83,6 +83,55 @@
```

### PR #23630 - [None][test] Enable Pyrefly missing-attribute checks in tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23630
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `be0ef84367a5`
- Generated inventory (not a manual audit): GitHub files API, 479 files, +3945/-2004, 19216 patch lines available.

- `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +8/-7 (15 lines); hunks: -28,7 +28,7; -168,7 +168,8 @@ def test_disagg_image_processors_return_common_params(model):; symbols: test_disagg_image_processors_return_common_params, test_disagg_preprocess_keeps_processor_params_and_mrope, test_encoder_layout_survives_handoff_serialization, test_prefill_consumes_encoder_layout_and_rejects_stale_positions
- `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +27/-17 (44 lines); hunks: -19,6 +19,7; -501,8 +502,11 @@ def test_qwen3vl_breakable_inputs_text_clears_stale_visual_...; symbols: test_qwen3vl_breakable_inputs_text_clears_stale_visual_features, test_qwenvl_breakable_graphs_read_model_buffers_in_place, register_buffer, text_step
- `tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py` modified +3/-0 (3 lines); hunks: -23,6 +23,9 @@ class ConsumableWeightsDict:; symbols: ConsumableWeightsDict, __init__
- `tensorrt_llm/_torch/pyexecutor/py_executor.py` modified +85/-58 (143 lines); hunks: -19,7 +19,7; -58,6 +58,7; symbols: PyExecutor, _initialize_execution, on_detected, _maybe_record_hang_diagnostic_phase
- `tensorrt_llm/executor/zmq_wire/codec.py` modified +66/-55 (121 lines); hunks: -124,7 +124,7 @@ def put_blob(; -135,10 +135,10 @@ def get_blob(; symbols: put_blob, get_blob, track_shm
- `tensorrt_llm/llmapi/llm.py` modified +68/-9 (77 lines); hunks: -24,7 +24,7; -35,7 +35,8; symbols: RequestOutput, __init__, BaseLLM, _validate_prepared_media
- `tensorrt_llm/contracts/engine/v1/wire_codec.py` modified +42/-28 (70 lines); hunks: -148,11 +148,22 @@ class FrameRow:; -165,7 +176,7 @@ def encode_frame(; symbols: FrameRow, parsed_extra, encode_frame, _encode_frame_python
- `tensorrt_llm/_torch/utils.py` modified +36/-25 (61 lines); hunks: -8,7 +8,7; -23,30 +23,41; symbols: AuxStreamType, EventType, is_gdn_replay_enabled

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -28,7 +28,7 @@
-from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs
+from tensorrt_llm.llmapi.llm import LLM, BaseLLM, PreprocessedInputs
@@ -168,7 +168,8 @@ def test_disagg_image_processors_return_common_params(model):
-    processor._media_placeholder_token_id = _IMAGE_TOKEN_ID
+    if isinstance(processor, KimiK25InputProcessor):
+        processor._media_placeholder_token_id = _IMAGE_TOKEN_ID
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -19,6 +19,7 @@
+from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
@@ -501,8 +502,11 @@ def test_qwen3vl_breakable_inputs_text_clears_stale_visual_features(num_levels):
+    buffer_ptr = None
-        model.deepstack_input_embeds = torch.full((num_levels, 8, 4), 7.0)
+        deepstack_buffer = torch.full((num_levels, 8, 4), 7.0)
+        model.deepstack_input_embeds = deepstack_buffer
diff -- tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py
@@ -23,6 +23,9 @@ class ConsumableWeightsDict:
```

### PR #22450 - [TRTLLM-17780][feat] Add MultimodalModelForCausalLM for Modeling V2 vision-language models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22450
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `1638b6015aa6`
- Generated inventory (not a manual audit): GitHub files API, 103 files, +3954/-2379, 9753 patch lines available.

- `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +16/-27 (43 lines); hunks: -83,8 +83,9; -1112,6 +1113,18 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, _dummy_mm_data_for_grids, _package_processed_inputs, _qwen_vision_batch
- `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-19 (20 lines); hunks: -25,6 +25,7; -80,7 +81,6; symbols: refresh_in_place, _qwen3vl_prepare_pixels, _qwen3vl_build_batched_input, Qwen3VisionModelBase
- `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +29/-7 (36 lines); hunks: -23,7 +23,10; -43,8 +46,10; symbols: test_qwen3vl_breakable_inputs_preserve_fused_visual_features, test_qwen3vl_cache_and_scheduler_require_local_encoder, test_qwen3vl_deepstack_fusion_reuses_registered_buffer, EncoderFinished

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -83,8 +83,9 @@
-    _install_processor_output_validation_filter, apply_prompt_embeds_overlay,
-    find_input_mm_embeds, fuse_input_embeds, get_attached_multimodal_embeddings)
+    _install_processor_output_validation_filter, _qwen_vision_batch,
+    apply_prompt_embeds_overlay, find_input_mm_embeds, fuse_input_embeds,
+    get_attached_multimodal_embeddings)
@@ -1112,6 +1113,18 @@ def get_dummy_mm_data(
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -25,6 +25,7 @@
+    _qwen3vl_build_batched_input,
@@ -80,7 +81,6 @@
-    _qwen_vision_batch,
@@ -1529,24 +1529,6 @@ def refresh_in_place(
-def _qwen3vl_prepare_pixels(value: torch.Tensor, bucket: dict[str, Any]) -> torch.Tensor:
-    if value.dtype == torch.uint8:
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -23,7 +23,10 @@
```

### PR #23069 - [#23066][perf] Reuse the next image and video positions in Qwen-VL mRoPE preprocessing

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23069
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tests/unittest/_torch/modeling/test_qwen2vl_mrope.py`; associated commits `7005454cf681`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +68/-8, 90 patch lines available.

- `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +9/-8 (17 lines); hunks: -1354,20 +1354,21 @@ def get_rope_index(; symbols: get_rope_index
- `tests/unittest/_torch/modeling/test_qwen2vl_mrope.py` added +59/-0 (59 lines); hunks: -0,0 +1,59; symbols: test_mrope_positions_for_mixed_media_spans, count_searches

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -1354,20 +1354,21 @@ def get_rope_index(
-            has_image = image_token_id in seq_list
-            has_video = video_token_id in seq_list
+            # A video can have many frame spans before the next image. Reuse
+            # either modality's next position until the cursor passes it.
+            ed_image = ed_video = -1
-                if has_image and remain_images > 0:
diff -- tests/unittest/_torch/modeling/test_qwen2vl_mrope.py
@@ -0,0 +1,59 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+import sys
+import pytest
+import torch
+from transformers import Qwen2_5_VLConfig
```

### PR #22831 - [#20141][fix] Share one video frame plan between the loader and the model processor

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22831
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`; associated commits `b203a9118552`
- Generated inventory (not a manual audit): GitHub files API, 47 files, +2705/-400, 4557 patch lines available.

- `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +17/-128 (145 lines); hunks: -80,7 +80,6; -203,61 +202,6 @@ def _expand_prompt_token_ids_for_mm_handoff(; symbols: _expand_prompt_token_ids_for_mm_handoff, _decide_do_sample_frames, default, Qwen3VLInputProcessorBase
- `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +87/-29 (116 lines); hunks: -37,6 +37,7; -304,13 +305,16 @@ def _as_float_tuple(value: Any, name: str) -> Tuple[float,...; symbols: _as_float_tuple, _as_positive_float, Qwen2VLInputProcessorBase, export_decode_state
- `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +403/-6 (409 lines); hunks: -29,7 +29,11; -143,6 +147,8 @@ def __repr__(self) -> str:; symbols: __repr__, TestQwen3VL, get_model_config, _make_qwen_media_processor

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -80,7 +80,6 @@
-    _qwen_processor_for_media,
@@ -203,61 +202,6 @@ def _expand_prompt_token_ids_for_mm_handoff(
-def _decide_do_sample_frames(
-    video_datas: Optional[List[Any]],
-    mm_processor_kwargs: Dict[str, Any],
-) -> bool:
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -37,6 +37,7 @@
+from tensorrt_llm.inputs.video import VideoFrameSampler, prepare_video_inputs
@@ -304,13 +305,16 @@ def _as_float_tuple(value: Any, name: str) -> Tuple[float, ...]:
-def _as_positive_float(value: Any, name: str) -> float:
-    """Convert a scalar to a finite positive float."""
+def _as_positive_float(value: Any,
+                       name: str,
diff -- tests/unittest/_torch/modeling/test_modeling_qwen3vl.py
@@ -29,7 +29,11 @@
```

### PR #23036 - [https://nvbugs/6858509][fix] Fail only the media request on workers without a multimodal encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23036
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`, `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py`, `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py`; associated commits `610396f51443`
- Generated inventory (not a manual audit): GitHub files API, 36 files, +591/-81, 1268 patch lines available.

- `tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py` modified +8/-2 (10 lines); hunks: -881,7 +881,10 @@ def export(size, tag):; -1000,7 +1003,10 @@ def test_batched_generate_isolates_scalar_disaggregated_p...; symbols: export, test_batched_generate_isolates_scalar_disaggregated_params_and_rejects_share
- `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +2/-3 (5 lines); hunks: -30,7 +30,6; -2815,8 +2814,8 @@ def __init__(; symbols: __init__
- `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +2/-3 (5 lines); hunks: -24,7 +24,6; -1779,7 +1778,7 @@ def __init__(; symbols: __init__
- `tests/unittest/_torch/modeling/test_modeling_qwen3vl.py` modified +32/-2 (34 lines); hunks: -15,8 +15,14; -410,7 +416,8 @@ class CustomDecoder(Qwen2ForCausalLM):; symbols: CustomDecoder, CustomWrapper, test_multimodal_constructor_admission, test_qwen25vl_breakable_prefill_rejects_decoder_equal_by_name

```diff
diff -- tests/unittest/_torch/multimodal/test_qwen3vl_disagg_prompt.py
@@ -881,7 +881,10 @@ def export(size, tag):
-        mm_encoder_only=False, return_perf_metrics=False, multimodal_config=None
+        mm_encoder_only=False,
+        disable_mm_encoder=False,
+        return_perf_metrics=False,
+        multimodal_config=None,
@@ -1000,7 +1003,10 @@ def test_batched_generate_isolates_scalar_disaggregated_params_and_rejects_share
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -30,7 +30,6 @@
-from tensorrt_llm._torch.models.modeling_multimodal_utils import _is_mm_disagg
@@ -2815,8 +2814,8 @@ def __init__(
-        # Normal worker owns encoder. MM E/P prefill worker gets attached embeddings.
-        if not _is_mm_disagg():
+        # A worker without an encoder gets attached embeddings.
+        if not model_config.disable_mm_encoder:
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -24,7 +24,6 @@
```

### PR #24431 - [None][fix] Resolve Pyrefly diagnostics in production Python code

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24431
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen2vl.py`, `tensorrt_llm/_torch/models/modeling_qwen3vl.py`; associated commits `e47847e670ca`
- Generated inventory (not a manual audit): GitHub files API, 281 files, +3095/-1319, 11841 patch lines available.

- `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +9/-6 (15 lines); hunks: -15,7 +15,7; -440,7 +440,7 @@ def restore_decode_state(; symbols: restore_decode_state, __init__, config, tokenizer
- `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +1/-1 (2 lines); hunks: -1595,7 +1595,7 @@ def __init__(; symbols: __init__

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen2vl.py
@@ -15,7 +15,7 @@
-                          PreTrainedModel)
+                          PreTrainedModel, PreTrainedTokenizerBase)
@@ -440,7 +440,7 @@ def restore_decode_state(
-                 tokenizer: AutoTokenizer,
+                 tokenizer: Optional[PreTrainedTokenizerBase],
@@ -451,8 +451,10 @@ def __init__(self,
diff -- tensorrt_llm/_torch/models/modeling_qwen3vl.py
@@ -1595,7 +1595,7 @@ def __init__(
-        model_config.pretrained_config.disable_fuse_rope = disable_fuse_rope
+        setattr(model_config.pretrained_config, "disable_fuse_rope", disable_fuse_rope)
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
