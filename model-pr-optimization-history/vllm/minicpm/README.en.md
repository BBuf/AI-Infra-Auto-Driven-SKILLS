# vLLM MiniCPM / MiniCPM-V / MiniCPM-o Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/openbmb/MiniCPM-OCR-1.0.yaml` | [#68078](https://github.com/vllm-project/vllm/pull/68078) |
| `recipes/models/openbmb/MiniCPM-V-4.6.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302) |
| `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` | [#70990](https://github.com/vllm-project/vllm/pull/70990), [#72706](https://github.com/vllm-project/vllm/pull/72706) |
| `recipes/models/openbmb/MiniCPM5-1B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302) |
| `recipes/models/openbmb/MiniCPM5-2B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302) |
| `tests/lora/test_minicpmv_tp.py` | [#7199](https://github.com/vllm-project/vllm/pull/7199), [#9057](https://github.com/vllm-project/vllm/pull/9057), [#11234](https://github.com/vllm-project/vllm/pull/11234), [#12628](https://github.com/vllm-project/vllm/pull/12628), [#13971](https://github.com/vllm-project/vllm/pull/13971), [#14810](https://github.com/vllm-project/vllm/pull/14810), [#15867](https://github.com/vllm-project/vllm/pull/15867), [#15920](https://github.com/vllm-project/vllm/pull/15920), [#16624](https://github.com/vllm-project/vllm/pull/16624), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#26247](https://github.com/vllm-project/vllm/pull/26247), [#26752](https://github.com/vllm-project/vllm/pull/26752), ... (17 total) |
| `tests/model_executor/test_minicpmv.py` | [#54633](https://github.com/vllm-project/vllm/pull/54633), [#55485](https://github.com/vllm-project/vllm/pull/55485), [#58674](https://github.com/vllm-project/vllm/pull/58674), [#67673](https://github.com/vllm-project/vllm/pull/67673) |
| `tests/model_executor/test_minicpmv4_7.py` | [#58674](https://github.com/vllm-project/vllm/pull/58674), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#71257](https://github.com/vllm-project/vllm/pull/71257), [#75585](https://github.com/vllm-project/vllm/pull/75585) |
| `tests/models/multimodal/generation_ppl_test/test_minicpmv.py` | [#75585](https://github.com/vllm-project/vllm/pull/75585) |
| `tests/models/multimodal/processing/test_minicpm_ocr.py` | [#63095](https://github.com/vllm-project/vllm/pull/63095), [#64105](https://github.com/vllm-project/vllm/pull/64105), [#68623](https://github.com/vllm-project/vllm/pull/68623) |
| `tests/models/multimodal/processing/test_minicpmv.py` | [#48413](https://github.com/vllm-project/vllm/pull/48413), [#54501](https://github.com/vllm-project/vllm/pull/54501), [#64342](https://github.com/vllm-project/vllm/pull/64342), [#68096](https://github.com/vllm-project/vllm/pull/68096), [#68623](https://github.com/vllm-project/vllm/pull/68623) |
| `tests/parser/engine/test_minicpmv_reasoning.py` | [#58674](https://github.com/vllm-project/vllm/pull/58674), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `tests/tool_parsers/test_minicpm5xml_tool_parser.py` | [#43175](https://github.com/vllm-project/vllm/pull/43175), [#48846](https://github.com/vllm-project/vllm/pull/48846), [#54492](https://github.com/vllm-project/vllm/pull/54492), [#62142](https://github.com/vllm-project/vllm/pull/62142), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#64518](https://github.com/vllm-project/vllm/pull/64518), [#69128](https://github.com/vllm-project/vllm/pull/69128) |
| `vllm/model_executor/models/minicpm.py` | [#3893](https://github.com/vllm-project/vllm/pull/3893), [#3950](https://github.com/vllm-project/vllm/pull/3950), [#4087](https://github.com/vllm-project/vllm/pull/4087), [#4097](https://github.com/vllm-project/vllm/pull/4097), [#4373](https://github.com/vllm-project/vllm/pull/4373), [#4412](https://github.com/vllm-project/vllm/pull/4412), [#4442](https://github.com/vllm-project/vllm/pull/4442), [#4751](https://github.com/vllm-project/vllm/pull/4751), [#4893](https://github.com/vllm-project/vllm/pull/4893), [#5018](https://github.com/vllm-project/vllm/pull/5018), [#5896](https://github.com/vllm-project/vllm/pull/5896), [#6758](https://github.com/vllm-project/vllm/pull/6758), ... (66 total) |
| `vllm/model_executor/models/minicpm3.py` | [#7168](https://github.com/vllm-project/vllm/pull/7168), [#8297](https://github.com/vllm-project/vllm/pull/8297), [#8464](https://github.com/vllm-project/vllm/pull/8464), [#9286](https://github.com/vllm-project/vllm/pull/9286), [#10205](https://github.com/vllm-project/vllm/pull/10205), [#10558](https://github.com/vllm-project/vllm/pull/10558), [#10682](https://github.com/vllm-project/vllm/pull/10682), [#10751](https://github.com/vllm-project/vllm/pull/10751), [#11924](https://github.com/vllm-project/vllm/pull/11924), [#12628](https://github.com/vllm-project/vllm/pull/12628), [#13166](https://github.com/vllm-project/vllm/pull/13166), [#13555](https://github.com/vllm-project/vllm/pull/13555), ... (23 total) |
| `vllm/model_executor/models/minicpm_eagle.py` | [#18943](https://github.com/vllm-project/vllm/pull/18943), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#24862](https://github.com/vllm-project/vllm/pull/24862), [#25345](https://github.com/vllm-project/vllm/pull/25345), [#26247](https://github.com/vllm-project/vllm/pull/26247), [#26633](https://github.com/vllm-project/vllm/pull/26633), [#27583](https://github.com/vllm-project/vllm/pull/27583), [#28382](https://github.com/vllm-project/vllm/pull/28382), [#28542](https://github.com/vllm-project/vllm/pull/28542), [#28549](https://github.com/vllm-project/vllm/pull/28549), [#29611](https://github.com/vllm-project/vllm/pull/29611), [#31669](https://github.com/vllm-project/vllm/pull/31669), ... (17 total) |
| `vllm/model_executor/models/minicpm_ocr.py` | [#63095](https://github.com/vllm-project/vllm/pull/63095), [#64105](https://github.com/vllm-project/vllm/pull/64105), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#68623](https://github.com/vllm-project/vllm/pull/68623) |
| `vllm/model_executor/models/minicpmo.py` | [#12069](https://github.com/vllm-project/vllm/pull/12069), [#12553](https://github.com/vllm-project/vllm/pull/12553), [#12628](https://github.com/vllm-project/vllm/pull/12628), [#13215](https://github.com/vllm-project/vllm/pull/13215), [#13380](https://github.com/vllm-project/vllm/pull/13380), [#13555](https://github.com/vllm-project/vllm/pull/13555), [#13964](https://github.com/vllm-project/vllm/pull/13964), [#13968](https://github.com/vllm-project/vllm/pull/13968), [#14417](https://github.com/vllm-project/vllm/pull/14417), [#14806](https://github.com/vllm-project/vllm/pull/14806), [#15337](https://github.com/vllm-project/vllm/pull/15337), [#15487](https://github.com/vllm-project/vllm/pull/15487), ... (60 total) |
| `vllm/model_executor/models/minicpmv.py` | [#4087](https://github.com/vllm-project/vllm/pull/4087), [#5724](https://github.com/vllm-project/vllm/pull/5724), [#6939](https://github.com/vllm-project/vllm/pull/6939), [#7020](https://github.com/vllm-project/vllm/pull/7020), [#7109](https://github.com/vllm-project/vllm/pull/7109), [#7122](https://github.com/vllm-project/vllm/pull/7122), [#7126](https://github.com/vllm-project/vllm/pull/7126), [#7168](https://github.com/vllm-project/vllm/pull/7168), [#7199](https://github.com/vllm-project/vllm/pull/7199), [#7273](https://github.com/vllm-project/vllm/pull/7273), [#7410](https://github.com/vllm-project/vllm/pull/7410), [#7417](https://github.com/vllm-project/vllm/pull/7417), ... (157 total) |
| `vllm/model_executor/models/minicpmv4_6.py` | [#41254](https://github.com/vllm-project/vllm/pull/41254), [#41359](https://github.com/vllm-project/vllm/pull/41359), [#43213](https://github.com/vllm-project/vllm/pull/43213), [#44509](https://github.com/vllm-project/vllm/pull/44509), [#44980](https://github.com/vllm-project/vllm/pull/44980), [#45244](https://github.com/vllm-project/vllm/pull/45244), [#45918](https://github.com/vllm-project/vllm/pull/45918), [#46740](https://github.com/vllm-project/vllm/pull/46740), [#47058](https://github.com/vllm-project/vllm/pull/47058), [#49193](https://github.com/vllm-project/vllm/pull/49193), [#49417](https://github.com/vllm-project/vllm/pull/49417), [#52136](https://github.com/vllm-project/vllm/pull/52136), ... (29 total) |
| `vllm/model_executor/models/minicpmv4_7.py` | [#58674](https://github.com/vllm-project/vllm/pull/58674), [#62702](https://github.com/vllm-project/vllm/pull/62702), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/minicpm5_moe/__init__.py` | [#69127](https://github.com/vllm-project/vllm/pull/69127) |
| `vllm/models/minicpm5_moe/nvidia/__init__.py` | [#69127](https://github.com/vllm-project/vllm/pull/69127) |
| `vllm/models/minicpm5_moe/nvidia/attention.py` | [#69127](https://github.com/vllm-project/vllm/pull/69127) |
| `vllm/models/minicpm5_moe/nvidia/model.py` | [#69127](https://github.com/vllm-project/vllm/pull/69127), [#71719](https://github.com/vllm-project/vllm/pull/71719) |
| `vllm/parser/minicpmv.py` | [#58674](https://github.com/vllm-project/vllm/pull/58674), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/reasoning/minicpmv_reasoning_parser.py` | [#58674](https://github.com/vllm-project/vllm/pull/58674) |
| `vllm/tool_parsers/minicpm5xml_tool_parser.py` | [#43175](https://github.com/vllm-project/vllm/pull/43175), [#44346](https://github.com/vllm-project/vllm/pull/44346), [#48846](https://github.com/vllm-project/vllm/pull/48846), [#54492](https://github.com/vllm-project/vllm/pull/54492), [#60522](https://github.com/vllm-project/vllm/pull/60522), [#64518](https://github.com/vllm-project/vllm/pull/64518), [#69128](https://github.com/vllm-project/vllm/pull/69128) |
| `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` | [#23586](https://github.com/vllm-project/vllm/pull/23586), [#27752](https://github.com/vllm-project/vllm/pull/27752) |
| `vllm/transformers_utils/configs/minicpm5_moe.py` | [#69127](https://github.com/vllm-project/vllm/pull/69127) |
| `vllm/transformers_utils/processors/minicpmo.py` | [#41359](https://github.com/vllm-project/vllm/pull/41359), [#44282](https://github.com/vllm-project/vllm/pull/44282), [#44980](https://github.com/vllm-project/vllm/pull/44980), [#49745](https://github.com/vllm-project/vllm/pull/49745), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#58002](https://github.com/vllm-project/vllm/pull/58002), [#64528](https://github.com/vllm-project/vllm/pull/64528) |
| `vllm/transformers_utils/processors/minicpmv.py` | [#41359](https://github.com/vllm-project/vllm/pull/41359), [#44282](https://github.com/vllm-project/vllm/pull/44282), [#44609](https://github.com/vllm-project/vllm/pull/44609), [#44980](https://github.com/vllm-project/vllm/pull/44980), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#65158](https://github.com/vllm-project/vllm/pull/65158) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 266
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 267
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2024-04-08 | [#3893](https://github.com/vllm-project/vllm/pull/3893) | merged | [Model] add minicpm | `vllm/model_executor/models/minicpm.py` |
| 2024-04-10 | [#3950](https://github.com/vllm-project/vllm/pull/3950) | merged | [WIP][Core][Refactor] move vllm/model_executor/parallel_utils into vllm/distributed and vllm/device_communicators | `vllm/model_executor/models/minicpm.py` |
| 2024-04-16 | [#4097](https://github.com/vllm-project/vllm/pull/4097) | merged | [Core] Refactor model loading code | `vllm/model_executor/models/minicpm.py` |
| 2024-04-26 | [#4373](https://github.com/vllm-project/vllm/pull/4373) | merged | [Misc][Refactor] Generalize linear_method to be quant_method | `vllm/model_executor/models/minicpm.py` |
| 2024-05-13 | [#4751](https://github.com/vllm-project/vllm/pull/4751) | merged | [Misc] Enhance attention selector | `vllm/model_executor/models/minicpm.py` |
| 2024-05-22 | [#4893](https://github.com/vllm-project/vllm/pull/4893) | merged | [Misc] Load FP8 kv-cache scaling factors from checkpoints | `vllm/model_executor/models/minicpm.py` |
| 2024-06-27 | [#5018](https://github.com/vllm-project/vllm/pull/5018) | merged | [Model] Add base class for LoRA-supported models | `vllm/model_executor/models/minicpm.py` |
| 2024-06-27 | [#5896](https://github.com/vllm-project/vllm/pull/5896) | merged | [Model][Bugfix] Implicit model flags and reenable Phi-3-Vision | `vllm/model_executor/models/minicpm.py` |
| 2024-07-02 | [#4412](https://github.com/vllm-project/vllm/pull/4412) | merged | [Core] Pipeline Parallel Support | `vllm/model_executor/models/minicpm.py` |
| 2024-07-02 | [#4442](https://github.com/vllm-project/vllm/pull/4442) | merged | [CORE] Quantized lm-head Framework | `vllm/model_executor/models/minicpm.py` |
| 2024-07-25 | [#4087](https://github.com/vllm-project/vllm/pull/4087) | merged | [Model] Adding support for MiniCPM-V | `vllm/model_executor/models/minicpmv.py`, `tests/models/test_minicpmv.py`, `vllm/model_executor/models/minicpm.py` |
| 2024-07-31 | [#6939](https://github.com/vllm-project/vllm/pull/6939) | merged | [Bugfix] Clean up MiniCPM-V | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py` |
| 2024-08-01 | [#6758](https://github.com/vllm-project/vllm/pull/6758) | merged | [Bugfix][Model] Skip loading lm_head weights if using tie_word_embeddings | `vllm/model_executor/models/minicpm.py` |
| 2024-08-04 | [#7020](https://github.com/vllm-project/vllm/pull/7020) | merged | [Model]Refactor MiniCPMV | `vllm/model_executor/models/minicpmv.py` |
| 2024-08-05 | [#7122](https://github.com/vllm-project/vllm/pull/7122) | merged | [Model] Add multi-image support for minicpmv offline inference | `tests/models/test_minicpmv.py`, `vllm/model_executor/models/minicpmv.py` |
| 2024-08-08 | [#7273](https://github.com/vllm-project/vllm/pull/7273) | merged | [Model] Rename MiniCPMVQwen2 to MiniCPMV2.6 | `vllm/model_executor/models/minicpmv.py` |
| 2024-08-13 | [#7417](https://github.com/vllm-project/vllm/pull/7417) | merged | [mypy] Misc. typing improvements | `vllm/model_executor/models/minicpmv.py` |
| 2024-08-13 | [#7410](https://github.com/vllm-project/vllm/pull/7410) | merged | [Bugfix] Fix weight loading for Chameleon when TP>1 | `tests/models/test_minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py` |
| 2024-08-13 | [#7446](https://github.com/vllm-project/vllm/pull/7446) | merged | [Frontend][Core] Add plumbing to support audio language models | `vllm/model_executor/models/minicpmv.py` |
| 2024-08-14 | [#7126](https://github.com/vllm-project/vllm/pull/7126) | merged | [VLM][Core] Support profiling with multiple multi-modal inputs per prompt | `vllm/model_executor/models/minicpmv.py`, `tests/models/test_minicpmv.py` |
| 2024-08-19 | [#7109](https://github.com/vllm-project/vllm/pull/7109) | merged | [Core] Optimize SPMD architecture with delta + serialization optimization | `vllm/model_executor/models/minicpmv.py` |
| 2024-08-20 | [#5724](https://github.com/vllm-project/vllm/pull/5724) | merged | [Bugfix] support `tie_word_embeddings` for all models | `vllm/model_executor/models/minicpmv.py` |
| 2024-08-21 | [#7615](https://github.com/vllm-project/vllm/pull/7615) | merged | [Model] Add UltravoxModel and UltravoxConfig | `vllm/model_executor/models/minicpmv.py` |
| 2024-08-28 | [#7902](https://github.com/vllm-project/vllm/pull/7902) | merged | [Core][VLM] Stack multimodal tensors to represent multiple images within each prompt | `vllm/model_executor/models/minicpmv.py` |
| 2024-08-30 | [#7652](https://github.com/vllm-project/vllm/pull/7652) | merged | [Core] Logprobs support in Multi-step | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py` |
| 2024-09-05 | [#8029](https://github.com/vllm-project/vllm/pull/8029) | merged | [MODEL] Qwen Multimodal Support (Qwen-VL / Qwen-VL-Chat) | `vllm/model_executor/models/minicpmv.py` |
| 2024-09-14 | [#8297](https://github.com/vllm-project/vllm/pull/8297) | merged | [Model] support minicpm3 | `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm.py` |
| 2024-09-18 | [#8469](https://github.com/vllm-project/vllm/pull/8469) | merged | [CI/Build] Update Ruff version | `vllm/model_executor/models/minicpmv.py` |
| 2024-09-21 | [#8687](https://github.com/vllm-project/vllm/pull/8687) | merged | [VLM] Use `SequenceData.from_token_counts` to create dummy data | `vllm/model_executor/models/minicpmv.py` |
| 2024-09-22 | [#8407](https://github.com/vllm-project/vllm/pull/8407) | merged | [Model] Refactor BLIP/BLIP-2 to support composite model loading | `vllm/model_executor/models/minicpmv.py` |
| 2024-09-25 | [#8250](https://github.com/vllm-project/vllm/pull/8250) | merged | [BugFix] Propagate 'trust_remote_code' setting in internvl and minicpmv | `vllm/model_executor/models/minicpmv.py` |
| 2024-09-29 | [#7199](https://github.com/vllm-project/vllm/pull/7199) | merged | [Model][LoRA]LoRA support added for MiniCPMV2.5 | `vllm/model_executor/models/minicpmv.py`, `tests/lora/test_minicpmv_tp.py`, `tests/lora/test_minicpmv.py` |
| 2024-09-30 | [#8943](https://github.com/vllm-project/vllm/pull/8943) | merged | [Model][LoRA]LoRA support added for MiniCPMV2.6 | `vllm/model_executor/models/minicpmv.py` |
| 2024-10-01 | [#8991](https://github.com/vllm-project/vllm/pull/8991) | merged | [Bugfix] Fix Token IDs Reference for MiniCPM-V When Images are Provided With No Placeholders | `vllm/model_executor/models/minicpmv.py` |
| 2024-10-04 | [#7168](https://github.com/vllm-project/vllm/pull/7168) | merged | [Models] Add remaining model PP support | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py` |
| 2024-10-10 | [#9237](https://github.com/vllm-project/vllm/pull/9237) | merged | [Model] support input image embedding for minicpmv | `vllm/model_executor/models/minicpmv.py` |
| 2024-10-12 | [#9286](https://github.com/vllm-project/vllm/pull/9286) | merged | [Bugfix]Fix MiniCPM's LoRA bug | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2024-10-16 | [#8688](https://github.com/vllm-project/vllm/pull/8688) | merged | [Core] Rename input data types | `vllm/model_executor/models/minicpmv.py` |
| 2024-10-16 | [#9396](https://github.com/vllm-project/vllm/pull/9396) | merged | [Model][Bugfix] Add FATReLU activation and support for openbmb/MiniCPM-S-1B-sft | `vllm/model_executor/models/minicpm.py` |
| 2024-10-23 | [#9217](https://github.com/vllm-project/vllm/pull/9217) | merged | [VLM] Post-layernorm override and quant config in vision encoder | `vllm/model_executor/models/minicpmv.py` |
| 2024-10-24 | [#9639](https://github.com/vllm-project/vllm/pull/9639) | merged | [torch.compile] Adding torch compile annotations to some models | `vllm/model_executor/models/minicpm.py` |
| 2024-10-29 | [#9772](https://github.com/vllm-project/vllm/pull/9772) | merged | [Bugfix] Fix prefix strings for quantized VLMs | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-01 | [#9891](https://github.com/vllm-project/vllm/pull/9891) | merged | [Model] Support bitsandbytes for MiniCPMV | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-01 | [#8346](https://github.com/vllm-project/vllm/pull/8346) | merged | [Core][VLM] Add precise multi-modal placeholder tracking | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-02 | [#9946](https://github.com/vllm-project/vllm/pull/9946) | merged | [torch.compile] Adding torch compile annotations to vision-language models | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-04 | [#9917](https://github.com/vllm-project/vllm/pull/9917) | merged | [Bugfix] Fix MiniCPMV and Mllama BNB bug | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-04 | [#9987](https://github.com/vllm-project/vllm/pull/9987) | merged | [Misc]Reduce BNB static variable | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-06 | [#8464](https://github.com/vllm-project/vllm/pull/8464) | merged | [CI/Build] drop support for Python 3.8 EOL | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py` |
| 2024-11-06 | [#9888](https://github.com/vllm-project/vllm/pull/9888) | merged | [V1] Make v1 more testable | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py` |
| 2024-11-09 | [#10040](https://github.com/vllm-project/vllm/pull/10040) | merged | [0/N] Rename `MultiModalInputs` to `MultiModalKwargs` | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-09 | [#9983](https://github.com/vllm-project/vllm/pull/9983) | merged | [5/N] pass the whole config to model | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py` |
| 2024-11-11 | [#10205](https://github.com/vllm-project/vllm/pull/10205) | merged | [6/N] pass whole config to inner model | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2024-11-13 | [#10044](https://github.com/vllm-project/vllm/pull/10044) | merged | [1/N] Initial prototype for multi-modal processor | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-15 | [#10312](https://github.com/vllm-project/vllm/pull/10312) | merged | [Bugfix] Fix unable to load some models | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-17 | [#10374](https://github.com/vllm-project/vllm/pull/10374) | merged | [V1] Refactor model executable interface for all text-only language models | `vllm/model_executor/models/minicpm.py` |
| 2024-11-18 | [#10327](https://github.com/vllm-project/vllm/pull/10327) | merged | [Misc] Add uninitialized params tracking for `AutoWeightsLoader` | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py` |
| 2024-11-22 | [#10558](https://github.com/vllm-project/vllm/pull/10558) | merged | [torch.compile] support all attention backends | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2024-11-27 | [#10597](https://github.com/vllm-project/vllm/pull/10597) | merged | [Misc]Further reduce BNB static variable | `vllm/model_executor/models/minicpmv.py` |
| 2024-11-28 | [#10682](https://github.com/vllm-project/vllm/pull/10682) | merged | [Model] support bitsandbytes quantization with minicpm3 model | `vllm/model_executor/models/minicpm3.py` |
| 2024-11-29 | [#10751](https://github.com/vllm-project/vllm/pull/10751) | merged | [Model] Clean up MiniCPMV | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm3.py` |
| 2024-12-03 | [#10842](https://github.com/vllm-project/vllm/pull/10842) | merged | [Model] support bitsandbytes quantization with minicpm model | `vllm/model_executor/models/minicpm.py` |
| 2024-12-11 | [#9057](https://github.com/vllm-project/vllm/pull/9057) | merged | [Misc] LoRA + Chunked Prefill | `tests/lora/test_minicpmv_tp.py`, `vllm/core/scheduler.py`, `vllm/worker/model_runner.py` |
| 2024-12-30 | [#11631](https://github.com/vllm-project/vllm/pull/11631) | merged | [Bugfix] Validate and concatenate image embeddings in MiniCPMVBaseModel | `vllm/model_executor/models/minicpmv.py` |
| 2025-01-04 | [#11736](https://github.com/vllm-project/vllm/pull/11736) | merged | [Model] Remove unnecessary weight initialization logic | `vllm/model_executor/models/minicpmv.py` |
| 2025-01-07 | [#11234](https://github.com/vllm-project/vllm/pull/11234) | merged | [Kernel][LoRA]Punica prefill kernels fusion | `tests/lora/test_minicpmv_tp.py`, `vllm/lora/ops/sgmv_expand_slice.py`, `vllm/lora/ops/sgmv_expand.py` |
| 2025-01-12 | [#11578](https://github.com/vllm-project/vllm/pull/11578) | merged | [Model] Initialize support for Deepseek-VL2 models | `vllm/model_executor/models/minicpmv.py` |
| 2025-01-14 | [#11924](https://github.com/vllm-project/vllm/pull/11924) | merged | [Misc] Merge bitsandbytes_stacked_params_mapping and packed_modules_mapping | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2025-01-29 | [#12069](https://github.com/vllm-project/vllm/pull/12069) | merged | [Model] Refactoring of MiniCPM-V and add MiniCPM-o-2.6 support for vLLM | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-02-02 | [#12628](https://github.com/vllm-project/vllm/pull/12628) | merged | [Misc] Add SPDX-License-Identifier headers to python source files | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-02-04 | [#12553](https://github.com/vllm-project/vllm/pull/12553) | merged | [VLM] Merged multi-modal processor for InternVL-based models | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-02-05 | [#12634](https://github.com/vllm-project/vllm/pull/12634) | merged | [Model][Quant] Fix GLM, Fix fused module mappings for quantization | `vllm/model_executor/models/minicpmv.py` |
| 2025-02-14 | [#13215](https://github.com/vllm-project/vllm/pull/13215) | merged | [VLM] Keep track of whether prompt replacements have been applied | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-02-17 | [#13380](https://github.com/vllm-project/vllm/pull/13380) | merged | [VLM] Check required fields before initializing field config in `DictEmbeddingItems` | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-02-19 | [#13516](https://github.com/vllm-project/vllm/pull/13516) | merged | [VLM][Bugfix] Pass processor kwargs properly on init | `vllm/model_executor/models/minicpmv.py` |
| 2025-02-22 | [#13166](https://github.com/vllm-project/vllm/pull/13166) | merged | [Misc] Reduce LoRA-related static variable | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm.py` |
| 2025-02-24 | [#13658](https://github.com/vllm-project/vllm/pull/13658) | merged | [model][refactor] remove cuda hard code in models and layers | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py` |
| 2025-02-25 | [#13555](https://github.com/vllm-project/vllm/pull/13555) | merged | Remove unused kwargs from model definitions | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-02-25 | [#13771](https://github.com/vllm-project/vllm/pull/13771) | merged | [Misc] set single whitespace between log sentences | `vllm/model_executor/models/minicpmv.py` |
| 2025-02-27 | [#13968](https://github.com/vllm-project/vllm/pull/13968) | merged | [Bugfix] Fix qwen2.5-vl overflow issue | `vllm/model_executor/models/minicpmo.py` |
| 2025-02-27 | [#13964](https://github.com/vllm-project/vllm/pull/13964) | merged | [VLM] Generalized prompt updates for multi-modal processor | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-02-28 | [#13959](https://github.com/vllm-project/vllm/pull/13959) | merged | [V1]`SupportsV0Only` protocol for model definitions | `vllm/model_executor/models/minicpmv.py` |
| 2025-03-03 | [#13971](https://github.com/vllm-project/vllm/pull/13971) | merged | Update deprecated Python 3.8 typing | `tests/lora/test_minicpmv_tp.py`, `vllm/entrypoints/llm.py`, `vllm/entrypoints/openai/protocol.py` |
| 2025-03-04 | [#13240](https://github.com/vllm-project/vllm/pull/13240) | merged | Clean up unused padding_idx variables across many model definitions | `vllm/model_executor/models/minicpm.py` |
| 2025-03-05 | [#14256](https://github.com/vllm-project/vllm/pull/14256) | merged | [Misc][V1] Avoid using `envs.VLLM_USE_V1` in mm processing | `vllm/model_executor/models/minicpmv.py` |
| 2025-03-07 | [#14417](https://github.com/vllm-project/vllm/pull/14417) | merged | [Bugfix] Clean up multi-modal processors | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2025-03-14 | [#14806](https://github.com/vllm-project/vllm/pull/14806) | merged | [VLM] Various cleanup and fixes | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-03-17 | [#14810](https://github.com/vllm-project/vllm/pull/14810) | merged | [Bugfix][ROCm] running new process using spawn method for rocm in tests. | `tests/lora/test_minicpmv_tp.py` |
| 2025-03-25 | [#15337](https://github.com/vllm-project/vllm/pull/15337) | merged | [Misc] Clean up MiniCPM-V/O code | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-03-27 | [#15487](https://github.com/vllm-project/vllm/pull/15487) | merged | [Model] MiniCPM-V/O supports V1 | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-03-30 | [#15703](https://github.com/vllm-project/vllm/pull/15703) | merged | [V1] Override `mm_counts` for dummy data creation | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-03-31 | [#15816](https://github.com/vllm-project/vllm/pull/15816) | merged | [Bugfix] Check dimensions of multimodal embeddings in V1 | `vllm/model_executor/models/minicpmv.py` |
| 2025-04-01 | [#15867](https://github.com/vllm-project/vllm/pull/15867) | merged | [CI/Build] Clean up LoRA tests | `tests/lora/test_minicpmv_tp.py` |
| 2025-04-02 | [#15920](https://github.com/vllm-project/vllm/pull/15920) | merged | [CI/Build] Further clean up LoRA tests | `tests/lora/test_minicpmv_tp.py` |
| 2025-04-04 | [#15712](https://github.com/vllm-project/vllm/pull/15712) | merged | [V1] Scatter and gather placeholders in the model runner | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-04-04 | [#16075](https://github.com/vllm-project/vllm/pull/16075) | merged | Revert "[V1] Scatter and gather placeholders in the model runner" | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-04-08 | [#16076](https://github.com/vllm-project/vllm/pull/16076) | merged | [V1] Scatter and gather placeholders in the model runner | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-04-09 | [#16007](https://github.com/vllm-project/vllm/pull/16007) | merged | [Model] Add `SupportsMultiModal.get_language_model` interface | `vllm/model_executor/models/minicpmv.py` |
| 2025-04-10 | [#16408](https://github.com/vllm-project/vllm/pull/16408) | merged | [VLM] Remove `BaseProcessingInfo.get_mm_max_tokens_per_item` | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-04-10 | [#16416](https://github.com/vllm-project/vllm/pull/16416) | merged | [VLM] Avoid unnecessary dummy multimodal data during processing | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2025-04-12 | [#15799](https://github.com/vllm-project/vllm/pull/15799) | merged | [V1] Enable multi-input by default | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-04-15 | [#16624](https://github.com/vllm-project/vllm/pull/16624) | merged | [CI/Build] Fix LoRA OOM | `tests/lora/test_minicpmv_tp.py` |
| 2025-04-24 | [#17084](https://github.com/vllm-project/vllm/pull/17084) | merged | [Chore] Remove Sampler from Model Code | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py` |
| 2025-04-29 | [#17397](https://github.com/vllm-project/vllm/pull/17397) | merged | [Bugfix] Fix Minicpm-O-int4 GPTQ model inference | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2025-05-15 | [#18132](https://github.com/vllm-project/vllm/pull/18132) | merged | Update deprecated type hinting in `models` | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-05-27 | [#18739](https://github.com/vllm-project/vllm/pull/18739) | merged | [BUG FIX] minicpm | `vllm/model_executor/models/minicpm.py` |
| 2025-05-30 | [#18943](https://github.com/vllm-project/vllm/pull/18943) | merged | [Feature] minicpm eagle support | `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpm.py` |
| 2025-06-03 | [#19100](https://github.com/vllm-project/vllm/pull/19100) | merged | [Misc] Add SPDX-FileCopyrightText | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm_eagle.py` |
| 2025-06-16 | [#19446](https://github.com/vllm-project/vllm/pull/19446) | merged | [V1] Change return type on get_multimodal_embeddings() | `vllm/model_executor/models/minicpmv.py` |
| 2025-06-18 | [#19715](https://github.com/vllm-project/vllm/pull/19715) | merged | [Core] More fixes to MultiModalEmbeddings type handling | `vllm/model_executor/models/minicpmv.py` |
| 2025-06-30 | [#20058](https://github.com/vllm-project/vllm/pull/20058) | merged | [Core] [Bugfix] [Multimodal] Fix multimodal profiling and generation for SFT/PTQed models | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-07-03 | [#20355](https://github.com/vllm-project/vllm/pull/20355) | merged | [Core] Move multimodal placeholder from chat utils to model definition | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2025-07-12 | [#20541](https://github.com/vllm-project/vllm/pull/20541) | merged | [CI/Build] Ensure compatability with Transformers v4.53 | `vllm/model_executor/models/minicpmo.py` |
| 2025-08-01 | [#22005](https://github.com/vllm-project/vllm/pull/22005) | merged | [Misc] Automatically resolve HF processor init kwargs | `vllm/model_executor/models/minicpmv.py` |
| 2025-08-07 | [#22166](https://github.com/vllm-project/vllm/pull/22166) | merged | [model] Support MiniCPM-V 4.0 | `vllm/model_executor/models/minicpmv.py` |
| 2025-08-08 | [#22464](https://github.com/vllm-project/vllm/pull/22464) | merged | Optimize MiniCPMO mask creation with vectorized implementation | `vllm/model_executor/models/minicpmo.py` |
| 2025-08-08 | [#22487](https://github.com/vllm-project/vllm/pull/22487) | merged | Fix pre-commit | `vllm/model_executor/models/minicpmo.py` |
| 2025-08-10 | [#22528](https://github.com/vllm-project/vllm/pull/22528) | merged | Remove redundant row_indices unsqueeze operation in MiniCPMO | `vllm/model_executor/models/minicpmo.py` |
| 2025-08-12 | [#21939](https://github.com/vllm-project/vllm/pull/21939) | merged | Migrate MiniCPMVImageInputs to TensorSchema | `vllm/model_executor/models/minicpmv.py` |
| 2025-08-13 | [#22813](https://github.com/vllm-project/vllm/pull/22813) | merged | [Bugfix] Fix MiniCPMV Image input inference failed | `vllm/model_executor/models/minicpmv.py` |
| 2025-08-13 | [#22841](https://github.com/vllm-project/vllm/pull/22841) | merged | [CI/Build] Update VLM common tests | `vllm/model_executor/models/minicpmv.py` |
| 2025-08-18 | [#23053](https://github.com/vllm-project/vllm/pull/23053) | merged | [Refactor] Define MultiModalKwargsItems separate from MultiModalKwargs | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2025-08-22 | [#21847](https://github.com/vllm-project/vllm/pull/21847) | merged | Migrate MiniCPMOAudioInputs to TensorSchema | `vllm/model_executor/models/minicpmo.py` |
| 2025-08-23 | [#23327](https://github.com/vllm-project/vllm/pull/23327) | merged | [Model] Support DP for ViT on MiniCPM-V-4 | `vllm/model_executor/models/minicpmv.py` |
| 2025-08-27 | [#23018](https://github.com/vllm-project/vllm/pull/23018) | merged | [Core] Use key-only cache for `BaseMultiModalProcessor` | `vllm/model_executor/models/minicpmv.py` |
| 2025-08-27 | [#23586](https://github.com/vllm-project/vllm/pull/23586) | merged | [model] Support MiniCPM-V 4.5 | `vllm/model_executor/models/minicpmv.py`, `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` |
| 2025-08-27 | [#23733](https://github.com/vllm-project/vllm/pull/23733) | merged | [Model] Interface to enable batch-level DP support | `vllm/model_executor/models/minicpmv.py` |
| 2025-08-29 | [#19497](https://github.com/vllm-project/vllm/pull/19497) | merged | [Models] Improve iteration over layers | `vllm/model_executor/models/minicpm.py` |
| 2025-08-30 | [#23948](https://github.com/vllm-project/vllm/pull/23948) | merged | [Model] Enable encoder DP for MiniCPM-V | `vllm/model_executor/models/minicpmv.py` |
| 2025-09-12 | [#24726](https://github.com/vllm-project/vllm/pull/24726) | merged | [Doc]: fix typos in various files | `vllm/model_executor/models/minicpmv.py` |
| 2025-09-17 | [#24862](https://github.com/vllm-project/vllm/pull/24862) | merged | [Model] Pass param prefix to LLMHead | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py` |
| 2025-09-17 | [#22537](https://github.com/vllm-project/vllm/pull/22537) | merged | [Kernel] Delegate construction of FusedMoEQuantConfig to FusedMoEMethodBase subclasses | `vllm/model_executor/models/minicpm.py` |
| 2025-09-21 | [#25345](https://github.com/vllm-project/vllm/pull/25345) | merged | [V0 Deprecation] Remove V0 sampling metadata | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py` |
| 2025-09-26 | [#25455](https://github.com/vllm-project/vllm/pull/25455) | merged | [Quantization] Add field to skip unquantized modules for GPTQ config | `vllm/model_executor/models/minicpmo.py` |
| 2025-09-26 | [#24243](https://github.com/vllm-project/vllm/pull/24243) | merged | Eagle3 that supports the Minicpm3 model | `vllm/model_executor/models/minicpm.py` |
| 2025-09-27 | [#16229](https://github.com/vllm-project/vllm/pull/16229) | merged | [Bugfix] Merge MM embeddings by index instead of token IDs | `vllm/model_executor/models/minicpmv.py` |
| 2025-09-29 | [#25331](https://github.com/vllm-project/vllm/pull/25331) | merged | [V0 Deprecation][Models] Remove all V0 condition for mm embeddings merge | `vllm/model_executor/models/minicpmv.py` |
| 2025-10-03 | [#25631](https://github.com/vllm-project/vllm/pull/25631) | merged | [Multi Modal] Configurable MM Profiling | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-10-05 | [#26247](https://github.com/vllm-project/vllm/pull/26247) | merged | Convert formatting to use `ruff` instead of `yapf` + `isort` | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpm.py` |
| 2025-10-12 | [#26633](https://github.com/vllm-project/vllm/pull/26633) | merged | Update `Optional[x]` -> `x \| None` and `Union[x, y]` to `x \| y` | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-10-13 | [#26710](https://github.com/vllm-project/vllm/pull/26710) | merged | [Model] Use merge_by_field_config for MM models (M-N) | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-10-14 | [#26771](https://github.com/vllm-project/vllm/pull/26771) | merged | [Bugfix] Standardize merging multimodal embeddings | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2025-10-14 | [#26752](https://github.com/vllm-project/vllm/pull/26752) | merged | [CI/Build] Cleanup LoRA test | `tests/lora/test_minicpmv_tp.py` |
| 2025-10-16 | [#26990](https://github.com/vllm-project/vllm/pull/26990) | merged | [Chore] Separate out `vllm.utils.collections` | `vllm/model_executor/models/minicpmv.py` |
| 2025-10-18 | [#26908](https://github.com/vllm-project/vllm/pull/26908) | merged | [Chore] Clean up pytorch helper functions in `vllm.utils` | `vllm/model_executor/models/minicpmv.py` |
| 2025-10-19 | [#27169](https://github.com/vllm-project/vllm/pull/27169) | merged | [Misc] Move utils to avoid conflicts with stdlib, and move tests | `vllm/model_executor/models/minicpmv.py` |
| 2025-10-21 | [#26909](https://github.com/vllm-project/vllm/pull/26909) | merged | [Quantization] Automatically infer AWQ `modules_to_not_convert` field | `vllm/model_executor/models/minicpmv.py` |
| 2025-11-05 | [#25311](https://github.com/vllm-project/vllm/pull/25311) | merged | [BugFix] Support EP/DP + EPLB with MTP | `vllm/model_executor/models/minicpm.py` |
| 2025-11-07 | [#28259](https://github.com/vllm-project/vllm/pull/28259) | merged | [Misc][Model][Refactor] Pass the prefix into Linear layers | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2025-11-08 | [#27752](https://github.com/vllm-project/vllm/pull/27752) | merged | `reasoning_content` -> `reasoning` | `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` |
| 2025-11-11 | [#28382](https://github.com/vllm-project/vllm/pull/28382) | merged | [LoRA][1/N]Remove LoRA extra vocab | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py` |
| 2025-11-13 | [#27583](https://github.com/vllm-project/vllm/pull/27583) | merged | Rename clashing method names for vLLM model protocol | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py` |
| 2025-11-15 | [#28549](https://github.com/vllm-project/vllm/pull/28549) | merged | Add support for Eagle with separate lm-head and embed_tokens layers | `vllm/model_executor/models/minicpm_eagle.py` |
| 2025-11-19 | [#28542](https://github.com/vllm-project/vllm/pull/28542) | merged | Update `rope_scaling` to `rope_parameters` in preparation for Transformers v5 | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm_eagle.py` |
| 2025-11-24 | [#29262](https://github.com/vllm-project/vllm/pull/29262) | merged | [Core] Deprecate `xformers` | `tests/lora/test_minicpmv_tp.py`, `vllm/model_executor/models/ernie45_vl.py`, `vllm/model_executor/models/glm4_1v.py` |
| 2025-11-26 | [#29342](https://github.com/vllm-project/vllm/pull/29342) | merged | [Attention] Remove imports from `vllm/attention/__init__.py` | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2025-11-29 | [#29611](https://github.com/vllm-project/vllm/pull/29611) | merged | [LoRA] Cleanup LoRA unused code | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py` |
| 2025-12-06 | [#30170](https://github.com/vllm-project/vllm/pull/30170) | merged | [Chore] Deprecate `SupportsMultiModal.merge_by_field_config` | `vllm/model_executor/models/minicpmv.py` |
| 2025-12-11 | [#30389](https://github.com/vllm-project/vllm/pull/30389) | merged | Standardise `get_rope` to use `rope_parameters["partial_rotary_factor"]`, not `rotary_dim` | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2025-12-24 | [#31223](https://github.com/vllm-project/vllm/pull/31223) | merged | [Bugfix] Enable `dynamic_dims` for different embeds shape | `vllm/model_executor/models/minicpmv.py` |
| 2026-01-05 | [#31669](https://github.com/vllm-project/vllm/pull/31669) | merged | [Misc][Model][Refactor] Pass the prefix into Linear layers | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py` |
| 2026-01-14 | [#32327](https://github.com/vllm-project/vllm/pull/32327) | merged | [1/N] Reorganize multimodal processing code | `vllm/model_executor/models/minicpmv.py` |
| 2026-01-18 | [#32523](https://github.com/vllm-project/vllm/pull/32523) | merged | [Model] Remove the unnecessary dtype conversion in MiniCPM | `vllm/model_executor/models/minicpm.py` |
| 2026-01-20 | [#32663](https://github.com/vllm-project/vllm/pull/32663) | merged | [4/N] Initialize MM components in context managers (M-P) | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-01-22 | [#32757](https://github.com/vllm-project/vllm/pull/32757) | merged | [Model] Extend `collect_children` and `no_init_weights` contexts | `vllm/model_executor/models/minicpmv.py` |
| 2026-01-26 | [#33063](https://github.com/vllm-project/vllm/pull/33063) | merged | [Chore] Update type annotation of `input_ids` in model forward | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-01-27 | [#32064](https://github.com/vllm-project/vllm/pull/32064) | merged | [5/N][Attention] Finish eliminating `vllm/attention` folder | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2026-01-29 | [#33260](https://github.com/vllm-project/vllm/pull/33260) | merged | [Refactor] Define MM data parser in processing info instead of processor itself | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-01-29 | [#33310](https://github.com/vllm-project/vllm/pull/33310) | merged | [Chore] Remove `use_data_parallel` kwargs from ViT implementation | `vllm/model_executor/models/minicpmv.py` |
| 2026-01-31 | [#33408](https://github.com/vllm-project/vllm/pull/33408) | merged | [Refactor] Move MM data parsing outside processor | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-02-06 | [#33431](https://github.com/vllm-project/vllm/pull/33431) | merged | [Model] Support MiniCPM-o 4.5 | `vllm/model_executor/models/minicpmo.py` |
| 2026-02-10 | [#34126](https://github.com/vllm-project/vllm/pull/34126) | merged | Add flagos in MiniCPM-o | `vllm/model_executor/models/minicpmo.py` |
| 2026-02-11 | [#34330](https://github.com/vllm-project/vllm/pull/34330) | merged | [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder` | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-02-19 | [#34344](https://github.com/vllm-project/vllm/pull/34344) | merged | [Model Bash][DeepSeekR1] Remove Shared Expert Clone | `vllm/model_executor/models/minicpm.py` |
| 2026-02-23 | [#35025](https://github.com/vllm-project/vllm/pull/35025) | merged | [Refactor] Simplify dummy data generation | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-03-04 | [#34127](https://github.com/vllm-project/vllm/pull/34127) | merged | fix minicpmo4.5: fix attn_mask in vit attn && fix resampler pos_emb i… | `vllm/model_executor/models/minicpmv.py` |
| 2026-03-06 | [#36206](https://github.com/vllm-project/vllm/pull/36206) | merged | [CI][MM] Gate vision encoder attention mask to MiniCPM only, fixing Aria regression | `vllm/model_executor/models/minicpmv.py` |
| 2026-03-11 | [#36751](https://github.com/vllm-project/vllm/pull/36751) | merged | fix(minicpmv): fix audio inference by handling meta device in init_re… | `vllm/model_executor/models/minicpmv.py` |
| 2026-03-13 | [#36063](https://github.com/vllm-project/vllm/pull/36063) | merged | [Refactor] Consolidate SupportsEagle | `vllm/model_executor/models/minicpm.py` |
| 2026-03-25 | [#35182](https://github.com/vllm-project/vllm/pull/35182) | merged | [Misc] Reorganize inputs | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-04-15 | [#39862](https://github.com/vllm-project/vllm/pull/39862) | merged | fix online fp8 for MiniCPM models | `vllm/model_executor/models/minicpmv.py` |
| 2026-04-15 | [#30566](https://github.com/vllm-project/vllm/pull/30566) | merged | Update to transformers v5 | `tests/lora/test_minicpmv_tp.py`, `vllm/model_executor/models/gemma4_mm.py`, `vllm/tokenizers/registry.py` |
| 2026-05-11 | [#42266](https://github.com/vllm-project/vllm/pull/42266) | merged | [CI/Build] Reduce LoRA model tests. | `tests/lora/test_minicpmv_tp.py` |
| 2026-05-12 | [#41254](https://github.com/vllm-project/vllm/pull/41254) | merged | [Model] Support MiniCPM-V 4.6 | `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-05-22 | [#43213](https://github.com/vllm-project/vllm/pull/43213) | merged | [Model] Fix MiniCPM-V 4.6 vit_merger qkv weight loading | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-05-26 | [#43194](https://github.com/vllm-project/vllm/pull/43194) | merged | [Bugfix] fix device mismatch in MiniCPM-o-4_5 resampler | `vllm/model_executor/models/minicpmv.py` |
| 2026-05-27 | [#43175](https://github.com/vllm-project/vllm/pull/43175) | merged | [Frontend] Add MiniCPM5 XML tool call parser | `vllm/tool_parsers/minicpm5xml_tool_parser.py`, `tests/tool_parsers/test_minicpm5xml_tool_parser.py` |
| 2026-05-28 | [#43727](https://github.com/vllm-project/vllm/pull/43727) | merged | [MoE] Remove inplace fused experts mechanism | `vllm/model_executor/models/minicpm.py` |
| 2026-06-02 | [#38053](https://github.com/vllm-project/vllm/pull/38053) | merged | [BugFix] Fix TypeError in MiniCPM-O audio feature unpadding | `vllm/model_executor/models/minicpmo.py` |
| 2026-06-02 | [#44282](https://github.com/vllm-project/vllm/pull/44282) | merged | [Bugfix] Vendor MiniCPMV/MiniCPMO processors to unblock Transformers v5 | `vllm/transformers_utils/processors/minicpmo.py`, `vllm/transformers_utils/processors/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-06-03 | [#44346](https://github.com/vllm-project/vllm/pull/44346) | merged | [Refactor] Suppress SyntaxWarning from ast.literal_eval in tool parsers | `vllm/tool_parsers/minicpm5xml_tool_parser.py` |
| 2026-06-04 | [#44509](https://github.com/vllm-project/vllm/pull/44509) | merged | [Bugfix] MiniCPM-V-4.6 video inference crash: placeholder count mismatches visual embedding count | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-06-05 | [#44609](https://github.com/vllm-project/vllm/pull/44609) | merged | Support MiniCPMV batched preprocessing | `vllm/transformers_utils/processors/minicpmv.py` |
| 2026-06-09 | [#43844](https://github.com/vllm-project/vllm/pull/43844) | merged | [Bugfix][MiniCPM-o] Fix cuda/cpu device mismatch in Resampler2_5 pos_embed | `vllm/model_executor/models/minicpmv.py` |
| 2026-06-11 | [#44980](https://github.com/vllm-project/vllm/pull/44980) | merged | [Bugfix] minicpmv46 missing version | `vllm/model_executor/models/minicpmv4_6.py`, `vllm/transformers_utils/processors/minicpmo.py`, `vllm/transformers_utils/processors/minicpmv.py` |
| 2026-06-11 | [#45244](https://github.com/vllm-project/vllm/pull/45244) | merged | minicpmv4_6: fix ImageSize (W,H) order for placeholder token calculation | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-06-17 | [#42332](https://github.com/vllm-project/vllm/pull/42332) | merged | [Bugfix] Fixes MiniCPM-O resampler device placement to avoid tensor device mismatch | `vllm/model_executor/models/minicpmo.py` |
| 2026-06-30 | [#46740](https://github.com/vllm-project/vllm/pull/46740) | merged | [LoRA] Add language-backbone LoRA support for MiniCPM-V 4.6 | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-06-30 | [#47058](https://github.com/vllm-project/vllm/pull/47058) | merged | Remove more unnecessary `load_weights` methods | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-06-30 | [#45918](https://github.com/vllm-project/vllm/pull/45918) | merged | [Bugfix] MiniCPM-V 4.6: fix grid rows/cols swap in placeholder generation | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-07-07 | [#41359](https://github.com/vllm-project/vllm/pull/41359) | merged | Bump Transformers version to 5.10.4 | `vllm/model_executor/models/minicpmv4_6.py`, `vllm/transformers_utils/processors/minicpmv.py`, `vllm/transformers_utils/processors/minicpmo.py` |
| 2026-07-13 | [#48452](https://github.com/vllm-project/vllm/pull/48452) | merged | [Bugfix][UT]Fix EagleMiniCPMForCausalLM meet TypeError | `vllm/model_executor/models/minicpm_eagle.py` |
| 2026-07-17 | [#48846](https://github.com/vllm-project/vllm/pull/48846) | merged | [Bugfix][Tool Parser] Preserve whitespace in parameter values (MiniMax M2, Qwen3, MiniCPM5 XML) | `tests/tool_parsers/test_minicpm5xml_tool_parser.py`, `vllm/tool_parsers/minicpm5xml_tool_parser.py` |
| 2026-07-20 | [#49193](https://github.com/vllm-project/vllm/pull/49193) | merged | [Bugfix] Restore MiniCPM-V 4.6 ViT QKV weight loader | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-07-27 | [#49745](https://github.com/vllm-project/vllm/pull/49745) | merged | [Refactor] Remove dead code in multiple files | `vllm/transformers_utils/processors/minicpmo.py` |
| 2026-07-29 | [#49750](https://github.com/vllm-project/vllm/pull/49750) | merged | [Perf] RMSNorm uncontiguous support, 1.2~3.1x kernel performance improvement | `vllm/model_executor/models/minicpm3.py` |
| 2026-08-05 | [#50390](https://github.com/vllm-project/vllm/pull/50390) | merged | [EPD] Remove duplicate image preprocessing in EPD and enable preprocess on GPU | `vllm/model_executor/models/minicpmv.py` |
| 2026-08-06 | [#48413](https://github.com/vllm-project/vllm/pull/48413) | merged | [Bugfix][MM] Fix MiniCPM-V placeholder replacement and image processor loading on Transformers v5 | `vllm/model_executor/models/minicpmv.py`, `tests/models/multimodal/processing/test_minicpmv.py` |
| 2026-08-13 | [#52122](https://github.com/vllm-project/vllm/pull/52122) | merged | [Bugfix][MiniCPM-V] Fix AssertionError in get_dummy_mm_data when passing VideoDummyOptions to _get_dummy_images | `vllm/model_executor/models/minicpmv.py` |
| 2026-08-15 | [#43107](https://github.com/vllm-project/vllm/pull/43107) | merged | [Core] Check for GPU CPU syncs during CI | `vllm/model_executor/models/minicpmv.py` |
| 2026-08-19 | [#52697](https://github.com/vllm-project/vllm/pull/52697) | merged | [EPD] Allow KV consumers to omit MM embeddings | `vllm/model_executor/models/minicpmv.py` |
| 2026-08-19 | [#52827](https://github.com/vllm-project/vllm/pull/52827) | merged | [MM] Keep more metadata tensors on CPU | `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-08-19 | [#52881](https://github.com/vllm-project/vllm/pull/52881) | merged | [BugFix] Revert incorrect MM keep_on_cpu=True changes | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-08-20 | [#51665](https://github.com/vllm-project/vllm/pull/51665) | merged | Fix weight tying | `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py` |
| 2026-08-20 | [#53106](https://github.com/vllm-project/vllm/pull/53106) | merged | Reduce `AutoWeightsLoader` kwargs | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-08-21 | [#53093](https://github.com/vllm-project/vllm/pull/53093) | merged | [MM] Remove text components from ProcessorInputs | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-08-22 | [#53275](https://github.com/vllm-project/vllm/pull/53275) | merged | [MM] Simplify _apply_hf_processor_main | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-08-23 | [#53372](https://github.com/vllm-project/vllm/pull/53372) | merged | [MM] Simplify prompt updates: replace `PromptSeq` with `list[int]` | `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-08-24 | [#53560](https://github.com/vllm-project/vllm/pull/53560) | merged | [MM] Cache common token sequences | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-08-31 | [#54501](https://github.com/vllm-project/vllm/pull/54501) | merged | [Bugfix][MM] Fix MiniCPM-o image processor reuse on Transformers v5 | `tests/models/multimodal/processing/test_minicpmv.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-08-31 | [#54492](https://github.com/vllm-project/vllm/pull/54492) | merged | [Frontend] Move engine/protocol.py out openai folder | `vllm/tool_parsers/minicpm5xml_tool_parser.py`, `tests/tool_parsers/test_minicpm5xml_tool_parser.py` |
| 2026-09-01 | [#54633](https://github.com/vllm-project/vllm/pull/54633) | merged | [Bugfix][MiniCPM-V] Route video_embeds to the shared vision parser | `tests/model_executor/test_minicpmv.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-09-01 | [#54262](https://github.com/vllm-project/vllm/pull/54262) | merged | [Mypy] Fix typing for M models | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm_eagle.py` |
| 2026-09-10 | [#42785](https://github.com/vllm-project/vllm/pull/42785) | merged | [MM][CG] Enable encoder CUDA Graph for MiniCPM-V | `vllm/model_executor/models/minicpmv.py` |
| 2026-09-14 | [#49417](https://github.com/vllm-project/vllm/pull/49417) | merged | [Bugfix] MiniCPM-V 4.6: fix ViT self-attn qkv weight loading | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `vllm/model_executor/models/minicpmv.py`, `vllm/transformers_utils/processors/minicpmo.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-09-16 | [#53610](https://github.com/vllm-project/vllm/pull/53610) | merged | [MM] Further cleanup _apply_hf_processor_main | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-09-16 | [#57212](https://github.com/vllm-project/vllm/pull/57212) | merged | [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-09-18 | [#57576](https://github.com/vllm-project/vllm/pull/57576) | merged | [Multimodal] Type dummy options per modality | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-09-22 | [#58002](https://github.com/vllm-project/vllm/pull/58002) | merged | [Refactor] Remove dead code multiple places | `vllm/transformers_utils/processors/minicpmo.py` |
| 2026-09-23 | [#58234](https://github.com/vllm-project/vllm/pull/58234) | merged | [MoE] Use GateLinear for all MoE models | `vllm/model_executor/models/minicpm.py` |
| 2026-09-24 | [#58550](https://github.com/vllm-project/vllm/pull/58550) | merged | [Chore] Use Transformers v5 names and drop redundant processor `use_fast` | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py` |
| 2026-10-10 | [#60522](https://github.com/vllm-project/vllm/pull/60522) | merged | [Misc] mv chat_utils.py to renderers. | `vllm/tool_parsers/minicpm5xml_tool_parser.py` |
| 2026-10-11 | [#58674](https://github.com/vllm-project/vllm/pull/58674) | merged | [Model] Support MiniCPM-V 4.7 | `vllm/model_executor/models/minicpmv4_7.py`, `tests/parser/engine/test_minicpmv_reasoning.py`, `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/openbmb/MiniCPM5-1B.yaml`, `recipes/models/openbmb/MiniCPM5-2B.yaml`, `recipes/models/openbmb/MiniCPM-V-4.6.yaml` |
| 2026-10-20 | [#55485](https://github.com/vllm-project/vllm/pull/55485) | merged | [MyPy][4/N] Fix mypy errors in medium-hard tests/ dirs | `tests/model_executor/test_minicpmv.py`, `vllm/model_executor/warmup/jit_warmup_triton_helper.py`, `vllm/renderers/params.py` |
| 2026-10-20 | [#62142](https://github.com/vllm-project/vllm/pull/62142) | merged | [MyPy][5/N] Fix mypy errors in hard tests/ dirs and enforce follow-imports=silent | `tests/tool_parsers/test_minicpm5xml_tool_parser.py` |
| 2026-10-22 | [#62622](https://github.com/vllm-project/vllm/pull/62622) | merged | [Model][ROCm] Add Muse Spark Open support on ROCm | `tests/tool_parsers/test_minicpm5xml_tool_parser.py`, `vllm/models/muse_spark/amd/model.py`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` |
| 2026-10-23 | [#63095](https://github.com/vllm-project/vllm/pull/63095) | merged | [model] Support MiniCPM-OCR 1.0 | `tests/models/multimodal/processing/test_minicpm_ocr.py`, `vllm/model_executor/models/minicpm_ocr.py` |
| 2026-10-29 | [#64105](https://github.com/vllm-project/vllm/pull/64105) | merged | [BugFix]/minicpm ocr downsample mode | `tests/models/multimodal/processing/test_minicpm_ocr.py`, `vllm/model_executor/models/minicpm_ocr.py` |
| 2026-10-29 | [#64049](https://github.com/vllm-project/vllm/pull/64049) | merged | [CI] Bump Transformers version to 5.21.1 | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-10-30 | [#64342](https://github.com/vllm-project/vllm/pull/64342) | merged | [CI] Fix mypy multimodels tests folder | `tests/models/multimodal/processing/test_minicpmv.py`, `vllm/config/multimodal.py`, `vllm/model_executor/models/ming_v3_asr.py` |
| 2026-11-03 | [#64518](https://github.com/vllm-project/vllm/pull/64518) | merged | [Bugfix][Tool Parser] Keep raw text for string parameters with union/enum/$ref schemas (Muse, MiniCPM5, Poolside) | `vllm/tool_parsers/minicpm5xml_tool_parser.py`, `tests/tool_parsers/test_minicpm5xml_tool_parser.py` |
| 2026-11-05 | [#62702](https://github.com/vllm-project/vllm/pull/62702) | merged | [Perf][Core] Keep prompt token ids as int32 buffers | `vllm/model_executor/models/minicpmv4_7.py` |
| 2026-11-07 | [#64528](https://github.com/vllm-project/vllm/pull/64528) | merged | [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405 | `vllm/model_executor/models/minicpmo.py`, `vllm/transformers_utils/processors/minicpmo.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/model_executor/models/minicpm_ocr.py`, `tests/parser/engine/test_minicpmv_reasoning.py`, `vllm/model_executor/models/minicpmv4_7.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-12 | [#66608](https://github.com/vllm-project/vllm/pull/66608) | merged | [Bugfix][Multimodal] Pass only the video count to get_num_frames_with_most_features | `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py` |
| 2026-11-12 | [#66063](https://github.com/vllm-project/vllm/pull/66063) | merged | [Spec Decode][PP] Run draft models as a single pipeline stage | `vllm/model_executor/models/minicpm_eagle.py` |
| 2026-11-14 | [#66821](https://github.com/vllm-project/vllm/pull/66821) | merged | [Transformers backend] Serve Qwen2 with the Transformers modeling backend | `vllm/model_executor/models/minicpmv.py` |
| 2026-11-17 | [#68078](https://github.com/vllm-project/vllm/pull/68078) | merged | [Recipe] Add MiniCPM-OCR 1.0 | `recipes/models/openbmb/MiniCPM-OCR-1.0.yaml` |
| 2026-11-17 | [#68096](https://github.com/vllm-project/vllm/pull/68096) | merged | [Bugfix][Multimodal] Use the request's max_slice_nums for MiniCPM-V/O image placeholders | `tests/models/multimodal/processing/test_minicpmv.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-11-17 | [#68010](https://github.com/vllm-project/vllm/pull/68010) | merged | [Refactor] Remove multiple dead code in models | `vllm/model_executor/models/minicpmo.py` |
| 2026-11-18 | [#67673](https://github.com/vllm-project/vllm/pull/67673) | merged | [CI] Upgrade to pytest 9.2 and fix the tests that break on it | `tests/model_executor/test_minicpmv.py` |
| 2026-11-20 | [#68793](https://github.com/vllm-project/vllm/pull/68793) | merged | [Model] Use upstream Falcon and RADIO configs at the Transformers 5.16 floor | `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-11-23 | [#68884](https://github.com/vllm-project/vllm/pull/68884) | merged | [CI] Use test runner for sampling and LoRA tests | `tests/lora/test_minicpmv_tp.py` |
| 2026-11-24 | [#69098](https://github.com/vllm-project/vllm/pull/69098) | merged | [Security] Bound media preprocessing per prompt | `vllm/model_executor/models/minicpmv.py` |
| 2026-11-24 | [#69136](https://github.com/vllm-project/vllm/pull/69136) | merged | [Perf][MM] Use varlen attention in MiniCPM-V vision encoder | `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-11-27 | [#68623](https://github.com/vllm-project/vllm/pull/68623) | merged | [Bugfix][Multimodal] Match multimodal token counts to the processor for Unlimited-OCR, DeepSeek-OCR, MiniCPM-V 4.6 and MiniCPM-OCR | `tests/models/multimodal/processing/test_minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`, `tests/models/multimodal/processing/test_minicpm_ocr.py` |
| 2026-11-29 | [#69127](https://github.com/vllm-project/vllm/pull/69127) | merged | [Model] Add MiniCPM5-15B-A2.5B support | `vllm/models/minicpm5_moe/nvidia/model.py`, `vllm/transformers_utils/configs/minicpm5_moe.py`, `vllm/models/minicpm5_moe/nvidia/attention.py` |
| 2026-11-30 | [#69128](https://github.com/vllm-project/vllm/pull/69128) | merged | [Tool Parser] Fix MiniCPM5 XML tool calls | `vllm/tool_parsers/minicpm5xml_tool_parser.py`, `tests/tool_parsers/test_minicpm5xml_tool_parser.py` |
| 2026-12-01 | [#70990](https://github.com/vllm-project/vllm/pull/70990) | merged | [Recipe] Add MiniCPM5-15B-A2.5B deployment recipe | `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` |
| 2026-12-02 | [#71257](https://github.com/vllm-project/vllm/pull/71257) | merged | [Bugfix][Multimodal] Fix MiniCPM-V 4.7 startup crash (cuda/cpu mismatch) in varlen vit_merger | `tests/model_executor/test_minicpmv4_7.py`, `vllm/model_executor/models/minicpmv4_6.py` |
| 2026-12-06 | [#72092](https://github.com/vllm-project/vllm/pull/72092) | merged | [Refactor][Models] Remove dead code from modeling files | `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py` |
| 2026-12-08 | [#72706](https://github.com/vllm-project/vllm/pull/72706) | merged | [MISC] Enable nightly Docker and registry tests for MiniCPM5-15B-A2.5B | `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` |
| 2026-12-12 | [#71719](https://github.com/vllm-project/vllm/pull/71719) | merged | [Bugfix][Spec Decode][PP] Keep the target input embedding on the last PP stage for drafters | `vllm/models/minicpm5_moe/nvidia/model.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py` |
| 2026-12-17 | [#70270](https://github.com/vllm-project/vllm/pull/70270) | merged | [Bugfix][Multimodal] Reject text fallback matches that change special tokens | `vllm/model_executor/models/minicpmv.py` |
| 2026-12-20 | [#75585](https://github.com/vllm-project/vllm/pull/75585) | merged | [MM] Support mm_device_do_normalize for MiniCPM-V 4.6, 4.7 and MiniCPM-OCR | `vllm/model_executor/models/minicpmv4_6.py`, `tests/models/multimodal/generation_ppl_test/test_minicpmv.py`, `tests/model_executor/test_minicpmv4_7.py` |

## Per-PR Diff Audit Cards

### PR #3893 - [Model] add minicpm

- Link: https://github.com/vllm-project/vllm/pull/3893
- Status/date: merged / 2024-04-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `b4543c8f6bf6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +543/-0, 565 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` added +537/-0 (537 lines); hunks: -0,0 +1,537; symbols: MiniCPMMoE, __init__, weight_loader, forward, touching `MiniCPMMoE, __init__, weight_loader`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` added +537/-0 (537 lines); hunks: -0,0 +1,537; symbols: MiniCPMMoE, __init__, weight_loader, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -0,0 +1,537 @@
+# coding=utf-8
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` added +537/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3950 - [WIP][Core][Refactor] move vllm/model_executor/parallel_utils into vllm/distributed and vllm/device_communicators

- Link: https://github.com/vllm-project/vllm/pull/3950
- Status/date: merged / 2024-04-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `63e7176f265b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +111/-141, 857 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +3/-4 (7 lines); hunks: -29,6 +29,9; -42,10 +45,6.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +3/-4 (7 lines); hunks: -29,6 +29,9; -42,10 +45,6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -29,6 +29,9 @@
+from vllm.distributed import (get_tensor_model_parallel_rank,
+                              get_tensor_model_parallel_world_size,
+                              tensor_model_parallel_all_reduce)
@@ -42,10 +45,6 @@
-from vllm.model_executor.parallel_utils.communication_op import (
-    tensor_model_parallel_all_reduce)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +3/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4097 - [Core] Refactor model loading code

- Link: https://github.com/vllm-project/vllm/pull/4097
- Status/date: merged / 2024-04-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `69e1d2fb6922`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 67 files, +1064/-973, 3752 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +4/-10 (14 lines); hunks: -22,7 +22,7; -45,10 +45,9; symbols: sample, load_weights, touching `sample, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +4/-10 (14 lines); hunks: -22,7 +22,7; -45,10 +45,9; symbols: sample, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -22,7 +22,7 @@
-from typing import Any, Dict, List, Optional, Tuple
+from typing import Any, Dict, Iterable, List, Optional, Tuple
@@ -45,10 +45,9 @@
+from vllm.model_executor.model_loader.weight_utils import default_weight_loader
-from vllm.model_executor.weight_utils import (default_weight_loader,
-                                              hf_model_weights_iterator)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +4/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4373 - [Misc][Refactor] Generalize linear_method to be quant_method

- Link: https://github.com/vllm-project/vllm/pull/4373
- Status/date: merged / 2024-04-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `a62aaf1df558`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 45 files, +759/-713, 4743 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +18/-17 (35 lines); hunks: -35,12 +35,13; -84,7 +85,7 @@ def __init__(; symbols: __init__, MiniCPMDecoderLayer, touching `__init__, MiniCPMDecoderLayer`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +18/-17 (35 lines); hunks: -35,12 +35,13; -84,7 +85,7 @@ def __init__(; symbols: __init__, MiniCPMDecoderLayer
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -35,12 +35,13 @@
-from vllm.model_executor.layers.linear import (LinearMethodBase,
-                                               MergedColumnParallelLinear,
+from vllm.model_executor.layers.linear import (MergedColumnParallelLinear,
+from vllm.model_executor.layers.quantization.base_config import (
+    QuantizationConfig)
@@ -84,7 +85,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +18/-17
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4751 - [Misc] Enhance attention selector

- Link: https://github.com/vllm-project/vllm/pull/4751
- Status/date: merged / 2024-05-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `0fca3cdcf265`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 49 files, +573/-220, 3147 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +10/-3 (13 lines); hunks: -28,7 +28,7; -181,6 +181,7 @@ def __init__(; symbols: __init__, forward, MiniCPMDecoderLayer, touching `__init__, forward, MiniCPMDecoderLayer`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +10/-3 (13 lines); hunks: -28,7 +28,7; -181,6 +181,7 @@ def __init__(; symbols: __init__, forward, MiniCPMDecoderLayer
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -28,7 +28,7 @@
-from vllm.config import LoRAConfig
+from vllm.config import CacheConfig, LoRAConfig
@@ -181,6 +181,7 @@ def __init__(
+        cache_config: Optional[CacheConfig] = None,
@@ -234,7 +235,8 @@ def __init__(
-                              num_kv_heads=self.num_kv_heads)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +10/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4893 - [Misc] Load FP8 kv-cache scaling factors from checkpoints

- Link: https://github.com/vllm-project/vllm/pull/4893
- Status/date: merged / 2024-05-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `a3a73ab0696b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 40 files, +284/-158, 869 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +2/-1 (3 lines); hunks: -236,7 +236,8 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +2/-1 (3 lines); hunks: -236,7 +236,8 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -236,7 +236,8 @@ def __init__(
-                              cache_config=cache_config)
+                              cache_config=cache_config,
+                              quant_config=quant_config)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5018 - [Model] Add base class for LoRA-supported models

- Link: https://github.com/vllm-project/vllm/pull/5018
- Status/date: merged / 2024-06-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `96354d6a2967`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +270/-75, 825 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +10/-2 (12 lines); hunks: -26,6 +26,7; -51,6 +52,8; symbols: MiniCPMMoE, forward, MiniCPMForCausalLM, touching `MiniCPMMoE, forward, MiniCPMForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +10/-2 (12 lines); hunks: -26,6 +26,7; -51,6 +52,8; symbols: MiniCPMMoE, forward, MiniCPMForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -26,6 +26,7 @@
+from transformers import PretrainedConfig
@@ -51,6 +52,8 @@
+from .interfaces import SupportsLoRA
@@ -388,7 +391,9 @@ def forward(
-class MiniCPMForCausalLM(nn.Module):
+class MiniCPMForCausalLM(nn.Module, SupportsLoRA):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +10/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5896 - [Model][Bugfix] Implicit model flags and reenable Phi-3-Vision

- Link: https://github.com/vllm-project/vllm/pull/5896
- Status/date: merged / 2024-06-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `98cf2ed67858`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +26/-32, 190 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +0/-2 (2 lines); hunks: -392,8 +392,6 @@ def forward(; symbols: forward, MiniCPMForCausalLM, touching `forward, MiniCPMForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +0/-2 (2 lines); hunks: -392,8 +392,6 @@ def forward(; symbols: forward, MiniCPMForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -392,8 +392,6 @@ def forward(
-    supports_lora = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4412 - [Core] Pipeline Parallel Support

- Link: https://github.com/vllm-project/vllm/pull/4412
- Status/date: merged / 2024-07-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `c5832d2ae943`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 82 files, +1100/-404, 3449 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +2/-1 (3 lines); hunks: -50,7 +50,7; -462,6 +462,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +2/-1 (3 lines); hunks: -50,7 +50,7; -462,6 +462,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -50,7 +50,7 @@
-from vllm.sequence import SamplerOutput
+from vllm.sequence import IntermediateTensors, SamplerOutput
@@ -462,6 +462,7 @@ def forward(
+        intermediate_tensors: Optional[IntermediateTensors] = None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4442 - [CORE] Quantized lm-head Framework

- Link: https://github.com/vllm-project/vllm/pull/4442
- Status/date: merged / 2024-07-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `ee93f4f92acb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 48 files, +268/-121, 1183 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +4/-3 (7 lines); hunks: -449,6 +449,7 @@ def __init__(; -471,10 +472,10 @@ def compute_logits(self, hidden_states: torch.Tensor,; symbols: __init__, compute_logits, touching `__init__, compute_logits`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +4/-3 (7 lines); hunks: -449,6 +449,7 @@ def __init__(; -471,10 +472,10 @@ def compute_logits(self, hidden_states: torch.Tensor,; symbols: __init__, compute_logits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -449,6 +449,7 @@ def __init__(
+                quant_config=quant_config,
@@ -471,10 +472,10 @@ def compute_logits(self, hidden_states: torch.Tensor,
-            lm_head_weight = self.model.embed_tokens.weight
+            lm_head = self.model.embed_tokens
-            lm_head_weight = self.lm_head.weight
-        logits = self.logits_processor(lm_head_weight, hidden_states,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +4/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4087 - [Model] Adding support for MiniCPM-V

- Link: https://github.com/vllm-project/vllm/pull/4087
- Status/date: merged / 2024-07-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `9e169a4c619c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +942/-18, 1098 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` added +682/-0 (682 lines); hunks: -0,0 +1,682; symbols: get_abs_pos, get_2d_sincos_pos_embed, get_2d_sincos_pos_embed_from_grid, get_1d_sincos_pos_embed_from_grid, touching `get_abs_pos, get_2d_sincos_pos_embed, get_2d_sincos_pos_embed_from_grid`; `tests/models/test_minicpmv.py` added +163/-0 (163 lines); hunks: -0,0 +1,163; symbols: trunc_hf_output, run_test, NestedInputs, __init__, touching `trunc_hf_output, run_test, NestedInputs`; `vllm/model_executor/models/minicpm.py` modified +2/-1 (3 lines); hunks: -463,10 +463,11 @@ def forward(; symbols: forward, compute_logits, touching `forward, compute_logits`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` added +682/-0 (682 lines); hunks: -0,0 +1,682; symbols: get_abs_pos, get_2d_sincos_pos_embed, get_2d_sincos_pos_embed_from_grid, get_1d_sincos_pos_embed_from_grid
  - `tests/models/test_minicpmv.py` added +163/-0 (163 lines); hunks: -0,0 +1,163; symbols: trunc_hf_output, run_test, NestedInputs, __init__
  - `vllm/model_executor/models/minicpm.py` modified +2/-1 (3 lines); hunks: -463,10 +463,11 @@ def forward(; symbols: forward, compute_logits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -0,0 +1,682 @@
+# coding=utf-8
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
diff -- tests/models/test_minicpmv.py
@@ -0,0 +1,163 @@
+from collections import UserDict
+from typing import List, Optional, Tuple, Type
+import pytest
+import torch
+import torch.types
+from transformers import BatchFeature
diff -- vllm/model_executor/models/minicpm.py
@@ -463,10 +463,11 @@ def forward(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` added +682/-0; `vllm/model_executor/models/minicpm.py` modified +2/-1
  - tests: `tests/models/test_minicpmv.py` added +163/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #6939 - [Bugfix] Clean up MiniCPM-V

- Link: https://github.com/vllm-project/vllm/pull/6939
- Status/date: merged / 2024-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `2f4e108f75c8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +975/-94, 1392 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +162/-87 (249 lines); hunks: -20,45 +20,47; -75,10 +77,10 @@ def get_abs_pos(abs_pos, tgt_size):; symbols: get_abs_pos, get_2d_sincos_pos_embed, touching `get_abs_pos, get_2d_sincos_pos_embed`; `vllm/model_executor/models/minicpm.py` modified +2/-2 (4 lines); hunks: -370,6 +370,7 @@ def forward(; -463,11 +464,10 @@ def forward(; symbols: forward, compute_logits, touching `forward, compute_logits`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +162/-87 (249 lines); hunks: -20,45 +20,47; -75,10 +77,10 @@ def get_abs_pos(abs_pos, tgt_size):; symbols: get_abs_pos, get_2d_sincos_pos_embed
  - `vllm/model_executor/models/minicpm.py` modified +2/-2 (4 lines); hunks: -370,6 +370,7 @@ def forward(; -463,11 +464,10 @@ def forward(; symbols: forward, compute_logits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -20,45 +20,47 @@
-"""Inference-only MiniCPM-V-2 model compatible with HuggingFace weights."""
+"""Inference-only MiniCPM-V model compatible with HuggingFace weights."""
-from typing import Iterable, List, Optional, Tuple
+from typing import Dict, Iterable, List, Optional, Tuple, Union
+import torch.types
-from transformers.models.idefics2.modeling_idefics2 import (
diff -- vllm/model_executor/models/minicpm.py
@@ -370,6 +370,7 @@ def forward(
+        intermediate_tensors: Optional[IntermediateTensors] = None,
@@ -463,11 +464,10 @@ def forward(
-        input_embeds: Optional[torch.Tensor] = None,
-                                   attn_metadata, input_embeds)
+                                   attn_metadata, intermediate_tensors)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +162/-87; `vllm/model_executor/models/minicpm.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #6758 - [Bugfix][Model] Skip loading lm_head weights if using tie_word_embeddings

- Link: https://github.com/vllm-project/vllm/pull/6758
- Status/date: merged / 2024-08-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `630dd9e0aea1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +22/-1, 51 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +5/-1 (6 lines); hunks: -514,7 +514,11 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +5/-1 (6 lines); hunks: -514,7 +514,11 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -514,7 +514,11 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            # With tie_word_embeddings, we can skip lm_head.weight
+            # The weight might appear unnecessarily in the files if the model is
+            # processed with quantization, LoRA, fine-tuning, etc.
+            if self.config.tie_word_embeddings and "lm_head.weight" in name:
+                continue
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +5/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7020 - [Model]Refactor MiniCPMV

- Link: https://github.com/vllm-project/vllm/pull/7020
- Status/date: merged / 2024-08-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `179a6a36f2a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +937/-386, 1559 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +639/-384 (1023 lines); hunks: -24,7 +24,8; -38,11 +39,14; symbols: MiniCPMVImagePixelInputs, get_abs_pos, get_2d_sincos_pos_embed, touching `MiniCPMVImagePixelInputs, get_abs_pos, get_2d_sincos_pos_embed`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +639/-384 (1023 lines); hunks: -24,7 +24,8; -38,11 +39,14; symbols: MiniCPMVImagePixelInputs, get_abs_pos, get_2d_sincos_pos_embed
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -24,7 +24,8 @@
-from typing import Dict, Iterable, List, Optional, Tuple, Union
+from typing import (Any, Callable, Iterable, List, Optional, Tuple, TypedDict,
+                    Union)
@@ -38,11 +39,14 @@
+from vllm.logger import init_logger
+from vllm.model_executor.layers.linear import ReplicatedLinear
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +639/-384
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7122 - [Model] Add multi-image support for minicpmv offline inference

- Link: https://github.com/vllm-project/vllm/pull/7122
- Status/date: merged / 2024-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `7b86e7c9cd65`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +172/-37, 297 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_minicpmv.py` modified +133/-13 (146 lines); hunks: -14,6 +14,18; -23,7 +35,7; symbols: NestedInputs, __init__, to, run_test, touching `NestedInputs, __init__, to`; `vllm/model_executor/models/minicpmv.py` modified +35/-21 (56 lines); hunks: -392,6 +392,20 @@ def forward(self, x: torch.Tensor,; -421,36 +435,43 @@ def input_processor_for_minicpmv(ctx: InputContext, llm_in...; symbols: forward, get_version_by_config, get_max_minicpmv_image_tokens, input_processor_for_minicpmv, touching `forward, get_version_by_config, get_max_minicpmv_image_tokens`.
- Code diff details:
  - `tests/models/test_minicpmv.py` modified +133/-13 (146 lines); hunks: -14,6 +14,18; -23,7 +35,7; symbols: NestedInputs, __init__, to, run_test
  - `vllm/model_executor/models/minicpmv.py` modified +35/-21 (56 lines); hunks: -392,6 +392,20 @@ def forward(self, x: torch.Tensor,; -421,36 +435,43 @@ def input_processor_for_minicpmv(ctx: InputContext, llm_in...; symbols: forward, get_version_by_config, get_max_minicpmv_image_tokens, input_processor_for_minicpmv
- Key code excerpts:

```diff
diff -- tests/models/test_minicpmv.py
@@ -14,6 +14,18 @@
+class NestedInputs(UserDict):
+    def __init__(self, model_inputs: BatchFeature):
+        super().__init__({"model_inputs": model_inputs})
+        self.model_inputs = model_inputs
+    def to(self, device: torch.types.Device):
+        return NestedInputs(self.model_inputs.to(device))
diff -- vllm/model_executor/models/minicpmv.py
@@ -392,6 +392,20 @@ def forward(self, x: torch.Tensor,
+def get_version_by_config(config: PretrainedConfig) -> Tuple[int, ...]:
+    version_float = getattr(config, "version", None)
+    # The old configs do not include version number
+    # TODO: Remove this after the HF repos are updated
+    if version_float is None:
+        if config.hidden_size == 2304 and config.query_num == 64:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_minicpmv.py` modified +133/-13
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +35/-21
- Risk and verification: The selected diff files include tests in `tests/models/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #7273 - [Model] Rename MiniCPMVQwen2 to MiniCPMV2.6

- Link: https://github.com/vllm-project/vllm/pull/7273
- Status/date: merged / 2024-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `757ac70a64b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +51/-31, 237 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +15/-14 (29 lines); hunks: -216,7 +216,6 @@ def __init__(; -225,7 +224,6 @@ def __init__(; symbols: __init__, is_default_weight_loading, MiniCPMV2, touching `__init__, is_default_weight_loading, MiniCPMV2`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +15/-14 (29 lines); hunks: -216,7 +216,6 @@ def __init__(; -225,7 +224,6 @@ def __init__(; symbols: __init__, is_default_weight_loading, MiniCPMV2
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -216,7 +216,6 @@ def __init__(
@@ -225,7 +224,6 @@ def __init__(
@@ -261,7 +259,6 @@ def __init__(
@@ -717,7 +714,7 @@ def is_default_weight_loading(self, name: str) -> bool:
-class MiniCPMV2(MiniCPMVBaseModel):
+class MiniCPMV2_0(MiniCPMVBaseModel):
@@ -890,10 +887,7 @@ def is_default_weight_loading(self, name: str) -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +15/-14
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7417 - [mypy] Misc. typing improvements

- Link: https://github.com/vllm-project/vllm/pull/7417
- Status/date: merged / 2024-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `9ba85bc15279`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +74/-75, 455 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +3/-3 (6 lines); hunks: -34,7 +34,7; -404,7 +404,7 @@ def get_version_by_config(config: PretrainedConfig) -> Tuple...; symbols: get_version_by_config, get_max_minicpmv_image_tokens, dummy_image_for_minicpmv, dummy_data_for_minicpmv, touching `get_version_by_config, get_max_minicpmv_image_tokens, dummy_image_for_minicpmv`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +3/-3 (6 lines); hunks: -34,7 +34,7; -404,7 +404,7 @@ def get_version_by_config(config: PretrainedConfig) -> Tuple...; symbols: get_version_by_config, get_max_minicpmv_image_tokens, dummy_image_for_minicpmv, dummy_data_for_minicpmv
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -34,7 +34,7 @@
-from transformers.configuration_utils import PretrainedConfig
+from transformers import PretrainedConfig
@@ -404,7 +404,7 @@ def get_version_by_config(config: PretrainedConfig) -> Tuple[int, ...]:
-    hf_config = ctx.get_hf_config(PretrainedConfig)
+    hf_config = ctx.get_hf_config()
@@ -420,7 +420,7 @@ def dummy_image_for_minicpmv(hf_config: PretrainedConfig):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7410 - [Bugfix] Fix weight loading for Chameleon when TP>1

- Link: https://github.com/vllm-project/vllm/pull/7410
- Status/date: merged / 2024-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `7025b11d949b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 59 files, +414/-205, 1306 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_minicpmv.py` modified +9/-24 (33 lines); hunks: -1,10 +1,9; -14,18 +13,6; symbols: NestedInputs, __init__, to, _wrap_inputs, touching `NestedInputs, __init__, to`; `vllm/model_executor/models/minicpm.py` modified +5/-2 (7 lines); hunks: -470,8 +470,11 @@ def forward(; symbols: forward, compute_logits, touching `forward, compute_logits`; `vllm/model_executor/models/minicpmv.py` modified +5/-2 (7 lines); hunks: -630,8 +630,11 @@ def forward(; symbols: forward, compute_logits, touching `forward, compute_logits`.
- Code diff details:
  - `tests/models/test_minicpmv.py` modified +9/-24 (33 lines); hunks: -1,10 +1,9; -14,18 +13,6; symbols: NestedInputs, __init__, to, _wrap_inputs
  - `vllm/model_executor/models/minicpm.py` modified +5/-2 (7 lines); hunks: -470,8 +470,11 @@ def forward(; symbols: forward, compute_logits
  - `vllm/model_executor/models/minicpmv.py` modified +5/-2 (7 lines); hunks: -630,8 +630,11 @@ def forward(; symbols: forward, compute_logits
- Key code excerpts:

```diff
diff -- tests/models/test_minicpmv.py
@@ -1,10 +1,9 @@
-from collections import UserDict
-from transformers import BatchFeature
+from transformers import BatchEncoding
@@ -14,18 +13,6 @@
-class NestedInputs(UserDict):
-    def __init__(self, model_inputs: BatchFeature):
diff -- vllm/model_executor/models/minicpm.py
@@ -470,8 +470,11 @@ def forward(
-    def compute_logits(self, hidden_states: torch.Tensor,
-                       sampling_metadata: SamplingMetadata) -> torch.Tensor:
+    def compute_logits(
+        self,
+        hidden_states: torch.Tensor,
+        sampling_metadata: SamplingMetadata,
diff -- vllm/model_executor/models/minicpmv.py
@@ -630,8 +630,11 @@ def forward(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_minicpmv.py` modified +9/-24
  - runtime: `vllm/model_executor/models/minicpm.py` modified +5/-2; `vllm/model_executor/models/minicpmv.py` modified +5/-2
- Risk and verification: The selected diff files include tests in `tests/models/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #7446 - [Frontend][Core] Add plumbing to support audio language models

- Link: https://github.com/vllm-project/vllm/pull/7446
- Status/date: merged / 2024-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `00c3d68e45ba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +600/-121, 1226 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -48,7 +48,7; -479,7 +479,7 @@ def get_placeholder(image_size: Tuple[int, int], num_image:...; symbols: get_placeholder, MiniCPMVBaseModel, of, touching `get_placeholder, MiniCPMVBaseModel, of`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -48,7 +48,7; -479,7 +479,7 @@ def get_placeholder(image_size: Tuple[int, int], num_image:...; symbols: get_placeholder, MiniCPMVBaseModel, of
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -48,7 +48,7 @@
-from vllm.model_executor.models.interfaces import SupportsVision
+from vllm.model_executor.models.interfaces import SupportsMultiModal
@@ -479,7 +479,7 @@ def get_placeholder(image_size: Tuple[int, int], num_image: int):
-class MiniCPMVBaseModel(nn.Module, SupportsVision):
+class MiniCPMVBaseModel(nn.Module, SupportsMultiModal):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7126 - [VLM][Core] Support profiling with multiple multi-modal inputs per prompt

- Link: https://github.com/vllm-project/vllm/pull/7126
- Status/date: merged / 2024-08-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `3f674a49b503`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +573/-217, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +11/-10 (21 lines); hunks: -24,8 +24,8; -42,8 +42,7; symbols: get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv, touching `get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv`; `tests/models/test_minicpmv.py` modified +3/-2 (5 lines); hunks: -61,7 +61,7 @@ def run_test(; -176,7 +176,7 @@ def run_multi_image_test(; symbols: run_test, run_multi_image_test, touching `run_test, run_multi_image_test`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +11/-10 (21 lines); hunks: -24,8 +24,8; -42,8 +42,7; symbols: get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv
  - `tests/models/test_minicpmv.py` modified +3/-2 (5 lines); hunks: -61,7 +61,7 @@ def run_test(; -176,7 +176,7 @@ def run_multi_image_test(; symbols: run_test, run_multi_image_test
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -24,8 +24,8 @@
-from typing import (Any, Callable, Iterable, List, Optional, Tuple, TypedDict,
-                    Union)
+from typing import (Any, Callable, Iterable, List, Mapping, Optional, Tuple,
+                    TypedDict, Union)
@@ -42,8 +42,7 @@
-from vllm.model_executor.layers.quantization.base_config import (
diff -- tests/models/test_minicpmv.py
@@ -61,7 +61,7 @@ def run_test(
-    and corresponding vision language config as input.
+    and corresponding MultiModalConfig as input.
@@ -176,7 +176,7 @@ def run_multi_image_test(
-    and corresponding vision language config as input.
+    and corresponding MultiModalConfig as input.
@@ -197,6 +197,7 @@ def run_multi_image_test(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +11/-10
  - tests: `tests/models/test_minicpmv.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/models/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #7109 - [Core] Optimize SPMD architecture with delta + serialization optimization

- Link: https://github.com/vllm-project/vllm/pull/7109
- Status/date: merged / 2024-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `ff7ec82c4dd6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +727/-351, 2160 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +4/-2 (6 lines); hunks: -23,6 +23,7; -55,7 +56,8; symbols: get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, touching `get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +4/-2 (6 lines); hunks: -23,6 +23,7; -55,7 +56,8; symbols: get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -23,6 +23,7 @@
+from array import array
@@ -55,7 +56,8 @@
-from vllm.sequence import IntermediateTensors, SamplerOutput, SequenceData
+from vllm.sequence import (VLLM_TOKEN_ID_ARRAY_TYPE, IntermediateTensors,
+                           SamplerOutput, SequenceData)
@@ -408,7 +410,7 @@ def get_max_minicpmv_image_tokens(ctx: InputContext):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5724 - [Bugfix] support `tie_word_embeddings` for all models

- Link: https://github.com/vllm-project/vllm/pull/5724
- Status/date: merged / 2024-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `f4fc7337bfaf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +90/-16, 376 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +4/-0 (4 lines); hunks: -494,6 +494,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +4/-0 (4 lines); hunks: -494,6 +494,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -494,6 +494,10 @@ def __init__(
+        # All MiniCPM-V models disable `tie_word_embeddings` but
+        # `PretrainedConfig.tie_word_embeddings` defaults to True; we cannot
+        # check `tie_word_embeddings` until vLLM integrate MiniCPM-V model
+        # and config class
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7615 - [Model] Add UltravoxModel and UltravoxConfig

- Link: https://github.com/vllm-project/vllm/pull/7615
- Status/date: merged / 2024-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `1ca0d4f86bd6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +1090/-264, 1787 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -54,8 +54,8.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -54,8 +54,8
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -54,8 +54,8 @@
-from vllm.multimodal.image import (cached_get_image_processor,
-                                   cached_get_tokenizer)
+from vllm.multimodal.image import cached_get_image_processor
+from vllm.multimodal.utils import cached_get_tokenizer
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7902 - [Core][VLM] Stack multimodal tensors to represent multiple images within each prompt

- Link: https://github.com/vllm-project/vllm/pull/7902
- Status/date: merged / 2024-08-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `fab5f53e2dbf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +214/-60, 481 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +8/-3 (11 lines); hunks: -594,9 +594,14 @@ def _parse_and_validate_inputs(; symbols: _parse_and_validate_inputs, touching `_parse_and_validate_inputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +8/-3 (11 lines); hunks: -594,9 +594,14 @@ def _parse_and_validate_inputs(; symbols: _parse_and_validate_inputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -594,9 +594,14 @@ def _parse_and_validate_inputs(
-        for b in range(len(pixel_values)):
-            pixel_values_flat += pixel_values[b]
-            tgt_sizes_flat += tgt_sizes[b]
+        for pixel_b, tgt_b in zip(pixel_values, tgt_sizes):
+            if len(pixel_b) != len(tgt_b):
+                raise ValueError("Inconsistent N lengths, found: "
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +8/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7652 - [Core] Logprobs support in Multi-step

- Link: https://github.com/vllm-project/vllm/pull/7652
- Status/date: merged / 2024-08-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `428dd1445ee3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 103 files, +874/-378, 2555 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +2/-2 (4 lines); hunks: -44,13 +44,13; `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -44,7 +44,7; -57,7 +57,7.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +2/-2 (4 lines); hunks: -44,13 +44,13
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -44,7 +44,7; -57,7 +57,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -44,13 +44,13 @@
-from vllm.model_executor.layers.sampler import Sampler
+from vllm.model_executor.layers.sampler import Sampler, SamplerOutput
-from vllm.sequence import IntermediateTensors, SamplerOutput
+from vllm.sequence import IntermediateTensors
diff -- vllm/model_executor/models/minicpmv.py
@@ -44,7 +44,7 @@
-from vllm.model_executor.layers.sampler import Sampler
+from vllm.model_executor.layers.sampler import Sampler, SamplerOutput
@@ -57,7 +57,7 @@
-                           SamplerOutput, SequenceData)
+                           SequenceData)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +2/-2; `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8029 - [MODEL] Qwen Multimodal Support (Qwen-VL / Qwen-VL-Chat)

- Link: https://github.com/vllm-project/vllm/pull/8029
- Status/date: merged / 2024-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `9da25a88aa35`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1110/-208, 1507 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +5/-155 (160 lines); hunks: -26,11 +26,9; -44,6 +42,8; symbols: MiniCPMVImagePixelInputs, get_abs_pos, get_2d_sincos_pos_embed, get_2d_sincos_pos_embed_from_grid, touching `MiniCPMVImagePixelInputs, get_abs_pos, get_2d_sincos_pos_embed`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +5/-155 (160 lines); hunks: -26,11 +26,9; -44,6 +42,8; symbols: MiniCPMVImagePixelInputs, get_abs_pos, get_2d_sincos_pos_embed, get_2d_sincos_pos_embed_from_grid
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -26,11 +26,9 @@
-                    TypedDict, Union)
+                    TypedDict)
-import numpy as np
-import torch.nn.functional as F
@@ -44,6 +42,8 @@
+from vllm.model_executor.layers.resampler import (Resampler2,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +5/-155
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8297 - [Model] support minicpm3

- Link: https://github.com/vllm-project/vllm/pull/8297
- Status/date: merged / 2024-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; associated commits `8a0cf1ddc323`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +281/-37, 425 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm3.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: MiniCPM3Attention, __init__, forward, MiniCPM3DecoderLayer, touching `MiniCPM3Attention, __init__, forward`; `vllm/model_executor/models/minicpm.py` modified +49/-30 (79 lines); hunks: -270,38 +270,47 @@ def __init__(; -344,6 +353,8 @@ def __init__(; symbols: __init__, _init_attn_block, _init_ffn_block, forward, touching `__init__, _init_attn_block, _init_ffn_block`.
- Code diff details:
  - `vllm/model_executor/models/minicpm3.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: MiniCPM3Attention, __init__, forward, MiniCPM3DecoderLayer
  - `vllm/model_executor/models/minicpm.py` modified +49/-30 (79 lines); hunks: -270,38 +270,47 @@ def __init__(; -344,6 +353,8 @@ def __init__(; symbols: __init__, _init_attn_block, _init_ffn_block, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm3.py
@@ -0,0 +1,216 @@
+# coding=utf-8
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2024 The ModelBest team.
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
diff -- vllm/model_executor/models/minicpm.py
@@ -270,38 +270,47 @@ def __init__(
+        self.cache_config = cache_config
+        self.quant_config = quant_config
-        rope_theta = getattr(config, "rope_theta", 10000)
-        rope_scaling = getattr(config, "rope_scaling", None)
-        max_position_embeddings = getattr(config, "max_position_embeddings",
-                                          8192)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm3.py` added +216/-0; `vllm/model_executor/models/minicpm.py` modified +49/-30
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8469 - [CI/Build] Update Ruff version

- Link: https://github.com/vllm-project/vllm/pull/8469
- Status/date: merged / 2024-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `9d104b5beb7b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +50/-77, 409 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -884,7 +884,7 @@ def __new__(; symbols: __new__, based, touching `__new__, based`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -884,7 +884,7 @@ def __new__(; symbols: __new__, based
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -884,7 +884,7 @@ def __new__(
-        instance_class = _SUPPORT_VERSION.get(version, None)
+        instance_class = _SUPPORT_VERSION.get(version)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8687 - [VLM] Use `SequenceData.from_token_counts` to create dummy data

- Link: https://github.com/vllm-project/vllm/pull/8687
- Status/date: merged / 2024-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `5e85f4f82a5b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +73/-80, 387 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-5 (7 lines); hunks: -23,7 +23,6; -56,8 +55,7; symbols: get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv, touching `get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-5 (7 lines); hunks: -23,7 +23,6; -56,8 +55,7; symbols: get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -23,7 +23,6 @@
-from array import array
@@ -56,8 +55,7 @@
-from vllm.sequence import (VLLM_TOKEN_ID_ARRAY_TYPE, IntermediateTensors,
-                           SequenceData)
+from vllm.sequence import IntermediateTensors, SequenceData
@@ -259,8 +257,7 @@ def get_max_minicpmv_image_tokens(ctx: InputContext):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8407 - [Model] Refactor BLIP/BLIP-2 to support composite model loading

- Link: https://github.com/vllm-project/vllm/pull/8407
- Status/date: merged / 2024-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `06ed2815e2be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +113/-114, 445 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-3 (3 lines); hunks: -37,7 +37,6; -59,8 +58,6.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-3 (3 lines); hunks: -37,7 +37,6; -59,8 +58,6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -37,7 +37,6 @@
-from vllm.logger import init_logger
@@ -59,8 +58,6 @@
-logger = init_logger(__name__)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8250 - [BugFix] Propagate 'trust_remote_code' setting in internvl and minicpmv

- Link: https://github.com/vllm-project/vllm/pull/8250
- Status/date: merged / 2024-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `e3dd0692fa2c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +126/-41, 343 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +108/-29 (137 lines); hunks: -33,6 +33,7; -52,6 +53,7; symbols: MiniCPMVImageInput, MiniCPMVImagePixelInputs, forward, _build_image_input, touching `MiniCPMVImageInput, MiniCPMVImagePixelInputs, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +108/-29 (137 lines); hunks: -33,6 +33,7; -52,6 +53,7; symbols: MiniCPMVImageInput, MiniCPMVImagePixelInputs, forward, _build_image_input
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -33,6 +33,7 @@
+from typing_extensions import NotRequired
@@ -52,6 +53,7 @@
+from vllm.multimodal.base import MultiModalInputs
@@ -64,6 +66,17 @@
+class MiniCPMVImageInput(TypedDict):
+    """Input mapper input with auxiliary data for computing image bounds."""
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +108/-29
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7199 - [Model][LoRA]LoRA support added for MiniCPMV2.5

- Link: https://github.com/vllm-project/vllm/pull/7199
- Status/date: merged / 2024-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `3d49776bbb25`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +378/-31, 578 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +72/-22 (94 lines); hunks: -36,7 +36,7; -50,7 +50,9; symbols: load_weights, get_mm_mapping, init_llm, init_vision_module, touching `load_weights, get_mm_mapping, init_llm`; `tests/lora/test_minicpmv_tp.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: do_sample, test_minicpmv_tp2, test_minicpmv_tp4, touching `do_sample, test_minicpmv_tp2, test_minicpmv_tp4`; `tests/lora/test_minicpmv.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: do_sample, test_minicpmv_lora, touching `do_sample, test_minicpmv_lora`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +72/-22 (94 lines); hunks: -36,7 +36,7; -50,7 +50,9; symbols: load_weights, get_mm_mapping, init_llm, init_vision_module
  - `tests/lora/test_minicpmv_tp.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: do_sample, test_minicpmv_tp2, test_minicpmv_tp4
  - `tests/lora/test_minicpmv.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: do_sample, test_minicpmv_lora
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -36,7 +36,7 @@
-from vllm.config import CacheConfig, MultiModalConfig
+from vllm.config import CacheConfig, LoRAConfig, MultiModalConfig
@@ -50,7 +50,9 @@
+from vllm.model_executor.models.module_mapping import MultiModelKeys
+from vllm.model_executor.models.utils import LLMWrapper
@@ -59,10 +61,10 @@
diff -- tests/lora/test_minicpmv_tp.py
@@ -0,0 +1,95 @@
+from typing import List
+import pytest
+import vllm
+from vllm.assets.image import ImageAsset
+from vllm.lora.request import LoRARequest
+from ..utils import multi_gpu_test
diff -- tests/lora/test_minicpmv.py
@@ -0,0 +1,71 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +72/-22
  - tests: `tests/lora/test_minicpmv_tp.py` added +95/-0; `tests/lora/test_minicpmv.py` added +71/-0
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`, `tests/lora/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #8943 - [Model][LoRA]LoRA support added for MiniCPMV2.6

- Link: https://github.com/vllm-project/vllm/pull/8943
- Status/date: merged / 2024-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `8e60afa15eb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +49/-880, 1008 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +34/-67 (101 lines); hunks: -31,17 +31,15; -106,58 +104,6 @@ class MiniCPMVImagePixelInputs(TypedDict):; symbols: MiniCPMVImagePixelInputs, BaseResampler, __init__, _init_weights, touching `MiniCPMVImagePixelInputs, BaseResampler, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +34/-67 (101 lines); hunks: -31,17 +31,15; -106,58 +104,6 @@ class MiniCPMVImagePixelInputs(TypedDict):; symbols: MiniCPMVImagePixelInputs, BaseResampler, __init__, _init_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -31,17 +31,15 @@
-from torch.nn.init import trunc_normal_
-from vllm.model_executor.layers.linear import ReplicatedLinear
-from vllm.model_executor.layers.resampler import (Resampler2,
+from vllm.model_executor.layers.resampler import (BaseResampler, Resampler2,
@@ -106,58 +104,6 @@ class MiniCPMVImagePixelInputs(TypedDict):
-class BaseResampler(nn.Module):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +34/-67
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8991 - [Bugfix] Fix Token IDs Reference for MiniCPM-V When Images are Provided With No Placeholders

- Link: https://github.com/vllm-project/vllm/pull/8991
- Status/date: merged / 2024-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `1fe0a4264aa9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -274,8 +274,8 @@ def get_placeholder(image_size: Tuple[int, int], num_image:...; symbols: get_placeholder, touching `get_placeholder`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -274,8 +274,8 @@ def get_placeholder(image_size: Tuple[int, int], num_image:...; symbols: get_placeholder
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -274,8 +274,8 @@ def get_placeholder(image_size: Tuple[int, int], num_image: int):
+    token_ids = llm_inputs.get("prompt_token_ids")
-        token_ids = llm_inputs.get("prompt_token_ids")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7168 - [Models] Add remaining model PP support

- Link: https://github.com/vllm-project/vllm/pull/7168
- Status/date: merged / 2024-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `0f6d7a9a3479`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 69 files, +2583/-1342, 8557 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +51/-23 (74 lines); hunks: -22,15 +22,15; -41,8 +41,7; symbols: MiniCPMMoE, MiniCPMDecoderLayer, __init__, MiniCPMModel, touching `MiniCPMMoE, MiniCPMDecoderLayer, __init__`; `vllm/model_executor/models/minicpm3.py` modified +17/-9 (26 lines); hunks: -26,6 +26,7; -34,19 +35,20; symbols: MiniCPM3Attention, __init__, _init_attn_block, MiniCPM3Model, touching `MiniCPM3Attention, __init__, _init_attn_block`; `vllm/model_executor/models/minicpmv.py` modified +16/-5 (21 lines); hunks: -45,7 +45,6; -59,7 +58,8; symbols: input_mapper_for_minicpmv, MiniCPMVBaseModel, of, __init__, touching `input_mapper_for_minicpmv, MiniCPMVBaseModel, of`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +51/-23 (74 lines); hunks: -22,15 +22,15; -41,8 +41,7; symbols: MiniCPMMoE, MiniCPMDecoderLayer, __init__, MiniCPMModel
  - `vllm/model_executor/models/minicpm3.py` modified +17/-9 (26 lines); hunks: -26,6 +26,7; -34,19 +35,20; symbols: MiniCPM3Attention, __init__, _init_attn_block, MiniCPM3Model
  - `vllm/model_executor/models/minicpmv.py` modified +16/-5 (21 lines); hunks: -45,7 +45,6; -59,7 +58,8; symbols: input_mapper_for_minicpmv, MiniCPMVBaseModel, of, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -22,15 +22,15 @@
-from typing import Any, Dict, Iterable, List, Optional, Tuple
+from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
-from vllm.distributed import (get_tensor_model_parallel_rank,
+from vllm.distributed import (get_pp_group, get_tensor_model_parallel_rank,
@@ -41,8 +41,7 @@
-from vllm.model_executor.layers.quantization.base_config import (
diff -- vllm/model_executor/models/minicpm3.py
@@ -26,6 +26,7 @@
+from transformers import PretrainedConfig
@@ -34,19 +35,20 @@
-from vllm.model_executor.layers.quantization.base_config import (
-    QuantizationConfig)
+from vllm.model_executor.layers.quantization import QuantizationConfig
+from .utils import make_layers
diff -- vllm/model_executor/models/minicpmv.py
@@ -45,7 +45,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +51/-23; `vllm/model_executor/models/minicpm3.py` modified +17/-9; `vllm/model_executor/models/minicpmv.py` modified +16/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9237 - [Model] support input image embedding for minicpmv

- Link: https://github.com/vllm-project/vllm/pull/9237
- Status/date: merged / 2024-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `04de9057ab80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +101/-43, 296 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +89/-38 (127 lines); hunks: -24,8 +24,8; -65,10 +65,12; symbols: MiniCPMVImageInput, MiniCPMVRawImageInput, MiniCPMVImagePixelInputs, touching `MiniCPMVImageInput, MiniCPMVRawImageInput, MiniCPMVImagePixelInputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +89/-38 (127 lines); hunks: -24,8 +24,8; -65,10 +65,12; symbols: MiniCPMVImageInput, MiniCPMVRawImageInput, MiniCPMVImagePixelInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -24,8 +24,8 @@
-from typing import (Any, Callable, Iterable, List, Mapping, Optional, Tuple,
-                    TypedDict)
+from typing import (Any, Callable, Iterable, List, Literal, Mapping, Optional,
+                    Tuple, TypedDict, Union)
@@ -65,10 +65,12 @@
+RawImageType = Union[Image.Image, torch.Tensor]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +89/-38
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9286 - [Bugfix]Fix MiniCPM's LoRA bug

- Link: https://github.com/vllm-project/vllm/pull/9286
- Status/date: merged / 2024-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; associated commits `250e26a63e24`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +40/-17, 85 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +13/-16 (29 lines); hunks: -474,17 +474,18 @@ def __init__(; -517,11 +518,7 @@ def compute_logits(; symbols: __init__, compute_logits, touching `__init__, compute_logits`; `vllm/model_executor/models/minicpm3.py` modified +22/-0 (22 lines); hunks: -216,6 +216,28 @@ def _init_layers(; symbols: _init_layers, MiniCPM3ForCausalLM, _init_model, touching `_init_layers, MiniCPM3ForCausalLM, _init_model`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +13/-16 (29 lines); hunks: -474,17 +474,18 @@ def __init__(; -517,11 +518,7 @@ def compute_logits(; symbols: __init__, compute_logits
  - `vllm/model_executor/models/minicpm3.py` modified +22/-0 (22 lines); hunks: -216,6 +216,28 @@ def _init_layers(; symbols: _init_layers, MiniCPM3ForCausalLM, _init_model
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -474,17 +474,18 @@ def __init__(
-        if not self.config.tie_word_embeddings:
-            self.lm_head = ParallelLMHead(
-                unpadded_vocab_size,
-                config.hidden_size,
-                org_num_embeddings=config.vocab_size,
-                padding_size=DEFAULT_VOCAB_PADDING_SIZE
diff -- vllm/model_executor/models/minicpm3.py
@@ -216,6 +216,28 @@ def _init_layers(
+    packed_modules_mapping = {
+        "gate_up_proj": [
+            "gate_proj",
+            "up_proj",
+        ],
+    }
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +13/-16; `vllm/model_executor/models/minicpm3.py` modified +22/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8688 - [Core] Rename input data types

- Link: https://github.com/vllm-project/vllm/pull/8688
- Status/date: merged / 2024-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `cee711fdbb88`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +438/-340, 2012 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +9/-9 (18 lines); hunks: -36,7 +36,8; -256,7 +257,7 @@ def get_max_minicpmv_image_tokens(ctx: InputContext):; symbols: get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv, dummy_data_for_minicpmv, touching `get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +9/-9 (18 lines); hunks: -36,7 +36,8; -256,7 +257,7 @@ def get_max_minicpmv_image_tokens(ctx: InputContext):; symbols: get_max_minicpmv_image_tokens, dummy_seq_data_for_minicpmv, dummy_image_for_minicpmv, dummy_data_for_minicpmv
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -36,7 +36,8 @@
-from vllm.inputs import INPUT_REGISTRY, InputContext, LLMInputs
+from vllm.inputs import (INPUT_REGISTRY, DecoderOnlyInputs, InputContext,
+                         token_inputs)
@@ -256,7 +257,7 @@ def get_max_minicpmv_image_tokens(ctx: InputContext):
-    return SequenceData.from_token_counts((0, seq_len))
+    return SequenceData.from_prompt_token_counts((0, seq_len))
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +9/-9
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9396 - [Model][Bugfix] Add FATReLU activation and support for openbmb/MiniCPM-S-1B-sft

- Link: https://github.com/vllm-project/vllm/pull/9396
- Status/date: merged / 2024-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `5b8a1fde8422`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +37/-5, 85 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +9/-4 (13 lines); hunks: -33,7 +33,7; -152,6 +152,7 @@ def __init__(; symbols: __init__, forward, _init_ffn_block, touching `__init__, forward, _init_ffn_block`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +9/-4 (13 lines); hunks: -33,7 +33,7; -152,6 +152,7 @@ def __init__(; symbols: __init__, forward, _init_ffn_block
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -33,7 +33,7 @@
-from vllm.model_executor.layers.activation import SiluAndMul
+from vllm.model_executor.layers.activation import FatreluAndMul, SiluAndMul
@@ -152,6 +152,7 @@ def __init__(
+        hidden_act_param: float,
@@ -163,10 +164,13 @@ def __init__(
-        if hidden_act != "silu":
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +9/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9217 - [VLM] Post-layernorm override and quant config in vision encoder

- Link: https://github.com/vllm-project/vllm/pull/9217
- Status/date: merged / 2024-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `c18e1a341898`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +551/-253, 1787 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +25/-8 (33 lines); hunks: -395,7 +395,7 @@ def __init__(; -647,7 +647,11 @@ def init_llm(; symbols: __init__, init_llm, init_vision_module, init_resampler, touching `__init__, init_llm, init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +25/-8 (33 lines); hunks: -395,7 +395,7 @@ def __init__(; -647,7 +647,11 @@ def init_llm(; symbols: __init__, init_llm, init_vision_module, init_resampler
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -395,7 +395,7 @@ def __init__(
-        self.vpm = self.init_vision_module()
+        self.vpm = self.init_vision_module(config, quant_config)
@@ -647,7 +647,11 @@ def init_llm(
-    def init_vision_module(self) -> nn.Module:
+    def init_vision_module(
+        self,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +25/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9639 - [torch.compile] Adding torch compile annotations to some models

- Link: https://github.com/vllm-project/vllm/pull/9639
- Status/date: merged / 2024-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `8a02cd045ac6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +13/-3, 106 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +2/-0 (2 lines); hunks: -29,6 +29,7; -348,6 +349,7 @@ def forward(; symbols: forward, MiniCPMModel, __init__, touching `forward, MiniCPMModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +2/-0 (2 lines); hunks: -29,6 +29,7; -348,6 +349,7 @@ def forward(; symbols: forward, MiniCPMModel, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -29,6 +29,7 @@
+from vllm.compilation.decorators import support_torch_compile
@@ -348,6 +349,7 @@ def forward(
+@support_torch_compile
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9772 - [Bugfix] Fix prefix strings for quantized VLMs

- Link: https://github.com/vllm-project/vllm/pull/9772
- Status/date: merged / 2024-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `bc73e9821cb4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +288/-97, 1108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +26/-8 (34 lines); hunks: -394,18 +394,23 @@ def __init__(; -644,13 +649,15 @@ def init_llm(; symbols: __init__, init_llm, init_vision_module, touching `__init__, init_llm, init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +26/-8 (34 lines); hunks: -394,18 +394,23 @@ def __init__(; -644,13 +649,15 @@ def init_llm(; symbols: __init__, init_llm, init_vision_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -394,18 +394,23 @@ def __init__(
-        self.llm = self.init_llm(config, cache_config, quant_config)
-        self.vpm = self.init_vision_module(config, quant_config)
+        self.llm = self.init_llm(config,
+                                 cache_config,
+                                 quant_config,
+                                 prefix="llm")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +26/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9891 - [Model] Support bitsandbytes for MiniCPMV

- Link: https://github.com/vllm-project/vllm/pull/9891
- Status/date: merged / 2024-11-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `93a76dd21dce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +43/-0, 57 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +43/-0 (43 lines); hunks: -810,6 +810,28 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -931,6 +953,27 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, MiniCPMV2_6, touching `MiniCPMV2_5, MiniCPMV2_6`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +43/-0 (43 lines); hunks: -810,6 +810,28 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -931,6 +953,27 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, MiniCPMV2_6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -810,6 +810,28 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):
+    # BitandBytes specific attributes
+    default_bitsandbytes_target_modules = [
+        ".gate_proj.",
+        ".down_proj.",
+        ".up_proj.",
+        ".q_proj.",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +43/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8346 - [Core][VLM] Add precise multi-modal placeholder tracking

- Link: https://github.com/vllm-project/vllm/pull/8346
- Status/date: merged / 2024-11-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `6c0b7f548d80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +914/-282, 2989 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +3/-3 (6 lines); hunks: -36,8 +36,8; -277,7 +277,7 @@ def dummy_data_for_minicpmv(ctx: InputContext, seq_len: int,; symbols: dummy_data_for_minicpmv, input_processor_for_minicpmv, touching `dummy_data_for_minicpmv, input_processor_for_minicpmv`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +3/-3 (6 lines); hunks: -36,8 +36,8; -277,7 +277,7 @@ def dummy_data_for_minicpmv(ctx: InputContext, seq_len: int,; symbols: dummy_data_for_minicpmv, input_processor_for_minicpmv
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -36,8 +36,8 @@
-from vllm.inputs import (INPUT_REGISTRY, DecoderOnlyInputs, InputContext,
-                         token_inputs)
+from vllm.inputs import (INPUT_REGISTRY, DecoderOnlyInputs, DummyData,
+                         InputContext, token_inputs)
@@ -277,7 +277,7 @@ def dummy_data_for_minicpmv(ctx: InputContext, seq_len: int,
-    return seq_data, mm_data
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9946 - [torch.compile] Adding torch compile annotations to vision-language models

- Link: https://github.com/vllm-project/vllm/pull/9946
- Status/date: merged / 2024-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `ae5279a16385`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +21/-8, 81 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +6/-1 (7 lines); hunks: -564,8 +564,13 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +6/-1 (7 lines); hunks: -564,8 +564,13 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -564,8 +564,13 @@ def forward(
+        # always pass the input via `inputs_embeds`
+        # to make sure the computation graph is consistent
+        # for `torch.compile` integration
+        input_ids = None
-            input_ids=None,
+            input_ids=input_ids,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9917 - [Bugfix] Fix MiniCPMV and Mllama BNB bug

- Link: https://github.com/vllm-project/vllm/pull/9917
- Status/date: merged / 2024-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `c49f0407ba60`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +145/-65, 357 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +83/-37 (120 lines); hunks: -131,16 +131,22 @@ class MiniCPMVImageEmbeddingInputs(TypedDict):; -404,7 +410,10 @@ def __init__(; symbols: MiniCPMVImageEmbeddingInputs, Resampler2_5, __init__, touching `MiniCPMVImageEmbeddingInputs, Resampler2_5, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +83/-37 (120 lines); hunks: -131,16 +131,22 @@ class MiniCPMVImageEmbeddingInputs(TypedDict):; -404,7 +410,10 @@ def __init__(; symbols: MiniCPMVImageEmbeddingInputs, Resampler2_5, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -131,16 +131,22 @@ class MiniCPMVImageEmbeddingInputs(TypedDict):
-    def __init__(
-            self,
-            num_queries: int,
-            embed_dim: int,
-            num_heads: int,
-            kv_dim: Optional[int] = None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +83/-37
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9987 - [Misc]Reduce BNB static variable

- Link: https://github.com/vllm-project/vllm/pull/9987
- Status/date: merged / 2024-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `fb2716d64117`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +20/-46, 178 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-8 (8 lines); hunks: -854,10 +854,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -1008,10 +1004,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, MiniCPMV2_6, touching `MiniCPMV2_5, MiniCPMV2_6`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-8 (8 lines); hunks: -854,10 +854,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -1008,10 +1004,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, MiniCPMV2_6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -854,10 +854,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):
-    # in TP, these weights are partitioned along the column dimension (dim=-1)
-    column_parallel_weights_modules = [
-        ".down_proj.", ".o_proj.", ".self_attn.out_proj.", ".fc2."
-    ]
@@ -1008,10 +1004,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):
-    # in TP, these weights are partitioned along the column dimension (dim=-1)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8464 - [CI/Build] drop support for Python 3.8 EOL

- Link: https://github.com/vllm-project/vllm/pull/8464
- Status/date: merged / 2024-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `21063c11c7d3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 115 files, +240/-322, 1657 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3; `vllm/model_executor/models/minicpm3.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3; `vllm/model_executor/models/minicpmv.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3
  - `vllm/model_executor/models/minicpm3.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3
  - `vllm/model_executor/models/minicpmv.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -1,4 +1,3 @@
-# coding=utf-8
diff -- vllm/model_executor/models/minicpm3.py
@@ -1,4 +1,3 @@
-# coding=utf-8
diff -- vllm/model_executor/models/minicpmv.py
@@ -1,4 +1,3 @@
-# coding=utf-8
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +0/-1; `vllm/model_executor/models/minicpm3.py` modified +0/-1; `vllm/model_executor/models/minicpmv.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9888 - [V1] Make v1 more testable

- Link: https://github.com/vllm-project/vllm/pull/9888
- Status/date: merged / 2024-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `d58268c56a8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 75 files, +243/-165, 1509 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +2/-2 (4 lines); hunks: -43,7 +43,7; -496,7 +496,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -41,7 +41,7; -420,7 +420,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +2/-2 (4 lines); hunks: -43,7 +43,7; -496,7 +496,7 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -41,7 +41,7; -420,7 +420,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -43,7 +43,7 @@
-from vllm.model_executor.layers.sampler import Sampler, SamplerOutput
+from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
@@ -496,7 +496,7 @@ def __init__(
-        self.sampler = Sampler()
+        self.sampler = get_sampler()
diff -- vllm/model_executor/models/minicpmv.py
@@ -41,7 +41,7 @@
-from vllm.model_executor.layers.sampler import Sampler, SamplerOutput
+from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
@@ -420,7 +420,7 @@ def __init__(
-        self.sampler = Sampler()
+        self.sampler = get_sampler()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +2/-2; `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10040 - [0/N] Rename `MultiModalInputs` to `MultiModalKwargs`

- Link: https://github.com/vllm-project/vllm/pull/10040
- Status/date: merged / 2024-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `e0191a95d88c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +151/-121, 1045 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -52,7 +52,7; -374,7 +374,7 @@ def input_mapper_for_minicpmv(ctx: InputContext, data: object):; symbols: input_mapper_for_minicpmv, MiniCPMVBaseModel, touching `input_mapper_for_minicpmv, MiniCPMVBaseModel`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -52,7 +52,7; -374,7 +374,7 @@ def input_mapper_for_minicpmv(ctx: InputContext, data: object):; symbols: input_mapper_for_minicpmv, MiniCPMVBaseModel
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -52,7 +52,7 @@
-from vllm.multimodal.base import MultiModalInputs
+from vllm.multimodal.base import MultiModalKwargs
@@ -374,7 +374,7 @@ def input_mapper_for_minicpmv(ctx: InputContext, data: object):
-    return MultiModalInputs(batch_data)
+    return MultiModalKwargs(batch_data)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9983 - [5/N] pass the whole config to model

- Link: https://github.com/vllm-project/vllm/pull/9983
- Status/date: merged / 2024-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `1a95f10ee7d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 75 files, +583/-654, 2736 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +19/-29 (48 lines); hunks: -34,7 +34,7; -385,11 +385,13 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Sup...; symbols: MiniCPMVBaseModel, __init__, MiniCPMV2_0, init_llm, touching `MiniCPMVBaseModel, __init__, MiniCPMV2_0`; `vllm/model_executor/models/minicpm.py` modified +7/-5 (12 lines); hunks: -29,7 +29,7; -463,12 +463,14 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, Supports...; symbols: MiniCPMForCausalLM, __init__, touching `MiniCPMForCausalLM, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +19/-29 (48 lines); hunks: -34,7 +34,7; -385,11 +385,13 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Sup...; symbols: MiniCPMVBaseModel, __init__, MiniCPMV2_0, init_llm
  - `vllm/model_executor/models/minicpm.py` modified +7/-5 (12 lines); hunks: -29,7 +29,7; -463,12 +463,14 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, Supports...; symbols: MiniCPMForCausalLM, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -34,7 +34,7 @@
-from vllm.config import CacheConfig, LoRAConfig, MultiModalConfig
+from vllm.config import CacheConfig, VllmConfig
@@ -385,11 +385,13 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, SupportsPP):
-        config: PretrainedConfig,
-        multimodal_config: MultiModalConfig,
-        cache_config: Optional[CacheConfig] = None,
diff -- vllm/model_executor/models/minicpm.py
@@ -29,7 +29,7 @@
-from vllm.config import CacheConfig, LoRAConfig
+from vllm.config import CacheConfig, LoRAConfig, VllmConfig
@@ -463,12 +463,14 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-        config: PretrainedConfig,
-        cache_config: Optional[CacheConfig] = None,
-        quant_config: Optional[QuantizationConfig] = None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +19/-29; `vllm/model_executor/models/minicpm.py` modified +7/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10205 - [6/N] pass whole config to inner model

- Link: https://github.com/vllm-project/vllm/pull/10205
- Status/date: merged / 2024-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `f89d18ff74e4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 69 files, +681/-963, 3644 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +19/-37 (56 lines); hunks: -34,7 +34,7; -59,7 +59,7; symbols: __init__, get_mm_mapping, init_llm, touching `__init__, get_mm_mapping, init_llm`; `vllm/model_executor/models/minicpm.py` modified +17/-21 (38 lines); hunks: -29,7 +29,7; -53,7 +53,8; symbols: MiniCPMMoE, forward, MiniCPMModel, __init__, touching `MiniCPMMoE, forward, MiniCPMModel`; `vllm/model_executor/models/minicpm3.py` modified +5/-7 (12 lines); hunks: -28,7 +28,7; -40,7 +40,7; symbols: MiniCPM3Attention, MiniCPM3ForCausalLM, _init_model, touching `MiniCPM3Attention, MiniCPM3ForCausalLM, _init_model`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +19/-37 (56 lines); hunks: -34,7 +34,7; -59,7 +59,7; symbols: __init__, get_mm_mapping, init_llm
  - `vllm/model_executor/models/minicpm.py` modified +17/-21 (38 lines); hunks: -29,7 +29,7; -53,7 +53,8; symbols: MiniCPMMoE, forward, MiniCPMModel, __init__
  - `vllm/model_executor/models/minicpm3.py` modified +5/-7 (12 lines); hunks: -28,7 +28,7; -40,7 +40,7; symbols: MiniCPM3Attention, MiniCPM3ForCausalLM, _init_model
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -34,7 +34,7 @@
-from vllm.config import CacheConfig, VllmConfig
+from vllm.config import VllmConfig
@@ -59,7 +59,7 @@
-from .utils import is_pp_missing_parameter
+from .utils import is_pp_missing_parameter, maybe_prefix
@@ -390,7 +390,6 @@ def __init__(
diff -- vllm/model_executor/models/minicpm.py
@@ -29,7 +29,7 @@
-from vllm.config import CacheConfig, LoRAConfig, VllmConfig
+from vllm.config import CacheConfig, VllmConfig
@@ -53,7 +53,8 @@
-                    make_empty_intermediate_tensors_factory, make_layers)
+                    make_empty_intermediate_tensors_factory, make_layers,
+                    maybe_prefix)
diff -- vllm/model_executor/models/minicpm3.py
@@ -28,7 +28,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +19/-37; `vllm/model_executor/models/minicpm.py` modified +17/-21; `vllm/model_executor/models/minicpm3.py` modified +5/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10044 - [1/N] Initial prototype for multi-modal processor

- Link: https://github.com/vllm-project/vllm/pull/10044
- Status/date: merged / 2024-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `0b8bb86bf19d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 48 files, +1133/-437, 2631 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-2 (3 lines); hunks: -51,8 +51,7.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-2 (3 lines); hunks: -51,8 +51,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -51,8 +51,7 @@
-from vllm.multimodal import MULTIMODAL_REGISTRY
-from vllm.multimodal.base import MultiModalKwargs
+from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargs
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10312 - [Bugfix] Fix unable to load some models

- Link: https://github.com/vllm-project/vllm/pull/10312
- Status/date: merged / 2024-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `972112d82f00`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +339/-58, 604 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +8/-24 (32 lines); hunks: -382,11 +382,7 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Supp...; -699,12 +695,8 @@ def is_default_weight_loading(self, name: str) -> bool:; symbols: MiniCPMVBaseModel, __init__, is_default_weight_loading, MiniCPMV2_0, touching `MiniCPMVBaseModel, __init__, is_default_weight_loading`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +8/-24 (32 lines); hunks: -382,11 +382,7 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Supp...; -699,12 +695,8 @@ def is_default_weight_loading(self, name: str) -> bool:; symbols: MiniCPMVBaseModel, __init__, is_default_weight_loading, MiniCPMV2_0
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -382,11 +382,7 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, SupportsPP):
-    def __init__(
-        self,
-        vllm_config: VllmConfig,
-        prefix: str = "",
-    ):
+    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +8/-24
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10374 - [V1] Refactor model executable interface for all text-only language models

- Link: https://github.com/vllm-project/vllm/pull/10374
- Status/date: merged / 2024-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `643ecf7b11a3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +483/-90, 1777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +6/-1 (7 lines); hunks: -504,16 +504,21 @@ def _init_model(self, *, vllm_config: VllmConfig, prefix:...; symbols: _init_model, get_input_embeddings, forward, compute_logits, touching `_init_model, get_input_embeddings, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +6/-1 (7 lines); hunks: -504,16 +504,21 @@ def _init_model(self, *, vllm_config: VllmConfig, prefix:...; symbols: _init_model, get_input_embeddings, forward, compute_logits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -504,16 +504,21 @@ def _init_model(self, *, vllm_config: VllmConfig, prefix: str = ""):
+    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+        return self.model.get_input_embeddings(input_ids)
+        inputs_embeds: Optional[torch.Tensor] = None,
-                                   attn_metadata, intermediate_tensors)
+                                   attn_metadata, intermediate_tensors,
+                                   inputs_embeds)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10327 - [Misc] Add uninitialized params tracking for `AutoWeightsLoader`

- Link: https://github.com/vllm-project/vllm/pull/10327
- Status/date: merged / 2024-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `c4e464333eac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +454/-185, 2342 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +9/-5 (14 lines); hunks: -24,7 +24,7; -602,7 +602,8 @@ def sample(; symbols: sample, load_weights, touching `sample, load_weights`; `vllm/model_executor/models/minicpm.py` modified +6/-2 (8 lines); hunks: -21,7 +21,7; -534,7 +534,8 @@ def sample(; symbols: sample, load_weights, touching `sample, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +9/-5 (14 lines); hunks: -24,7 +24,7; -602,7 +602,8 @@ def sample(; symbols: sample, load_weights
  - `vllm/model_executor/models/minicpm.py` modified +6/-2 (8 lines); hunks: -21,7 +21,7; -534,7 +534,8 @@ def sample(; symbols: sample, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -24,7 +24,7 @@
-                    Tuple, TypedDict, Union)
+                    Set, Tuple, TypedDict, Union)
@@ -602,7 +602,8 @@ def sample(
-    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+    def load_weights(self, weights: Iterable[Tuple[str,
+                                                   torch.Tensor]]) -> Set[str]:
diff -- vllm/model_executor/models/minicpm.py
@@ -21,7 +21,7 @@
-from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
+from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union
@@ -534,7 +534,8 @@ def sample(
-    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+    def load_weights(self, weights: Iterable[Tuple[str,
+                                                   torch.Tensor]]) -> Set[str]:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +9/-5; `vllm/model_executor/models/minicpm.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10558 - [torch.compile] support all attention backends

- Link: https://github.com/vllm-project/vllm/pull/10558
- Status/date: merged / 2024-11-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; associated commits `eebad39f2656`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +879/-651, 3470 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +8/-3 (11 lines); hunks: -192,6 +192,7 @@ def __init__(; -246,7 +247,8 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `vllm/model_executor/models/minicpm3.py` modified +6/-3 (9 lines); hunks: -60,6 +60,7 @@ def __init__(; -119,7 +120,8 @@ def __init__(; symbols: __init__, forward, _init_attn_block, _init_layers, touching `__init__, forward, _init_attn_block`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +8/-3 (11 lines); hunks: -192,6 +192,7 @@ def __init__(; -246,7 +247,8 @@ def __init__(; symbols: __init__, forward
  - `vllm/model_executor/models/minicpm3.py` modified +6/-3 (9 lines); hunks: -60,6 +60,7 @@ def __init__(; -119,7 +120,8 @@ def __init__(; symbols: __init__, forward, _init_attn_block, _init_layers
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -192,6 +192,7 @@ def __init__(
+        prefix: str = "",
@@ -246,7 +247,8 @@ def __init__(
-                              quant_config=quant_config)
+                              quant_config=quant_config,
+                              prefix=f"{prefix}.attn")
@@ -273,6 +275,7 @@ def __init__(
diff -- vllm/model_executor/models/minicpm3.py
@@ -60,6 +60,7 @@ def __init__(
+        prefix: str = "",
@@ -119,7 +120,8 @@ def __init__(
-                              quant_config=quant_config)
+                              quant_config=quant_config,
+                              prefix=f"{prefix}.attn")
@@ -195,6 +197,7 @@ def _init_attn_block(self):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +8/-3; `vllm/model_executor/models/minicpm3.py` modified +6/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10597 - [Misc]Further reduce BNB static variable

- Link: https://github.com/vllm-project/vllm/pull/10597
- Status/date: merged / 2024-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `15cc2a9f1acb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +131/-219, 680 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-34 (34 lines); hunks: -822,25 +822,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -964,21 +945,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, MiniCPMV2_6, touching `MiniCPMV2_5, MiniCPMV2_6`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-34 (34 lines); hunks: -822,25 +822,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -964,21 +945,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, MiniCPMV2_6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -822,25 +822,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):
-    default_bitsandbytes_target_modules = [
-        ".gate_proj.",
-        ".down_proj.",
-        ".up_proj.",
-        ".q_proj.",
-        ".k_proj.",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-34
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10682 - [Model] support bitsandbytes quantization with minicpm3 model

- Link: https://github.com/vllm-project/vllm/pull/10682
- Status/date: merged / 2024-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm3.py`; associated commits `70dc14fbd09d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-0, 13 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm3.py` modified +6/-0 (6 lines); hunks: -241,6 +241,12 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):; symbols: MiniCPM3ForCausalLM, _init_model, touching `MiniCPM3ForCausalLM, _init_model`.
- Code diff details:
  - `vllm/model_executor/models/minicpm3.py` modified +6/-0 (6 lines); hunks: -241,6 +241,12 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):; symbols: MiniCPM3ForCausalLM, _init_model
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm3.py
@@ -241,6 +241,12 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):
+    bitsandbytes_stacked_params_mapping = {
+        # shard_name, weight_name, index
+        "gate_proj": ("gate_up_proj", 0),
+        "up_proj": ("gate_up_proj", 1),
+    }
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm3.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10751 - [Model] Clean up MiniCPMV

- Link: https://github.com/vllm-project/vllm/pull/10751
- Status/date: merged / 2024-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `fa6ecb9aa7a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +149/-215, 657 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +79/-74 (153 lines); hunks: -52,7 +52,7; -378,6 +378,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, forward, load_weights, MiniCPMForCausalLM, touching `__init__, forward, load_weights`; `vllm/model_executor/models/minicpmv.py` modified +33/-103 (136 lines); hunks: -22,7 +22,7; -37,19 +37,15; symbols: input_processor_for_minicpmv, get_placeholder, __init__, sampler, touching `input_processor_for_minicpmv, get_placeholder, __init__`; `vllm/model_executor/models/minicpm3.py` modified +2/-3 (5 lines); hunks: -40,7 +40,7; -248,5 +248,4 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):; symbols: MiniCPM3Attention, MiniCPM3ForCausalLM, _init_model, touching `MiniCPM3Attention, MiniCPM3ForCausalLM, _init_model`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +79/-74 (153 lines); hunks: -52,7 +52,7; -378,6 +378,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, forward, load_weights, MiniCPMForCausalLM
  - `vllm/model_executor/models/minicpmv.py` modified +33/-103 (136 lines); hunks: -22,7 +22,7; -37,19 +37,15; symbols: input_processor_for_minicpmv, get_placeholder, __init__, sampler
  - `vllm/model_executor/models/minicpm3.py` modified +2/-3 (5 lines); hunks: -40,7 +40,7; -248,5 +248,4 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):; symbols: MiniCPM3Attention, MiniCPM3ForCausalLM, _init_model
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -52,7 +52,7 @@
-from .utils import (is_pp_missing_parameter,
+from .utils import (AutoWeightsLoader, is_pp_missing_parameter,
@@ -378,6 +378,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.num_experts = getattr(self.config, "num_experts", 0)
@@ -437,6 +438,73 @@ def forward(
+    def load_weights(self, weights: Iterable[Tuple[str,
diff -- vllm/model_executor/models/minicpmv.py
@@ -22,7 +22,7 @@
-from functools import partial
+from functools import cached_property, partial
@@ -37,19 +37,15 @@
-from vllm.model_executor.layers.logits_processor import LogitsProcessor
-from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
diff -- vllm/model_executor/models/minicpm3.py
@@ -40,7 +40,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +79/-74; `vllm/model_executor/models/minicpmv.py` modified +33/-103; `vllm/model_executor/models/minicpm3.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10842 - [Model] support bitsandbytes quantization with minicpm model

- Link: https://github.com/vllm-project/vllm/pull/10842
- Status/date: merged / 2024-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `d746268e92dc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +10/-0, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +10/-0 (10 lines); hunks: -534,6 +534,16 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: MiniCPMForCausalLM, __init__, touching `MiniCPMForCausalLM, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +10/-0 (10 lines); hunks: -534,6 +534,16 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: MiniCPMForCausalLM, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -534,6 +534,16 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
+    # BitandBytes specific attributes
+    bitsandbytes_stacked_params_mapping = {
+        # shard_name, weight_name, index
+        "q_proj": ("qkv_proj", 0),
+        "k_proj": ("qkv_proj", 1),
+        "v_proj": ("qkv_proj", 2),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +10/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9057 - [Misc] LoRA + Chunked Prefill

- Link: https://github.com/vllm-project/vllm/pull/9057
- Status/date: merged / 2024-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `d5c5154fcf4c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +49/-20, 208 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +2/-0 (2 lines); hunks: -69,6 +69,7 @@ def test_minicpmv_tp2(minicpmv_lora_files, fully_sharded):; -89,6 +90,7 @@ def test_minicpmv_tp4(minicpmv_lora_files, fully_sharded):; symbols: test_minicpmv_tp2, test_minicpmv_tp4, touching `test_minicpmv_tp2, test_minicpmv_tp4`; `vllm/core/scheduler.py` modified +12/-3 (15 lines); hunks: -166,9 +166,18 @@ def is_empty(self) -> bool:; symbols: is_empty, _sort_by_lora_ids, key_fn, lora_requests, touching `is_empty, _sort_by_lora_ids, key_fn`; `vllm/worker/model_runner.py` modified +7/-5 (12 lines); hunks: -622,11 +622,13 @@ def _compute_lora_input(self, inter_data: InterDataForSeqG...; symbols: _compute_lora_input, _compute_prompt_adapter_input, touching `_compute_lora_input, _compute_prompt_adapter_input`; `vllm/config.py` modified +2/-1 (3 lines); hunks: -1707,7 +1707,8 @@ def verify_with_scheduler_config(self, scheduler_config: S...; symbols: verify_with_scheduler_config, touching `verify_with_scheduler_config`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +2/-0 (2 lines); hunks: -69,6 +69,7 @@ def test_minicpmv_tp2(minicpmv_lora_files, fully_sharded):; -89,6 +90,7 @@ def test_minicpmv_tp4(minicpmv_lora_files, fully_sharded):; symbols: test_minicpmv_tp2, test_minicpmv_tp4
  - `vllm/core/scheduler.py` modified +12/-3 (15 lines); hunks: -166,9 +166,18 @@ def is_empty(self) -> bool:; symbols: is_empty, _sort_by_lora_ids, key_fn, lora_requests
  - `vllm/worker/model_runner.py` modified +7/-5 (12 lines); hunks: -622,11 +622,13 @@ def _compute_lora_input(self, inter_data: InterDataForSeqG...; symbols: _compute_lora_input, _compute_prompt_adapter_input
  - `vllm/config.py` modified +2/-1 (3 lines); hunks: -1707,7 +1707,8 @@ def verify_with_scheduler_config(self, scheduler_config: S...; symbols: verify_with_scheduler_config
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -69,6 +69,7 @@ def test_minicpmv_tp2(minicpmv_lora_files, fully_sharded):
+        enable_chunked_prefill=True,
@@ -89,6 +90,7 @@ def test_minicpmv_tp4(minicpmv_lora_files, fully_sharded):
+        enable_chunked_prefill=True,
diff -- vllm/core/scheduler.py
@@ -166,9 +166,18 @@ def is_empty(self) -> bool:
-        self.scheduled_seq_groups = sorted(
-            self.scheduled_seq_groups,
-            key=lambda g: (g.seq_group.lora_int_id, g.seq_group.request_id))
+        assert 0 <= self.num_prefill_groups <= len(self.scheduled_seq_groups)
+        def key_fn(group: ScheduledSequenceGroup):
+            key = (group.seq_group.lora_int_id, group.seq_group.request_id)
diff -- vllm/worker/model_runner.py
@@ -622,11 +622,13 @@ def _compute_lora_input(self, inter_data: InterDataForSeqGroup,
-        inter_data.lora_prompt_mapping.append(
-            [lora_id] *
-            (query_len if seq_group_metadata.sampling_params
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +2/-0
  - runtime: `vllm/core/scheduler.py` modified +12/-3; `vllm/worker/model_runner.py` modified +7/-5; `vllm/config.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #11631 - [Bugfix] Validate and concatenate image embeddings in MiniCPMVBaseModel

- Link: https://github.com/vllm-project/vllm/pull/11631
- Status/date: merged / 2024-12-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `36e767004539`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-0, 13 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +6/-0 (6 lines); hunks: -487,6 +487,12 @@ def _parse_and_validate_inputs(; symbols: _parse_and_validate_inputs, touching `_parse_and_validate_inputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +6/-0 (6 lines); hunks: -487,6 +487,12 @@ def _parse_and_validate_inputs(; symbols: _parse_and_validate_inputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -487,6 +487,12 @@ def _parse_and_validate_inputs(
+            if not isinstance(image_embeds, (torch.Tensor, list)):
+                raise ValueError(f"Incorrect type of image embeds. "
+                                 f"Got type: {type(image_embeds)}")
+            if isinstance(image_embeds, list):
+                image_embeds = torch.concat(image_embeds)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11736 - [Model] Remove unnecessary weight initialization logic

- Link: https://github.com/vllm-project/vllm/pull/11736
- Status/date: merged / 2025-01-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `65c08928c2db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +5/-22, 83 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-2 (2 lines); hunks: -141,8 +141,6 @@ def __init__(self,; symbols: __init__, _set_2d_pos_cache, touching `__init__, _set_2d_pos_cache`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-2 (2 lines); hunks: -141,8 +141,6 @@ def __init__(self,; symbols: __init__, _set_2d_pos_cache
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -141,8 +141,6 @@ def __init__(self,
-        self.apply(self._init_weights)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11234 - [Kernel][LoRA]Punica prefill kernels fusion

- Link: https://github.com/vllm-project/vllm/pull/11234
- Status/date: merged / 2025-01-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `b278557935d7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +707/-764, 2124 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +44/-19 (63 lines); hunks: -3,10 +3,10; -17,13 +17,11; symbols: do_sample, test_minicpmv_tp2, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, touching `do_sample, test_minicpmv_tp2, test_minicpmv_lora`; `vllm/lora/ops/sgmv_expand_slice.py` removed +0/-241 (241 lines); hunks: -1,241 +0,0; symbols: _sgmv_expand_slice_kernel, _sgmv_expand_slice, sgmv_expand_slice_fake, touching `_sgmv_expand_slice_kernel, _sgmv_expand_slice, sgmv_expand_slice_fake`; `vllm/lora/ops/sgmv_expand.py` modified +128/-77 (205 lines); hunks: -1,66 +1,109; -74,52 +117,57 @@ def _sgmv_expand_kernel(; symbols: _sgmv_expand_kernel, _sgmv_expand, sgmv_expand_fake, touching `_sgmv_expand_kernel, _sgmv_expand, sgmv_expand_fake`; `vllm/lora/punica_wrapper/punica_gpu.py` modified +55/-99 (154 lines); hunks: -5,7 +5,7; -16,7 +16,6; symbols: __init__, _shrink_prefill, _apply_shrink_prefill, _shrink_decode, touching `__init__, _shrink_prefill, _apply_shrink_prefill`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +44/-19 (63 lines); hunks: -3,10 +3,10; -17,13 +17,11; symbols: do_sample, test_minicpmv_tp2, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras
  - `vllm/lora/ops/sgmv_expand_slice.py` removed +0/-241 (241 lines); hunks: -1,241 +0,0; symbols: _sgmv_expand_slice_kernel, _sgmv_expand_slice, sgmv_expand_slice_fake
  - `vllm/lora/ops/sgmv_expand.py` modified +128/-77 (205 lines); hunks: -1,66 +1,109; -74,52 +117,57 @@ def _sgmv_expand_kernel(; symbols: _sgmv_expand_kernel, _sgmv_expand, sgmv_expand_fake
  - `vllm/lora/punica_wrapper/punica_gpu.py` modified +55/-99 (154 lines); hunks: -5,7 +5,7; -16,7 +16,6; symbols: __init__, _shrink_prefill, _apply_shrink_prefill, _shrink_decode
  - `vllm/lora/ops/sgmv_shrink.py` modified +74/-55 (129 lines); hunks: -5,48 +5,60; -61,11 +73,22 @@ def _sgmv_shrink_kernel(; symbols: _sgmv_shrink_kernel, _sgmv_shrink
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -3,10 +3,10 @@
+from tests.utils import fork_new_process_for_each_test
-from ..utils import multi_gpu_test
+from vllm.platforms import current_platform
@@ -17,13 +17,11 @@
-    ImageAsset("cherry_blossom"),
-    "A pink cherry blossom tree with a blue sky in the background.",
diff -- vllm/lora/ops/sgmv_expand_slice.py
@@ -1,241 +0,0 @@
-"""
-Based on:
-Chen, L., Ye, Z., Wu, Y., Zhuo, D., Ceze, L., & Krishnamurthy, A. (2023).
-Punica: Multi-Tenant LoRA Serving.
-https://arxiv.org/abs/2310.18547
-"""
diff -- vllm/lora/ops/sgmv_expand.py
@@ -1,66 +1,109 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +44/-19
  - runtime: `vllm/lora/ops/sgmv_expand_slice.py` removed +0/-241; `vllm/lora/ops/sgmv_expand.py` modified +128/-77; `vllm/lora/punica_wrapper/punica_gpu.py` modified +55/-99; `vllm/lora/ops/sgmv_shrink.py` modified +74/-55; `vllm/lora/ops/utils.py` modified +120/-1
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #11578 - [Model] Initialize support for Deepseek-VL2 models

- Link: https://github.com/vllm-project/vllm/pull/11578
- Status/date: merged / 2025-01-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `f967e51f3864`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1050/-9, 1239 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -657,7 +657,7 @@ def init_vision_module(; symbols: init_vision_module, touching `init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -657,7 +657,7 @@ def init_vision_module(; symbols: init_vision_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -657,7 +657,7 @@ def init_vision_module(
-        # TODO: refactor this vision model
+        # TODO: refactor vision model through timm wrapper from transformers
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11924 - [Misc] Merge bitsandbytes_stacked_params_mapping and packed_modules_mapping

- Link: https://github.com/vllm-project/vllm/pull/11924
- Status/date: merged / 2025-01-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `a3a3ee4e6feb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +49/-200, 454 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-20 (20 lines); hunks: -761,16 +761,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -881,16 +871,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, MiniCPMV2_6, touching `MiniCPMV2_5, MiniCPMV2_6`; `vllm/model_executor/models/minicpm.py` modified +0/-10 (10 lines); hunks: -534,16 +534,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: MiniCPMForCausalLM, __init__, touching `MiniCPMForCausalLM, __init__`; `vllm/model_executor/models/minicpm3.py` modified +0/-6 (6 lines); hunks: -241,11 +241,5 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):; symbols: MiniCPM3ForCausalLM, _init_model, touching `MiniCPM3ForCausalLM, _init_model`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-20 (20 lines); hunks: -761,16 +761,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -881,16 +871,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, MiniCPMV2_6
  - `vllm/model_executor/models/minicpm.py` modified +0/-10 (10 lines); hunks: -534,16 +534,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: MiniCPMForCausalLM, __init__
  - `vllm/model_executor/models/minicpm3.py` modified +0/-6 (6 lines); hunks: -241,11 +241,5 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):; symbols: MiniCPM3ForCausalLM, _init_model
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -761,16 +761,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):
-    # BitandBytes specific attributes
-    bitsandbytes_stacked_params_mapping = {
-        # shard_name, weight_name, index
-        "q_proj": ("qkv_proj", 0),
-        "k_proj": ("qkv_proj", 1),
-        "v_proj": ("qkv_proj", 2),
diff -- vllm/model_executor/models/minicpm.py
@@ -534,16 +534,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-    # BitandBytes specific attributes
-    bitsandbytes_stacked_params_mapping = {
-        # shard_name, weight_name, index
-        "q_proj": ("qkv_proj", 0),
-        "k_proj": ("qkv_proj", 1),
-        "v_proj": ("qkv_proj", 2),
diff -- vllm/model_executor/models/minicpm3.py
@@ -241,11 +241,5 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-20; `vllm/model_executor/models/minicpm.py` modified +0/-10; `vllm/model_executor/models/minicpm3.py` modified +0/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12069 - [Model] Refactoring of MiniCPM-V and add MiniCPM-o-2.6 support for vLLM

- Link: https://github.com/vllm-project/vllm/pull/12069
- Status/date: merged / 2025-01-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `d93bf4da855a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +1622/-186, 2209 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +668/-175 (843 lines); hunks: -22,21 +22,21; -48,48 +48,45; symbols: MiniCPMVRawImageInput, MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, MiniCPMVEmbeddingItems, touching `MiniCPMVRawImageInput, MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs`; `vllm/model_executor/models/minicpmo.py` added +811/-0 (811 lines); hunks: -0,0 +1,811; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, MiniCPMOAudioEmbeddingItems, __init__, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, MiniCPMOAudioEmbeddingItems`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +668/-175 (843 lines); hunks: -22,21 +22,21; -48,48 +48,45; symbols: MiniCPMVRawImageInput, MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, MiniCPMVEmbeddingItems
  - `vllm/model_executor/models/minicpmo.py` added +811/-0 (811 lines); hunks: -0,0 +1,811; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, MiniCPMOAudioEmbeddingItems, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -22,21 +22,21 @@
+from collections import Counter
-from typing import (Any, Callable, Iterable, List, Literal, Mapping, Optional,
-                    Set, Tuple, TypedDict, Union)
+from itertools import accumulate
+from typing import (Any, Callable, Dict, Iterable, List, Literal, Mapping,
+                    Optional, Set, Tuple, TypedDict, Union)
diff -- vllm/model_executor/models/minicpmo.py
@@ -0,0 +1,811 @@
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
+# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +668/-175; `vllm/model_executor/models/minicpmo.py` added +811/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12628 - [Misc] Add SPDX-License-Identifier headers to python source files

- Link: https://github.com/vllm-project/vllm/pull/12628
- Status/date: merged / 2025-02-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `e489ad7a210f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1012 files, +1884/-2, 5942 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5; `vllm/model_executor/models/minicpm3.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5; `vllm/model_executor/models/minicpmo.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5; `vllm/model_executor/models/minicpmv.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5
  - `vllm/model_executor/models/minicpm3.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5
  - `vllm/model_executor/models/minicpmo.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5
  - `vllm/model_executor/models/minicpmv.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5
  - `tests/lora/test_minicpmv_tp.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -1,3 +1,5 @@
+# SPDX-License-Identifier: Apache-2.0
diff -- vllm/model_executor/models/minicpm3.py
@@ -1,3 +1,5 @@
+# SPDX-License-Identifier: Apache-2.0
diff -- vllm/model_executor/models/minicpmo.py
@@ -1,3 +1,5 @@
+# SPDX-License-Identifier: Apache-2.0
diff -- vllm/model_executor/models/minicpmv.py
@@ -1,3 +1,5 @@
+# SPDX-License-Identifier: Apache-2.0
diff -- tests/lora/test_minicpmv_tp.py
@@ -1,3 +1,5 @@
+# SPDX-License-Identifier: Apache-2.0
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +2/-0; `vllm/model_executor/models/minicpm3.py` modified +2/-0; `vllm/model_executor/models/minicpmo.py` modified +2/-0; `vllm/model_executor/models/minicpmv.py` modified +2/-0
  - tests: `tests/lora/test_minicpmv_tp.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #12553 - [VLM] Merged multi-modal processor for InternVL-based models

- Link: https://github.com/vllm-project/vllm/pull/12553
- Status/date: merged / 2025-02-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `d1ca7df84d9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +1434/-986, 3135 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +24/-26 (50 lines); hunks: -26,7 +26,6; -365,7 +364,11 @@ def get_supported_mm_limits(self) -> Mapping[str, Optional[...; symbols: get_supported_mm_limits, get_mm_max_tokens_per_item, _get_mm_fields_config, get_slices, touching `get_supported_mm_limits, get_mm_max_tokens_per_item, _get_mm_fields_config`; `vllm/model_executor/models/minicpmo.py` modified +13/-15 (28 lines); hunks: -23,7 +23,6; -138,11 +137,15 @@ def get_supported_mm_modalities(self) -> List[str]:; symbols: get_supported_mm_modalities, get_supported_mm_limits, get_mm_max_tokens_per_item, get_default_audio_pool_step, touching `get_supported_mm_modalities, get_supported_mm_limits, get_mm_max_tokens_per_item`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +24/-26 (50 lines); hunks: -26,7 +26,6; -365,7 +364,11 @@ def get_supported_mm_limits(self) -> Mapping[str, Optional[...; symbols: get_supported_mm_limits, get_mm_max_tokens_per_item, _get_mm_fields_config, get_slices
  - `vllm/model_executor/models/minicpmo.py` modified +13/-15 (28 lines); hunks: -23,7 +23,6; -138,11 +137,15 @@ def get_supported_mm_modalities(self) -> List[str]:; symbols: get_supported_mm_modalities, get_supported_mm_limits, get_mm_max_tokens_per_item, get_default_audio_pool_step
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -26,7 +26,6 @@
-from itertools import accumulate
@@ -365,7 +364,11 @@ def get_supported_mm_limits(self) -> Mapping[str, Optional[int]]:
-    def get_mm_max_tokens_per_item(self, seq_len: int) -> Mapping[str, int]:
+    def get_mm_max_tokens_per_item(
+        self,
+        seq_len: int,
diff -- vllm/model_executor/models/minicpmo.py
@@ -23,7 +23,6 @@
-from itertools import accumulate
@@ -138,11 +137,15 @@ def get_supported_mm_modalities(self) -> List[str]:
-    def get_mm_max_tokens_per_item(self, seq_len: int) -> Mapping[str, int]:
+    def get_mm_max_tokens_per_item(
+        self,
+        seq_len: int,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +24/-26; `vllm/model_executor/models/minicpmo.py` modified +13/-15
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12634 - [Model][Quant] Fix GLM, Fix fused module mappings for quantization

- Link: https://github.com/vllm-project/vllm/pull/12634
- Status/date: merged / 2025-02-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `7ff7a638b66f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +195/-151, 703 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +11/-3 (14 lines); hunks: -1473,6 +1473,7 @@ class MiniCPMV(MiniCPMVBaseModel, SupportsMultiModal, Supp...; -1489,8 +1490,15 @@ def __new__(cls, *, vllm_config: VllmConfig, prefix: str...; symbols: MiniCPMV, is, __new__, based, touching `MiniCPMV, is, __new__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +11/-3 (14 lines); hunks: -1473,6 +1473,7 @@ class MiniCPMV(MiniCPMVBaseModel, SupportsMultiModal, Supp...; -1489,8 +1490,15 @@ def __new__(cls, *, vllm_config: VllmConfig, prefix: str...; symbols: MiniCPMV, is, __new__, based
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1473,6 +1473,7 @@ class MiniCPMV(MiniCPMVBaseModel, SupportsMultiModal, SupportsLoRA):
+    # These will be updated when an instance class is selected
@@ -1489,8 +1490,15 @@ def __new__(cls, *, vllm_config: VllmConfig, prefix: str = ""):
-        instance_class = _SUPPORT_VERSION.get(version)
-        if instance_class is None:
+        instance_cls = _SUPPORT_VERSION.get(version)
+        if instance_cls is None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +11/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13215 - [VLM] Keep track of whether prompt replacements have been applied

- Link: https://github.com/vllm-project/vllm/pull/13215
- Status/date: merged / 2025-02-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `4da1f667e95e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +373/-329, 1129 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +99/-122 (221 lines); hunks: -35,6 +35,7; -51,9 +52,10; symbols: MiniCPMVImageEmbeddingInputs, MiniCPMVEmbeddingItems, __init__, get_processor_data, touching `MiniCPMVImageEmbeddingInputs, MiniCPMVEmbeddingItems, __init__`; `vllm/model_executor/models/minicpmo.py` modified +51/-39 (90 lines); hunks: -27,8 +27,8; -37,23 +37,21; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, MiniCPMOAudioEmbeddingItems, _minicpmo_field_config, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, MiniCPMOAudioEmbeddingItems`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +99/-122 (221 lines); hunks: -35,6 +35,7; -51,9 +52,10; symbols: MiniCPMVImageEmbeddingInputs, MiniCPMVEmbeddingItems, __init__, get_processor_data
  - `vllm/model_executor/models/minicpmo.py` modified +51/-39 (90 lines); hunks: -27,8 +27,8; -37,23 +37,21; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, MiniCPMOAudioEmbeddingItems, _minicpmo_field_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -35,6 +35,7 @@
+from typing_extensions import TypeVar
@@ -51,9 +52,10 @@
-from vllm.multimodal.parse import (ImageItem, ImageSize, ModalityData,
-                                   ModalityDataItems, MultiModalDataItems,
-                                   MultiModalDataParser, VideoItem)
+from vllm.multimodal.parse import (DictEmbeddingItems, ImageItem, ImageSize,
diff -- vllm/model_executor/models/minicpmo.py
@@ -27,8 +27,8 @@
-import torch.types
+from transformers import BatchFeature
@@ -37,23 +37,21 @@
-from vllm.multimodal.parse import (ModalityData, ModalityDataItems,
-                                   MultiModalDataItems, MultiModalDataParser,
-                                   VideoItem)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +99/-122; `vllm/model_executor/models/minicpmo.py` modified +51/-39
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13380 - [VLM] Check required fields before initializing field config in `DictEmbeddingItems`

- Link: https://github.com/vllm-project/vllm/pull/13380
- Status/date: merged / 2025-02-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `7b623fca0bfc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +35/-22, 162 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +12/-6 (18 lines); hunks: -255,13 +255,16 @@ class MiniCPMVImageEmbeddingItems(DictEmbeddingItems):; -274,13 +277,16 @@ class MiniCPMVVideoEmbeddingItems(DictEmbeddingItems):; symbols: MiniCPMVImageEmbeddingItems, __init__, get_image_size, MiniCPMVVideoEmbeddingItems, touching `MiniCPMVImageEmbeddingItems, __init__, get_image_size`; `vllm/model_executor/models/minicpmo.py` modified +8/-5 (13 lines); hunks: -23,8 +23,8; -122,13 +122,16 @@ class MiniCPMOAudioEmbeddingItems(DictEmbeddingItems):; symbols: MiniCPMOAudioEmbeddingItems, __init__, _parse_audio_data, touching `MiniCPMOAudioEmbeddingItems, __init__, _parse_audio_data`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +12/-6 (18 lines); hunks: -255,13 +255,16 @@ class MiniCPMVImageEmbeddingItems(DictEmbeddingItems):; -274,13 +277,16 @@ class MiniCPMVVideoEmbeddingItems(DictEmbeddingItems):; symbols: MiniCPMVImageEmbeddingItems, __init__, get_image_size, MiniCPMVVideoEmbeddingItems
  - `vllm/model_executor/models/minicpmo.py` modified +8/-5 (13 lines); hunks: -23,8 +23,8; -122,13 +122,16 @@ class MiniCPMOAudioEmbeddingItems(DictEmbeddingItems):; symbols: MiniCPMOAudioEmbeddingItems, __init__, _parse_audio_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -255,13 +255,16 @@ class MiniCPMVImageEmbeddingItems(DictEmbeddingItems):
-        fields_config: Mapping[str, MultiModalFieldConfig],
+        fields_factory: Callable[
+            [Mapping[str, torch.Tensor]],
+            Mapping[str, MultiModalFieldConfig],
+        ],
-            fields_config=fields_config,
diff -- vllm/model_executor/models/minicpmo.py
@@ -23,8 +23,8 @@
-from typing import (Any, Dict, Iterable, List, Literal, Mapping, Optional, Set,
-                    Tuple, TypedDict, Union)
+from typing import (Any, Callable, Dict, Iterable, List, Literal, Mapping,
+                    Optional, Set, Tuple, TypedDict, Union)
@@ -122,13 +122,16 @@ class MiniCPMOAudioEmbeddingItems(DictEmbeddingItems):
-        fields_config: Mapping[str, MultiModalFieldConfig],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +12/-6; `vllm/model_executor/models/minicpmo.py` modified +8/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13516 - [VLM][Bugfix] Pass processor kwargs properly on init

- Link: https://github.com/vllm-project/vllm/pull/13516
- Status/date: merged / 2025-02-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `377d10bd1456`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +675/-453, 2191 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-5 (7 lines); hunks: -331,11 +331,8 @@ class MiniCPMVProcessingInfo(BaseProcessingInfo):; symbols: MiniCPMVProcessingInfo, get_hf_config, get_hf_processor, touching `MiniCPMVProcessingInfo, get_hf_config, get_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-5 (7 lines); hunks: -331,11 +331,8 @@ class MiniCPMVProcessingInfo(BaseProcessingInfo):; symbols: MiniCPMVProcessingInfo, get_hf_config, get_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -331,11 +331,8 @@ class MiniCPMVProcessingInfo(BaseProcessingInfo):
-    def get_hf_processor(
-        self,
-        **kwargs: object,
-    ):
-        hf_processor = self.ctx.get_hf_processor()
+    def get_hf_processor(self, **kwargs: object):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13166 - [Misc] Reduce LoRA-related static variable

- Link: https://github.com/vllm-project/vllm/pull/13166
- Status/date: merged / 2025-02-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `105b8ce4c040`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +120/-395, 1006 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-42 (42 lines); hunks: -1228,23 +1228,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -1338,23 +1321,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, __init__, MiniCPMV2_6, MiniCPMV, touching `MiniCPMV2_5, __init__, MiniCPMV2_6`; `vllm/model_executor/models/minicpm3.py` modified +0/-16 (16 lines); hunks: -227,21 +227,5 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):; symbols: MiniCPM3ForCausalLM, _init_model, touching `MiniCPM3ForCausalLM, _init_model`; `vllm/model_executor/models/minicpm.py` modified +0/-8 (8 lines); hunks: -522,14 +522,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: MiniCPMForCausalLM, touching `MiniCPMForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-42 (42 lines); hunks: -1228,23 +1228,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):; -1338,23 +1321,6 @@ class MiniCPMV2_6(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV2_5, __init__, MiniCPMV2_6, MiniCPMV
  - `vllm/model_executor/models/minicpm3.py` modified +0/-16 (16 lines); hunks: -227,21 +227,5 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):; symbols: MiniCPM3ForCausalLM, _init_model
  - `vllm/model_executor/models/minicpm.py` modified +0/-8 (8 lines); hunks: -522,14 +522,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: MiniCPMForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1228,23 +1228,6 @@ class MiniCPMV2_5(MiniCPMVBaseModel, SupportsLoRA):
-    # LoRA specific attributes
-    supported_lora_modules = [
-        # vision encoder
-        "fc1",
-        "fc2",
-        "out_proj",
diff -- vllm/model_executor/models/minicpm3.py
@@ -227,21 +227,5 @@ class MiniCPM3ForCausalLM(MiniCPMForCausalLM):
-    # LoRA specific attributes
-    supported_lora_modules = [
-        "kv_a_proj_with_mqa",
-        "q_a_proj",
-        "q_b_proj",
-        "kv_b_proj",
diff -- vllm/model_executor/models/minicpm.py
@@ -522,14 +522,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-42; `vllm/model_executor/models/minicpm3.py` modified +0/-16; `vllm/model_executor/models/minicpm.py` modified +0/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13658 - [model][refactor] remove cuda hard code in models and layers

- Link: https://github.com/vllm-project/vllm/pull/13658
- Status/date: merged / 2025-02-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `23eca9cf688f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +29/-14, 165 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +7/-3 (10 lines); hunks: -59,6 +59,7; -1184,7 +1185,8 @@ def init_resampler(self,; symbols: init_resampler, get_vision_embedding, touching `init_resampler, get_vision_embedding`; `vllm/model_executor/models/minicpm.py` modified +3/-2 (5 lines); hunks: -51,6 +51,7; -98,13 +99,13 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +7/-3 (10 lines); hunks: -59,6 +59,7; -1184,7 +1185,8 @@ def init_resampler(self,; symbols: init_resampler, get_vision_embedding
  - `vllm/model_executor/models/minicpm.py` modified +3/-2 (5 lines); hunks: -51,6 +51,7; -98,13 +99,13 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -59,6 +59,7 @@
+from vllm.platforms import current_platform
@@ -1184,7 +1185,8 @@ def init_resampler(self,
-        return resampler.to(device="cuda", dtype=torch.get_default_dtype())
+        return resampler.to(device=current_platform.device_type,
+                            dtype=torch.get_default_dtype())
@@ -1266,7 +1268,8 @@ def init_resampler(self,
diff -- vllm/model_executor/models/minicpm.py
@@ -51,6 +51,7 @@
+from vllm.platforms import current_platform
@@ -98,13 +99,13 @@ def __init__(
-                        device="cuda",
+                        device=current_platform.device_type,
-                        device="cuda",
+                        device=current_platform.device_type,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +7/-3; `vllm/model_executor/models/minicpm.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13555 - Remove unused kwargs from model definitions

- Link: https://github.com/vllm-project/vllm/pull/13555
- Status/date: merged / 2025-02-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `cdc1fa12eb1b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 104 files, +436/-1654, 7114 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +5/-19 (24 lines); hunks: -23,13 +23,13; -256,16 +256,14 @@ def forward(; symbols: forward, touching `forward`; `vllm/model_executor/models/minicpm3.py` modified +2/-4 (6 lines); hunks: -29,7 +29,7; -129,8 +129,6 @@ def forward(; symbols: forward, touching `forward`; `vllm/model_executor/models/minicpmo.py` modified +0/-5 (5 lines); hunks: -33,7 +33,6; -792,8 +791,6 @@ def forward(; symbols: forward, touching `forward`; `vllm/model_executor/models/minicpmv.py` modified +0/-5 (5 lines); hunks: -37,7 +37,6; -1029,8 +1028,6 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +5/-19 (24 lines); hunks: -23,13 +23,13; -256,16 +256,14 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/minicpm3.py` modified +2/-4 (6 lines); hunks: -29,7 +29,7; -129,8 +129,6 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/minicpmo.py` modified +0/-5 (5 lines); hunks: -33,7 +33,6; -792,8 +791,6 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/minicpmv.py` modified +0/-5 (5 lines); hunks: -37,7 +37,6; -1029,8 +1028,6 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -23,13 +23,13 @@
-from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union
+from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union
-from vllm.attention import Attention, AttentionMetadata
+from vllm.attention import Attention
@@ -256,16 +256,14 @@ def forward(
-        kv_cache: torch.Tensor,
diff -- vllm/model_executor/models/minicpm3.py
@@ -29,7 +29,7 @@
-from vllm.attention import Attention, AttentionMetadata
+from vllm.attention import Attention
@@ -129,8 +129,6 @@ def forward(
-        kv_cache: torch.Tensor,
-        attn_metadata: AttentionMetadata,
@@ -170,7 +168,7 @@ def forward(
diff -- vllm/model_executor/models/minicpmo.py
@@ -33,7 +33,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +5/-19; `vllm/model_executor/models/minicpm3.py` modified +2/-4; `vllm/model_executor/models/minicpmo.py` modified +0/-5; `vllm/model_executor/models/minicpmv.py` modified +0/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13771 - [Misc] set single whitespace between log sentences

- Link: https://github.com/vllm-project/vllm/pull/13771
- Status/date: merged / 2025-02-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `51010a1807e1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +54/-54, 432 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -673,7 +673,7 @@ def check_mm_inputs(self, inputs: Dict[str, object],; symbols: check_mm_inputs, touching `check_mm_inputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -673,7 +673,7 @@ def check_mm_inputs(self, inputs: Dict[str, object],; symbols: check_mm_inputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -673,7 +673,7 @@ def check_mm_inputs(self, inputs: Dict[str, object],
-                                 "But prompt requires.")
+                                 " But prompt requires.")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13968 - [Bugfix] Fix qwen2.5-vl overflow issue

- Link: https://github.com/vllm-project/vllm/pull/13968
- Status/date: merged / 2025-02-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `78648758794e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +22/-15, 83 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +3/-8 (11 lines); hunks: -47,7 +47,7; -469,13 +469,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +3/-8 (11 lines); hunks: -47,7 +47,7; -469,13 +469,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -47,7 +47,7 @@
-from .utils import AutoWeightsLoader, maybe_prefix
+from .utils import AutoWeightsLoader, cast_overflow_tensors, maybe_prefix
@@ -469,13 +469,8 @@ def forward(
-        if hidden_states.dtype == torch.float16 and (
-                torch.isinf(hidden_states).any()
-                or torch.isnan(hidden_states).any()):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +3/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13964 - [VLM] Generalized prompt updates for multi-modal processor

- Link: https://github.com/vllm-project/vllm/pull/13964
- Status/date: merged / 2025-02-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `f1579b229de7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +635/-492, 2614 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +6/-5 (11 lines); hunks: -25,9 +25,10; -732,18 +733,18 @@ def _call_hf_processor(; symbols: _call_hf_processor, _hf_processor_applies_repl, _hf_processor_applies_updates, _get_prompt_replacements, touching `_call_hf_processor, _hf_processor_applies_repl, _hf_processor_applies_updates`; `vllm/model_executor/models/minicpmo.py` modified +5/-4 (9 lines); hunks: -22,9 +22,10; -356,10 +357,10 @@ def get_prompt_texts_by_modality(self, inputs: Dict[str, o...; symbols: get_prompt_texts_by_modality, _get_prompt_replacements, _get_prompt_updates, touching `get_prompt_texts_by_modality, _get_prompt_replacements, _get_prompt_updates`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +6/-5 (11 lines); hunks: -25,9 +25,10; -732,18 +733,18 @@ def _call_hf_processor(; symbols: _call_hf_processor, _hf_processor_applies_repl, _hf_processor_applies_updates, _get_prompt_replacements
  - `vllm/model_executor/models/minicpmo.py` modified +5/-4 (9 lines); hunks: -22,9 +22,10; -356,10 +357,10 @@ def get_prompt_texts_by_modality(self, inputs: Dict[str, o...; symbols: get_prompt_texts_by_modality, _get_prompt_replacements, _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -25,9 +25,10 @@
+from collections.abc import Iterable, Mapping, Sequence
-from typing import (Any, Callable, Dict, Iterable, List, Literal, Mapping,
-                    Optional, Set, Tuple, TypedDict, Union)
+from typing import (Any, Callable, Dict, List, Literal, Optional, Set, Tuple,
+                    TypedDict, Union)
@@ -732,18 +733,18 @@ def _call_hf_processor(
diff -- vllm/model_executor/models/minicpmo.py
@@ -22,9 +22,10 @@
+from collections.abc import Iterable, Mapping, Sequence
-from typing import (Any, Callable, Dict, Iterable, List, Literal, Mapping,
-                    Optional, Set, Tuple, TypedDict, Union)
+from typing import (Any, Callable, Dict, List, Literal, Optional, Set, Tuple,
+                    TypedDict, Union)
@@ -356,10 +357,10 @@ def get_prompt_texts_by_modality(self, inputs: Dict[str, object],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +6/-5; `vllm/model_executor/models/minicpmo.py` modified +5/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13959 - [V1]`SupportsV0Only` protocol for model definitions

- Link: https://github.com/vllm-project/vllm/pull/13959
- Status/date: merged / 2025-02-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `6c85da3a1859`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +93/-32, 386 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +4/-2 (6 lines); hunks: -62,7 +62,8; -803,7 +804,8 @@ def apply(; symbols: apply, MiniCPMVBaseModel, of, touching `apply, MiniCPMVBaseModel, of`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +4/-2 (6 lines); hunks: -62,7 +62,8; -803,7 +804,8 @@ def apply(; symbols: apply, MiniCPMVBaseModel, of
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -62,7 +62,8 @@
-from .interfaces import SupportsLoRA, SupportsMultiModal, SupportsPP
+from .interfaces import (SupportsLoRA, SupportsMultiModal, SupportsPP,
+                         SupportsV0Only)
@@ -803,7 +804,8 @@ def apply(
-class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, SupportsPP):
+class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, SupportsPP,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13971 - Update deprecated Python 3.8 typing

- Link: https://github.com/vllm-project/vllm/pull/13971
- Status/date: merged / 2025-03-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `cf069aa8aa38`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 300 files, +2294/-2347, 16421 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +2/-4 (6 lines); hunks: -1,7 +1,5; -27,7 +25,7; symbols: do_sample, touching `do_sample`; `vllm/entrypoints/llm.py` modified +105/-105 (210 lines); hunks: -2,9 +2,9; -177,11 +177,11 @@ def __init__(; symbols: __init__, get_engine_class, generate, touching `__init__, get_engine_class, generate`; `vllm/entrypoints/openai/protocol.py` modified +64/-64 (128 lines); hunks: -5,13 +5,13; -47,7 +47,7 @@ class OpenAIBaseModel(BaseModel):; symbols: OpenAIBaseModel, field, ModelCard, ModelList, touching `OpenAIBaseModel, field, ModelCard`; `vllm/entrypoints/chat_utils.py` modified +25/-24 (49 lines); hunks: -5,10 +5,11; -117,7 +118,7 @@ class CustomChatCompletionMessageParam(TypedDict, total=False):; symbols: CustomChatCompletionMessageParam, ConversationMessage, __init__, _add_placeholder, touching `CustomChatCompletionMessageParam, ConversationMessage, __init__`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +2/-4 (6 lines); hunks: -1,7 +1,5; -27,7 +25,7; symbols: do_sample
  - `vllm/entrypoints/llm.py` modified +105/-105 (210 lines); hunks: -2,9 +2,9; -177,11 +177,11 @@ def __init__(; symbols: __init__, get_engine_class, generate
  - `vllm/entrypoints/openai/protocol.py` modified +64/-64 (128 lines); hunks: -5,13 +5,13; -47,7 +47,7 @@ class OpenAIBaseModel(BaseModel):; symbols: OpenAIBaseModel, field, ModelCard, ModelList
  - `vllm/entrypoints/chat_utils.py` modified +25/-24 (49 lines); hunks: -5,10 +5,11; -117,7 +118,7 @@ class CustomChatCompletionMessageParam(TypedDict, total=False):; symbols: CustomChatCompletionMessageParam, ConversationMessage, __init__, _add_placeholder
  - `vllm/entrypoints/openai/serving_score.py` modified +25/-24 (49 lines); hunks: -1,7 +1,8; -48,20 +49,20 @@ def __init__(; symbols: __init__, _embedding_score
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -1,7 +1,5 @@
-from typing import List
@@ -27,7 +25,7 @@
-def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) -> List[str]:
+def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) -> list[str]:
@@ -48,7 +46,7 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) -> List[str]:
-    generated_texts: List[str] = []
diff -- vllm/entrypoints/llm.py
@@ -2,9 +2,9 @@
+from collections.abc import Sequence
-from typing import (Any, Callable, ClassVar, Dict, List, Optional, Sequence,
-                    Tuple, Type, Union, cast, overload)
+from typing import Any, Callable, ClassVar, Optional, Union, cast, overload
@@ -177,11 +177,11 @@ def __init__(
-        mm_processor_kwargs: Optional[Dict[str, Any]] = None,
diff -- vllm/entrypoints/openai/protocol.py
@@ -5,13 +5,13 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +2/-4
  - runtime: `vllm/entrypoints/llm.py` modified +105/-105; `vllm/entrypoints/openai/protocol.py` modified +64/-64; `vllm/entrypoints/chat_utils.py` modified +25/-24; `vllm/entrypoints/openai/serving_score.py` modified +25/-24; `vllm/entrypoints/openai/serving_engine.py` modified +21/-22; `vllm/entrypoints/openai/serving_completion.py` modified +16/-16
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #13240 - Clean up unused padding_idx variables across many model definitions

- Link: https://github.com/vllm-project/vllm/pull/13240
- Status/date: merged / 2025-03-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `4f5b059f146a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1/-35, 255 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +0/-1 (1 lines); hunks: -365,7 +365,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +0/-1 (1 lines); hunks: -365,7 +365,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -365,7 +365,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.padding_idx = config.pad_token_id
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14256 - [Misc][V1] Avoid using `envs.VLLM_USE_V1` in mm processing

- Link: https://github.com/vllm-project/vllm/pull/14256
- Status/date: merged / 2025-03-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `ec79b67c77d5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +38/-8, 235 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +3/-1 (4 lines); hunks: -780,6 +780,7 @@ def apply(; -791,7 +792,8 @@ def apply(; symbols: apply, touching `apply`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +3/-1 (4 lines); hunks: -780,6 +780,7 @@ def apply(; -791,7 +792,8 @@ def apply(; symbols: apply
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -780,6 +780,7 @@ def apply(
+        return_mm_hashes: bool = False,
@@ -791,7 +792,8 @@ def apply(
-        result = super().apply(prompt, mm_data, hf_processor_mm_kwargs)
+        result = super().apply(prompt, mm_data, hf_processor_mm_kwargs,
+                               return_mm_hashes)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14417 - [Bugfix] Clean up multi-modal processors

- Link: https://github.com/vllm-project/vllm/pull/14417
- Status/date: merged / 2025-03-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `05fb6718f0d8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +79/-76, 303 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +3/-3 (6 lines); hunks: -201,9 +201,9 @@ def get_audio_len_by_num_chunks(self, num_chunks: int) -> int:; symbols: get_audio_len_by_num_chunks, get_num_frames_with_most_features, touching `get_audio_len_by_num_chunks, get_num_frames_with_most_features`; `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -446,8 +446,8 @@ def get_max_video_frames(self, max_tokens: int) -> int:; symbols: get_max_video_frames, get_num_frames_with_most_features, touching `get_max_video_frames, get_num_frames_with_most_features`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +3/-3 (6 lines); hunks: -201,9 +201,9 @@ def get_audio_len_by_num_chunks(self, num_chunks: int) -> int:; symbols: get_audio_len_by_num_chunks, get_num_frames_with_most_features
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -446,8 +446,8 @@ def get_max_video_frames(self, max_tokens: int) -> int:; symbols: get_max_video_frames, get_num_frames_with_most_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -201,9 +201,9 @@ def get_audio_len_by_num_chunks(self, num_chunks: int) -> int:
-        max_images = mm_config.limit_per_prompt.get("image", 1)
-        max_videos = mm_config.limit_per_prompt.get("video", 1)
-        max_audios = mm_config.limit_per_prompt.get("audio", 1)
+        max_images = mm_config.get_limit_per_prompt("image")
+        max_videos = mm_config.get_limit_per_prompt("video")
+        max_audios = mm_config.get_limit_per_prompt("audio")
diff -- vllm/model_executor/models/minicpmv.py
@@ -446,8 +446,8 @@ def get_max_video_frames(self, max_tokens: int) -> int:
-        max_images = mm_config.limit_per_prompt.get("image", 1)
-        max_videos = mm_config.limit_per_prompt.get("video", 1)
+        max_images = mm_config.get_limit_per_prompt("image")
+        max_videos = mm_config.get_limit_per_prompt("video")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +3/-3; `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14806 - [VLM] Various cleanup and fixes

- Link: https://github.com/vllm-project/vllm/pull/14806
- Status/date: merged / 2025-03-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `ab93f1360fb7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +283/-273, 1033 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +74/-46 (120 lines); hunks: -24,7 +24,6; -51,13 +50,16; symbols: repack_processor_outputs, process_images, touching `repack_processor_outputs, process_images`; `vllm/model_executor/models/minicpmo.py` modified +46/-38 (84 lines); hunks: -23,7 +23,6; -36,11 +35,12; symbols: get_special_tokens, process_audios, get_placeholder_match_pattern, get_placeholder_split_pattern, touching `get_special_tokens, process_audios, get_placeholder_match_pattern`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +74/-46 (120 lines); hunks: -24,7 +24,6; -51,13 +50,16; symbols: repack_processor_outputs, process_images
  - `vllm/model_executor/models/minicpmo.py` modified +46/-38 (84 lines); hunks: -23,7 +23,6; -36,11 +35,12; symbols: get_special_tokens, process_audios, get_placeholder_match_pattern, get_placeholder_split_pattern
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -24,7 +24,6 @@
-from collections import Counter
@@ -51,13 +50,16 @@
-                                    MultiModalInputs, PlaceholderRange)
-from vllm.multimodal.parse import (DictEmbeddingItems, ImageItem, ImageSize,
+                                    MultiModalInputs, NestedTensors,
+                                    PlaceholderRange)
diff -- vllm/model_executor/models/minicpmo.py
@@ -23,7 +23,6 @@
-from functools import partial
@@ -36,11 +35,12 @@
-from vllm.multimodal.inputs import MultiModalFieldConfig
-from vllm.multimodal.parse import (AudioItem, DictEmbeddingItems, ModalityData,
+from vllm.multimodal.inputs import MultiModalFieldConfig, NestedTensors
+from vllm.multimodal.parse import (AudioItem, AudioProcessorItems,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +74/-46; `vllm/model_executor/models/minicpmo.py` modified +46/-38
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14810 - [Bugfix][ROCm] running new process using spawn method for rocm in tests.

- Link: https://github.com/vllm-project/vllm/pull/14810
- Status/date: merged / 2025-03-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `2bb0e1a7994d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +174/-99, 921 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +5/-4 (9 lines); hunks: -3,11 +3,12; -57,7 +58,7 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; symbols: do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, touching `do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +5/-4 (9 lines); hunks: -3,11 +3,12; -57,7 +58,7 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; symbols: do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -3,11 +3,12 @@
-from tests.utils import fork_new_process_for_each_test
+from ..utils import create_new_process_for_each_test
@@ -57,7 +58,7 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) -> list[str]:
-@fork_new_process_for_each_test
+@create_new_process_for_each_test()
@@ -80,7 +81,7 @@ def test_minicpmv_lora(minicpmv_lora_files):
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +5/-4
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15337 - [Misc] Clean up MiniCPM-V/O code

- Link: https://github.com/vllm-project/vllm/pull/15337
- Status/date: merged / 2025-03-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `a9e879b3167b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +531/-661, 1668 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +288/-399 (687 lines); hunks: -24,6 +24,7; -63,11 +64,12; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, get_version_by_config, _minicpmv_field_config, touching `MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, get_version_by_config`; `vllm/model_executor/models/minicpmo.py` modified +149/-191 (340 lines); hunks: -23,7 +23,7; -43,32 +43,34; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +288/-399 (687 lines); hunks: -24,6 +24,7; -63,11 +64,12; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, get_version_by_config, _minicpmv_field_config
  - `vllm/model_executor/models/minicpmo.py` modified +149/-191 (340 lines); hunks: -23,7 +23,7; -43,32 +43,34; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -24,6 +24,7 @@
+from collections import defaultdict
@@ -63,11 +64,12 @@
+from vllm.utils import flatten_2d_lists
-from .utils import AutoWeightsLoader, maybe_prefix
+from .utils import AutoWeightsLoader, flatten_bn, maybe_prefix
@@ -76,7 +78,7 @@
diff -- vllm/model_executor/models/minicpmo.py
@@ -23,7 +23,7 @@
-from typing import (Any, Callable, Dict, List, Literal, Optional, Set, Tuple,
+from typing import (Any, Callable, Dict, Literal, Optional, Set, Tuple,
@@ -43,32 +43,34 @@
+from vllm.utils import flatten_2d_lists
-from .utils import AutoWeightsLoader, cast_overflow_tensors, maybe_prefix
+from .utils import (AutoWeightsLoader, cast_overflow_tensors, flatten_bn,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +288/-399; `vllm/model_executor/models/minicpmo.py` modified +149/-191
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15487 - [Model] MiniCPM-V/O supports V1

- Link: https://github.com/vllm-project/vllm/pull/15487
- Status/date: merged / 2025-03-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `ac5bc615b0ad`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +577/-598, 1624 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +343/-361 (704 lines); hunks: -23,17 +23,15; -50,9 +48,7; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, get_version_by_config, _minicpmv_field_config, touching `MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, get_version_by_config`; `vllm/model_executor/models/minicpmo.py` modified +214/-211 (425 lines); hunks: -23,8 +23,8; -42,60 +42,62; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, MiniCPMOProcessingInfo, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +343/-361 (704 lines); hunks: -23,17 +23,15; -50,9 +48,7; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, get_version_by_config, _minicpmv_field_config
  - `vllm/model_executor/models/minicpmo.py` modified +214/-211 (425 lines); hunks: -23,8 +23,8; -42,60 +42,62; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, MiniCPMOProcessingInfo
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -23,17 +23,15 @@
-import re
-from typing import (Any, Callable, Dict, List, Literal, Optional, Set, Tuple,
-                    TypedDict, Union)
+from typing import (Any, Callable, Literal, Optional, Set, Tuple, TypedDict,
+                    Union)
-from PIL import Image
diff -- vllm/model_executor/models/minicpmo.py
@@ -23,8 +23,8 @@
-from typing import (Any, Callable, Dict, Literal, Optional, Set, Tuple,
-                    TypedDict, Union)
+from typing import (Any, Callable, Literal, Optional, Set, Tuple, TypedDict,
+                    Union)
@@ -42,60 +42,62 @@
-from vllm.sequence import IntermediateTensors
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +343/-361; `vllm/model_executor/models/minicpmo.py` modified +214/-211
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15703 - [V1] Override `mm_counts` for dummy data creation

- Link: https://github.com/vllm-project/vllm/pull/15703
- Status/date: merged / 2025-03-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `803d5c35f3e8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +114/-93, 466 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +24/-12 (36 lines); hunks: -69,6 +69,9; -369,7 +372,8 @@ def get_mm_max_tokens_per_item(; symbols: MiniCPMVImagePixelInputs, get_mm_max_tokens_per_item, get_max_video_frame_tokens, get_max_video_tokens, touching `MiniCPMVImagePixelInputs, get_mm_max_tokens_per_item, get_max_video_frame_tokens`; `vllm/model_executor/models/minicpmo.py` modified +15/-11 (26 lines); hunks: -43,7 +43,8; -203,30 +204,33 @@ def get_max_audio_chunks_with_most_features(self) -> int:; symbols: get_max_audio_chunks_with_most_features, get_max_audio_tokens, get_audio_len_by_num_chunks, get_num_frames_with_most_features, touching `get_max_audio_chunks_with_most_features, get_max_audio_tokens, get_audio_len_by_num_chunks`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +24/-12 (36 lines); hunks: -69,6 +69,9; -369,7 +372,8 @@ def get_mm_max_tokens_per_item(; symbols: MiniCPMVImagePixelInputs, get_mm_max_tokens_per_item, get_max_video_frame_tokens, get_max_video_tokens
  - `vllm/model_executor/models/minicpmo.py` modified +15/-11 (26 lines); hunks: -43,7 +43,8; -203,30 +204,33 @@ def get_max_audio_chunks_with_most_features(self) -> int:; symbols: get_max_audio_chunks_with_most_features, get_max_audio_tokens, get_audio_len_by_num_chunks, get_num_frames_with_most_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -69,6 +69,9 @@
+# For profile run
+_MAX_FRAMES_PER_VIDEO = 16
@@ -369,7 +372,8 @@ def get_mm_max_tokens_per_item(
-            mm_max_tokens["video"] = self.get_max_video_tokens(seq_len)
+            mm_max_tokens["video"] = self.get_max_video_tokens(
+                seq_len, mm_counts)
diff -- vllm/model_executor/models/minicpmo.py
@@ -43,7 +43,8 @@
-from .minicpmv import (MiniCPMV2_6, MiniCPMVDummyInputsBuilder,
+from .minicpmv import (_MAX_FRAMES_PER_VIDEO, MiniCPMV2_6,
+                       MiniCPMVDummyInputsBuilder,
@@ -203,30 +204,33 @@ def get_max_audio_chunks_with_most_features(self) -> int:
-        return self.get_max_audio_tokens_per_chunk(
-        ) * self.get_max_audio_chunks_with_most_features()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +24/-12; `vllm/model_executor/models/minicpmo.py` modified +15/-11
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15816 - [Bugfix] Check dimensions of multimodal embeddings in V1

- Link: https://github.com/vllm-project/vllm/pull/15816
- Status/date: merged / 2025-03-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `09e974d483ab`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +98/-37, 348 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +5/-2 (7 lines); hunks: -919,8 +919,11 @@ def _process_vision_input(; symbols: _process_vision_input, _process_multimodal_inputs, touching `_process_vision_input, _process_multimodal_inputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +5/-2 (7 lines); hunks: -919,8 +919,11 @@ def _process_vision_input(; symbols: _process_vision_input, _process_multimodal_inputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -919,8 +919,11 @@ def _process_vision_input(
-        # Reconstruct the batch dimension
-        return image_features_flat.split(image_input["num_slices"].tolist())
+        num_slices = image_input["num_slices"]
+        return [
+            e.flatten(0, 1)
+            for e in image_features_flat.split(num_slices.tolist())
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +5/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15867 - [CI/Build] Clean up LoRA tests

- Link: https://github.com/vllm-project/vllm/pull/15867
- Status/date: merged / 2025-04-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `dfa82e2a3da0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +27/-200, 310 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +4/-0 (4 lines); hunks: -78,6 +78,8 @@ def test_minicpmv_lora(minicpmv_lora_files):; -99,6 +101,8 @@ def test_minicpmv_tp4_wo_fully_sharded_loras(minicpmv_lora_fi...; symbols: test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, touching `test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +4/-0 (4 lines); hunks: -78,6 +78,8 @@ def test_minicpmv_lora(minicpmv_lora_files):; -99,6 +101,8 @@ def test_minicpmv_tp4_wo_fully_sharded_loras(minicpmv_lora_fi...; symbols: test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -78,6 +78,8 @@ def test_minicpmv_lora(minicpmv_lora_files):
+@pytest.mark.skipif(current_platform.is_cuda_alike(),
+                    reason="Skipping to avoid redundant model tests")
@@ -99,6 +101,8 @@ def test_minicpmv_tp4_wo_fully_sharded_loras(minicpmv_lora_files):
+@pytest.mark.skipif(current_platform.is_cuda_alike(),
+                    reason="Skipping to avoid redundant model tests")
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15920 - [CI/Build] Further clean up LoRA tests

- Link: https://github.com/vllm-project/vllm/pull/15920
- Status/date: merged / 2025-04-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `4203926f10f5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +9/-46, 130 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +0/-1 (1 lines); hunks: -58,7 +58,6 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; symbols: do_sample, test_minicpmv_lora, touching `do_sample, test_minicpmv_lora`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +0/-1 (1 lines); hunks: -58,7 +58,6 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; symbols: do_sample, test_minicpmv_lora
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -58,7 +58,6 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) -> list[str]:
-@create_new_process_for_each_test()
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +0/-1
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15712 - [V1] Scatter and gather placeholders in the model runner

- Link: https://github.com/vllm-project/vllm/pull/15712
- Status/date: merged / 2025-04-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `f5722a505222`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +497/-943, 3125 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +41/-101 (142 lines); hunks: -56,7 +56,7; -67,7 +67,6; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config, get_slice_image_placeholder, touching `MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config`; `vllm/model_executor/models/minicpmo.py` modified +9/-65 (74 lines); hunks: -40,7 +40,8; -50,7 +51,6; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, get_max_audio_tokens_per_chunk, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +41/-101 (142 lines); hunks: -56,7 +56,7; -67,7 +67,6; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config, get_slice_image_placeholder
  - `vllm/model_executor/models/minicpmo.py` modified +9/-65 (74 lines); hunks: -40,7 +40,8; -50,7 +51,6; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, get_max_audio_tokens_per_chunk
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -56,7 +56,7 @@
-                                        PromptUpdate)
+                                        PromptUpdate, PromptUpdateDetails)
@@ -67,7 +67,6 @@
-from .vision import scatter_patch_features, select_patch_features
@@ -90,14 +89,6 @@ class MiniCPMVImagePixelInputs(TypedDict):
-    embed_is_patch: Union[torch.Tensor, list[torch.Tensor]]
diff -- vllm/model_executor/models/minicpmo.py
@@ -40,7 +40,8 @@
-from vllm.multimodal.processing import PromptReplacement, PromptUpdate
+from vllm.multimodal.processing import (PromptReplacement, PromptUpdate,
+                                        PromptUpdateDetails)
@@ -50,7 +51,6 @@
-from .vision import scatter_patch_features
@@ -73,14 +73,6 @@ class MiniCPMOAudioFeatureInputs(TypedDict):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +41/-101; `vllm/model_executor/models/minicpmo.py` modified +9/-65
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16075 - Revert "[V1] Scatter and gather placeholders in the model runner"

- Link: https://github.com/vllm-project/vllm/pull/16075
- Status/date: merged / 2025-04-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `af51d80fa14c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +943/-497, 3125 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +101/-41 (142 lines); hunks: -56,7 +56,7; -67,6 +67,7; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config, get_slice_image_placeholder, touching `MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config`; `vllm/model_executor/models/minicpmo.py` modified +65/-9 (74 lines); hunks: -40,8 +40,7; -51,6 +50,7; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, get_max_audio_tokens_per_chunk, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +101/-41 (142 lines); hunks: -56,7 +56,7; -67,6 +67,7; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config, get_slice_image_placeholder
  - `vllm/model_executor/models/minicpmo.py` modified +65/-9 (74 lines); hunks: -40,8 +40,7; -51,6 +50,7; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, get_max_audio_tokens_per_chunk
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -56,7 +56,7 @@
-                                        PromptUpdate, PromptUpdateDetails)
+                                        PromptUpdate)
@@ -67,6 +67,7 @@
+from .vision import scatter_patch_features, select_patch_features
@@ -89,6 +90,14 @@ class MiniCPMVImagePixelInputs(TypedDict):
+    embed_is_patch: Union[torch.Tensor, list[torch.Tensor]]
diff -- vllm/model_executor/models/minicpmo.py
@@ -40,8 +40,7 @@
-from vllm.multimodal.processing import (PromptReplacement, PromptUpdate,
-                                        PromptUpdateDetails)
+from vllm.multimodal.processing import PromptReplacement, PromptUpdate
@@ -51,6 +50,7 @@
+from .vision import scatter_patch_features
@@ -73,6 +73,14 @@ class MiniCPMOAudioFeatureInputs(TypedDict):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +101/-41; `vllm/model_executor/models/minicpmo.py` modified +65/-9
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16076 - [V1] Scatter and gather placeholders in the model runner

- Link: https://github.com/vllm-project/vllm/pull/16076
- Status/date: merged / 2025-04-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `f2ebb6f541ab`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +522/-1021, 3321 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +41/-101 (142 lines); hunks: -56,7 +56,7; -67,7 +67,6; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config, get_slice_image_placeholder, touching `MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config`; `vllm/model_executor/models/minicpmo.py` modified +9/-65 (74 lines); hunks: -40,7 +40,8; -50,7 +51,6; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, get_max_audio_tokens_per_chunk, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +41/-101 (142 lines); hunks: -56,7 +56,7; -67,7 +67,6; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _minicpmv_field_config, get_slice_image_placeholder
  - `vllm/model_executor/models/minicpmo.py` modified +9/-65 (74 lines); hunks: -40,7 +40,8; -50,7 +51,6; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, get_max_audio_tokens_per_chunk
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -56,7 +56,7 @@
-                                        PromptUpdate)
+                                        PromptUpdate, PromptUpdateDetails)
@@ -67,7 +67,6 @@
-from .vision import scatter_patch_features, select_patch_features
@@ -90,14 +89,6 @@ class MiniCPMVImagePixelInputs(TypedDict):
-    embed_is_patch: Union[torch.Tensor, list[torch.Tensor]]
diff -- vllm/model_executor/models/minicpmo.py
@@ -40,7 +40,8 @@
-from vllm.multimodal.processing import PromptReplacement, PromptUpdate
+from vllm.multimodal.processing import (PromptReplacement, PromptUpdate,
+                                        PromptUpdateDetails)
@@ -50,7 +51,6 @@
-from .vision import scatter_patch_features
@@ -73,14 +73,6 @@ class MiniCPMOAudioFeatureInputs(TypedDict):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +41/-101; `vllm/model_executor/models/minicpmo.py` modified +9/-65
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16007 - [Model] Add `SupportsMultiModal.get_language_model` interface

- Link: https://github.com/vllm-project/vllm/pull/16007
- Status/date: merged / 2025-04-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `d55244df3196`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +116/-0, 344 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +3/-0 (3 lines); hunks: -892,6 +892,9 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs, get_language_model, get_multimodal_embeddings, touching `_process_multimodal_inputs, get_language_model, get_multimodal_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +3/-0 (3 lines); hunks: -892,6 +892,9 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs, get_language_model, get_multimodal_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -892,6 +892,9 @@ def _process_multimodal_inputs(self, modalities: dict):
+    def get_language_model(self) -> torch.nn.Module:
+        return self.llm
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16408 - [VLM] Remove `BaseProcessingInfo.get_mm_max_tokens_per_item`

- Link: https://github.com/vllm-project/vllm/pull/16408
- Status/date: merged / 2025-04-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `83b824c8b4ee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 39 files, +104/-677, 1277 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-12 (12 lines); hunks: -346,18 +346,6 @@ def get_supported_mm_limits(self) -> Mapping[str, Optional[...; symbols: get_supported_mm_limits, get_mm_max_tokens_per_item, get_slice_image_placeholder, touching `get_supported_mm_limits, get_mm_max_tokens_per_item, get_slice_image_placeholder`; `vllm/model_executor/models/minicpmo.py` modified +0/-11 (11 lines); hunks: -142,17 +142,6 @@ class MiniCPMOProcessingInfo(MiniCPMVProcessingInfo):; symbols: MiniCPMOProcessingInfo, get_supported_mm_limits, get_mm_max_tokens_per_item, get_audio_placeholder, touching `MiniCPMOProcessingInfo, get_supported_mm_limits, get_mm_max_tokens_per_item`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-12 (12 lines); hunks: -346,18 +346,6 @@ def get_supported_mm_limits(self) -> Mapping[str, Optional[...; symbols: get_supported_mm_limits, get_mm_max_tokens_per_item, get_slice_image_placeholder
  - `vllm/model_executor/models/minicpmo.py` modified +0/-11 (11 lines); hunks: -142,17 +142,6 @@ class MiniCPMOProcessingInfo(MiniCPMVProcessingInfo):; symbols: MiniCPMOProcessingInfo, get_supported_mm_limits, get_mm_max_tokens_per_item, get_audio_placeholder
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -346,18 +346,6 @@ def get_supported_mm_limits(self) -> Mapping[str, Optional[int]]:
-    def get_mm_max_tokens_per_item(
-        self,
-        seq_len: int,
-        mm_counts: Mapping[str, int],
-    ) -> Mapping[str, int]:
-        mm_max_tokens = {"image": self.get_max_image_tokens()}
diff -- vllm/model_executor/models/minicpmo.py
@@ -142,17 +142,6 @@ class MiniCPMOProcessingInfo(MiniCPMVProcessingInfo):
-    def get_mm_max_tokens_per_item(
-        self,
-        seq_len: int,
-        mm_counts: Mapping[str, int],
-    ) -> Mapping[str, int]:
-        return {
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-12; `vllm/model_executor/models/minicpmo.py` modified +0/-11
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16416 - [VLM] Avoid unnecessary dummy multimodal data during processing

- Link: https://github.com/vllm-project/vllm/pull/16416
- Status/date: merged / 2025-04-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `56d4aefa33f3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +434/-392, 1869 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +18/-16 (34 lines); hunks: -35,14 +35,14; -206,29 +206,31 @@ def get_num_frames_with_most_features(; symbols: get_num_frames_with_most_features, MiniCPMODummyInputsBuilder, get_dummy_processor_inputs, get_dummy_text, touching `get_num_frames_with_most_features, MiniCPMODummyInputsBuilder, get_dummy_processor_inputs`; `vllm/model_executor/models/minicpmv.py` modified +15/-12 (27 lines); hunks: -48,7 +48,8; -57,7 +58,7; symbols: get_num_frames_with_most_features, MiniCPMVDummyInputsBuilder, get_dummy_processor_inputs, get_dummy_text, touching `get_num_frames_with_most_features, MiniCPMVDummyInputsBuilder, get_dummy_processor_inputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +18/-16 (34 lines); hunks: -35,14 +35,14; -206,29 +206,31 @@ def get_num_frames_with_most_features(; symbols: get_num_frames_with_most_features, MiniCPMODummyInputsBuilder, get_dummy_processor_inputs, get_dummy_text
  - `vllm/model_executor/models/minicpmv.py` modified +15/-12 (27 lines); hunks: -48,7 +48,8; -57,7 +58,7; symbols: get_num_frames_with_most_features, MiniCPMVDummyInputsBuilder, get_dummy_processor_inputs, get_dummy_text
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -35,14 +35,14 @@
-from vllm.multimodal.inputs import MultiModalFieldConfig, NestedTensors
+from vllm.multimodal.inputs import (MultiModalDataDict, MultiModalFieldConfig,
+                                    NestedTensors)
-from vllm.multimodal.profiling import ProcessorInputs
@@ -206,29 +206,31 @@ def get_num_frames_with_most_features(
-    def get_dummy_processor_inputs(
diff -- vllm/model_executor/models/minicpmv.py
@@ -48,7 +48,8 @@
-from vllm.multimodal.inputs import MultiModalFieldConfig, NestedTensors
+from vllm.multimodal.inputs import (MultiModalDataDict, MultiModalFieldConfig,
+                                    NestedTensors)
@@ -57,7 +58,7 @@
-from vllm.multimodal.profiling import BaseDummyInputsBuilder, ProcessorInputs
+from vllm.multimodal.profiling import BaseDummyInputsBuilder
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +18/-16; `vllm/model_executor/models/minicpmv.py` modified +15/-12
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15799 - [V1] Enable multi-input by default

- Link: https://github.com/vllm-project/vllm/pull/15799
- Status/date: merged / 2025-04-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `d9fc8cd9da4a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +214/-105, 842 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -290,7 +290,7 @@ class MiniCPMVMultiModalDataParser(MultiModalDataParser):; -302,7 +302,7 @@ def _parse_image_data(; symbols: MiniCPMVMultiModalDataParser, _parse_image_data, _parse_video_data, touching `MiniCPMVMultiModalDataParser, _parse_image_data, _parse_video_data`; `vllm/model_executor/models/minicpmo.py` modified +1/-1 (2 lines); hunks: -126,7 +126,7 @@ class MiniCPMOMultiModalDataParser(MiniCPMVMultiModalDataPar...; symbols: MiniCPMOMultiModalDataParser, _parse_audio_data, touching `MiniCPMOMultiModalDataParser, _parse_audio_data`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -290,7 +290,7 @@ class MiniCPMVMultiModalDataParser(MultiModalDataParser):; -302,7 +302,7 @@ def _parse_image_data(; symbols: MiniCPMVMultiModalDataParser, _parse_image_data, _parse_video_data
  - `vllm/model_executor/models/minicpmo.py` modified +1/-1 (2 lines); hunks: -126,7 +126,7 @@ class MiniCPMOMultiModalDataParser(MiniCPMVMultiModalDataPar...; symbols: MiniCPMOMultiModalDataParser, _parse_audio_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -290,7 +290,7 @@ class MiniCPMVMultiModalDataParser(MultiModalDataParser):
-    ) -> ModalityDataItems[Any, Any]:
+    ) -> Optional[ModalityDataItems[Any, Any]]:
@@ -302,7 +302,7 @@ def _parse_image_data(
-    ) -> ModalityDataItems[Any, Any]:
+    ) -> Optional[ModalityDataItems[Any, Any]]:
diff -- vllm/model_executor/models/minicpmo.py
@@ -126,7 +126,7 @@ class MiniCPMOMultiModalDataParser(MiniCPMVMultiModalDataParser):
-    ) -> ModalityDataItems[Any, Any]:
+    ) -> Optional[ModalityDataItems[Any, Any]]:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-2; `vllm/model_executor/models/minicpmo.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16624 - [CI/Build] Fix LoRA OOM

- Link: https://github.com/vllm-project/vllm/pull/16624
- Status/date: merged / 2025-04-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `1575c1701a80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +13/-4, 41 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +13/-4 (17 lines); hunks: -66,8 +66,12 @@ def test_minicpmv_lora(minicpmv_lora_files):; -91,9 +95,11 @@ def test_minicpmv_tp4_wo_fully_sharded_loras(minicpmv_lora_fi...; symbols: test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, test_minicpmv_tp4_fully_sharded_loras, touching `test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, test_minicpmv_tp4_fully_sharded_loras`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +13/-4 (17 lines); hunks: -66,8 +66,12 @@ def test_minicpmv_lora(minicpmv_lora_files):; -91,9 +95,11 @@ def test_minicpmv_tp4_wo_fully_sharded_loras(minicpmv_lora_fi...; symbols: test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, test_minicpmv_tp4_fully_sharded_loras
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -66,8 +66,12 @@ def test_minicpmv_lora(minicpmv_lora_files):
+        max_model_len=2048,
+        limit_mm_per_prompt={
+            "image": 2,
+            "video": 0
+        },
-        enable_chunked_prefill=True,
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +13/-4
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17084 - [Chore] Remove Sampler from Model Code

- Link: https://github.com/vllm-project/vllm/pull/17084
- Status/date: merged / 2025-04-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `b411418ff090`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 103 files, +48/-1099, 3452 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-17 (18 lines); hunks: -25,7 +25,7; -40,7 +40,6; symbols: __init__, sampler, _parse_and_validate_vision_input, compute_logits, touching `__init__, sampler, _parse_and_validate_vision_input`; `vllm/model_executor/models/minicpm.py` modified +0/-10 (10 lines); hunks: -45,7 +45,6; -553,7 +552,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, compute_logits, sample, load_weights, touching `__init__, compute_logits, sample`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-17 (18 lines); hunks: -25,7 +25,7; -40,7 +40,6; symbols: __init__, sampler, _parse_and_validate_vision_input, compute_logits
  - `vllm/model_executor/models/minicpm.py` modified +0/-10 (10 lines); hunks: -45,7 +45,6; -553,7 +552,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, compute_logits, sample, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -25,7 +25,7 @@
-from functools import cached_property, partial
+from functools import partial
@@ -40,7 +40,6 @@
-from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
@@ -758,13 +757,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-    @cached_property
diff -- vllm/model_executor/models/minicpm.py
@@ -45,7 +45,6 @@
-from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
@@ -553,7 +552,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.sampler = get_sampler()
@@ -584,14 +582,6 @@ def compute_logits(
-    def sample(
-        self,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-17; `vllm/model_executor/models/minicpm.py` modified +0/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17397 - [Bugfix] Fix Minicpm-O-int4 GPTQ model inference

- Link: https://github.com/vllm-project/vllm/pull/17397
- Status/date: merged / 2025-04-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `2fa2a50bf950`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +36/-2, 64 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +35/-1 (36 lines); hunks: -28,12 +28,16; -512,6 +516,36 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _maybe_ignore_quant_config, init_vision_module, init_resampler, touching `__init__, _maybe_ignore_quant_config, init_vision_module`; `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1181,7 +1181,7 @@ def init_llm(; symbols: init_llm, init_vision_module, touching `init_llm, init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +35/-1 (36 lines); hunks: -28,12 +28,16; -512,6 +516,36 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _maybe_ignore_quant_config, init_vision_module, init_resampler
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1181,7 +1181,7 @@ def init_llm(; symbols: init_llm, init_vision_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -28,12 +28,16 @@
-from transformers import BatchFeature
+from transformers import BatchFeature, PretrainedConfig
+from vllm.model_executor.layers.quantization import QuantizationConfig
+from vllm.model_executor.layers.quantization.gptq import GPTQConfig
+from vllm.model_executor.layers.quantization.gptq_marlin import (
+    GPTQMarlinConfig)
diff -- vllm/model_executor/models/minicpmv.py
@@ -1181,7 +1181,7 @@ def init_llm(
-        quant_config: Optional[QuantizationConfig],
+        quant_config: Optional[QuantizationConfig] = None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +35/-1; `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18132 - Update deprecated type hinting in `models`

- Link: https://github.com/vllm-project/vllm/pull/18132
- Status/date: merged / 2025-05-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `26d041930978`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 130 files, +971/-901, 6237 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +9/-8 (17 lines); hunks: -23,7 +23,8; -190,7 +191,7 @@ def __init__(; symbols: __init__, forward, load_weights, touching `__init__, forward, load_weights`; `vllm/model_executor/models/minicpmv.py` modified +6/-7 (13 lines); hunks: -26,8 +26,7; -118,7 +117,7 @@ def __init__(self,; symbols: __init__, _set_2d_pos_cache, forward, get_version_by_config, touching `__init__, _set_2d_pos_cache, forward`; `vllm/model_executor/models/minicpmo.py` modified +3/-4 (7 lines); hunks: -23,8 +23,7; -559,8 +558,8 @@ def init_audio_module(self, *, vllm_config: VllmConfig, pref...; symbols: init_audio_module, load_weights, touching `init_audio_module, load_weights`; `vllm/model_executor/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -23,7 +23,7; -58,7 +58,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +9/-8 (17 lines); hunks: -23,7 +23,8; -190,7 +191,7 @@ def __init__(; symbols: __init__, forward, load_weights
  - `vllm/model_executor/models/minicpmv.py` modified +6/-7 (13 lines); hunks: -26,8 +26,7; -118,7 +117,7 @@ def __init__(self,; symbols: __init__, _set_2d_pos_cache, forward, get_version_by_config
  - `vllm/model_executor/models/minicpmo.py` modified +3/-4 (7 lines); hunks: -23,8 +23,7; -559,8 +558,8 @@ def init_audio_module(self, *, vllm_config: VllmConfig, pref...; symbols: init_audio_module, load_weights
  - `vllm/model_executor/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -23,7 +23,7; -58,7 +58,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -23,7 +23,8 @@
-from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union
+from collections.abc import Iterable
+from typing import Any, Optional, Union
@@ -190,7 +191,7 @@ def __init__(
-        rope_scaling: Optional[Dict[str, Any]] = None,
+        rope_scaling: Optional[dict[str, Any]] = None,
diff -- vllm/model_executor/models/minicpmv.py
@@ -26,8 +26,7 @@
-from typing import (Any, Callable, Literal, Optional, Set, Tuple, TypedDict,
-                    Union)
+from typing import Any, Callable, Literal, Optional, TypedDict, Union
@@ -118,7 +117,7 @@ def __init__(self,
-                 max_size: Tuple[int, int] = (70, 70),
+                 max_size: tuple[int, int] = (70, 70),
diff -- vllm/model_executor/models/minicpmo.py
@@ -23,8 +23,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +9/-8; `vllm/model_executor/models/minicpmv.py` modified +6/-7; `vllm/model_executor/models/minicpmo.py` modified +3/-4; `vllm/model_executor/models/minicpm3.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18739 - [BUG FIX] minicpm

- Link: https://github.com/vllm-project/vllm/pull/18739
- Status/date: merged / 2025-05-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `6881107948c0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +0/-3, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +0/-3 (3 lines); hunks: -242,9 +242,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +0/-3 (3 lines); hunks: -242,9 +242,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -242,9 +242,6 @@ def __init__(
-        # set rope as fp32 instead of bf16
-        self.rotary_emb.cos_sin_cache = self.rotary_emb._compute_cos_sin_cache(
-        )
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18943 - [Feature] minicpm eagle support

- Link: https://github.com/vllm-project/vllm/pull/18943
- Status/date: merged / 2025-05-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; associated commits `e1fadf11976e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +399/-2, 444 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm_eagle.py` added +390/-0 (390 lines); hunks: -0,0 +1,390; symbols: EagleMiniCPMDecoderLayer, __init__, _init_attn_block, _init_ffn_block, touching `EagleMiniCPMDecoderLayer, __init__, _init_attn_block`; `vllm/model_executor/models/minicpm.py` modified +3/-2 (5 lines); hunks: -242,6 +242,7 @@ def __init__(; -444,6 +445,7 @@ def load_weights(self, weights: Iterable[tuple[str,; symbols: __init__, load_weights, forward, compute_logits, touching `__init__, load_weights, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm_eagle.py` added +390/-0 (390 lines); hunks: -0,0 +1,390; symbols: EagleMiniCPMDecoderLayer, __init__, _init_attn_block, _init_ffn_block
  - `vllm/model_executor/models/minicpm.py` modified +3/-2 (5 lines); hunks: -242,6 +242,7 @@ def __init__(; -444,6 +445,7 @@ def load_weights(self, weights: Iterable[tuple[str,; symbols: __init__, load_weights, forward, compute_logits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -0,0 +1,390 @@
+# SPDX-License-Identifier: Apache-2.0
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
diff -- vllm/model_executor/models/minicpm.py
@@ -242,6 +242,7 @@ def __init__(
@@ -444,6 +445,7 @@ def load_weights(self, weights: Iterable[tuple[str,
@@ -567,15 +569,14 @@ def forward(
-                                   inputs_embeds)
+                                   inputs_embeds) / self.scale_width
-        hidden_states = hidden_states / self.scale_width
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm_eagle.py` added +390/-0; `vllm/model_executor/models/minicpm.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19100 - [Misc] Add SPDX-FileCopyrightText

- Link: https://github.com/vllm-project/vllm/pull/19100
- Status/date: merged / 2025-06-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmo.py` and 6 files; associated commits `02f0c7b22042`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1432 files, +1441/-6, 8631 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5; `vllm/model_executor/models/minicpm3.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5; `vllm/model_executor/models/minicpmo.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
  - `vllm/model_executor/models/minicpm3.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
  - `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
  - `vllm/model_executor/models/minicpmo.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
  - `vllm/model_executor/models/minicpmv.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- vllm/model_executor/models/minicpm3.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- vllm/model_executor/models/minicpmo.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- vllm/model_executor/models/minicpmv.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- tests/lora/test_minicpmv_tp.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +1/-0; `vllm/model_executor/models/minicpm3.py` modified +1/-0; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0; `vllm/model_executor/models/minicpmo.py` modified +1/-0; `vllm/model_executor/models/minicpmv.py` modified +1/-0
  - tests: `tests/lora/test_minicpmv_tp.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19446 - [V1] Change return type on get_multimodal_embeddings()

- Link: https://github.com/vllm-project/vllm/pull/19446
- Status/date: merged / 2025-06-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `90f9c2eb5c4b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 37 files, +108/-103, 565 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +3/-3 (6 lines); hunks: -878,11 +878,11 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs, get_language_model, get_multimodal_embeddings, touching `_process_multimodal_inputs, get_language_model, get_multimodal_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +3/-3 (6 lines); hunks: -878,11 +878,11 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs, get_language_model, get_multimodal_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -878,11 +878,11 @@ def _process_multimodal_inputs(self, modalities: dict):
-    def get_multimodal_embeddings(
-            self, **kwargs: object) -> Optional[MultiModalEmbeddings]:
+    def get_multimodal_embeddings(self,
+                                  **kwargs: object) -> MultiModalEmbeddings:
-            return None
+            return []
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19715 - [Core] More fixes to MultiModalEmbeddings type handling

- Link: https://github.com/vllm-project/vllm/pull/19715
- Status/date: merged / 2025-06-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `14fdd21d39b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +71/-36, 359 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-1 (3 lines); hunks: -892,7 +892,8 @@ def get_input_embeddings(; symbols: get_input_embeddings, touching `get_input_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-1 (3 lines); hunks: -892,7 +892,8 @@ def get_input_embeddings(; symbols: get_input_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -892,7 +892,8 @@ def get_input_embeddings(
-        if multimodal_embeddings is not None:
+        if multimodal_embeddings is not None \
+            and len(multimodal_embeddings) != 0:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20058 - [Core] [Bugfix] [Multimodal] Fix multimodal profiling and generation for SFT/PTQed models

- Link: https://github.com/vllm-project/vllm/pull/20058
- Status/date: merged / 2025-06-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `d8cf819a9a33`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +207/-38, 1270 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +14/-4 (18 lines); hunks: -534,6 +534,7 @@ def process_images(; -550,6 +551,7 @@ def process_images(; symbols: process_images, process_videos, process_mm_inputs, touching `process_images, process_videos, process_mm_inputs`; `vllm/model_executor/models/minicpmo.py` modified +6/-4 (10 lines); hunks: -260,6 +260,7 @@ def process_audios(; -276,9 +277,9 @@ def process_audios(; symbols: process_audios, process_mm_inputs, _get_prompt_updates, touching `process_audios, process_mm_inputs, _get_prompt_updates`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +14/-4 (18 lines); hunks: -534,6 +534,7 @@ def process_images(; -550,6 +551,7 @@ def process_images(; symbols: process_images, process_videos, process_mm_inputs
  - `vllm/model_executor/models/minicpmo.py` modified +6/-4 (10 lines); hunks: -260,6 +260,7 @@ def process_audios(; -276,9 +277,9 @@ def process_audios(; symbols: process_audios, process_mm_inputs, _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -534,6 +534,7 @@ def process_images(
+        tok_kwargs: Mapping[str, object],
@@ -550,6 +551,7 @@ def process_images(
+                tok_kwargs=tok_kwargs,
@@ -563,6 +565,7 @@ def process_videos(
+        tok_kwargs: Mapping[str, object],
@@ -586,6 +589,7 @@ def process_videos(
diff -- vllm/model_executor/models/minicpmo.py
@@ -260,6 +260,7 @@ def process_audios(
+        tok_kwargs: Mapping[str, object],
@@ -276,9 +277,9 @@ def process_audios(
-                    **mm_kwargs,
-                    "chunk_input": True,
+                    **mm_kwargs, "chunk_input": True
+                tok_kwargs=tok_kwargs,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +14/-4; `vllm/model_executor/models/minicpmo.py` modified +6/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20355 - [Core] Move multimodal placeholder from chat utils to model definition

- Link: https://github.com/vllm-project/vllm/pull/20355
- Status/date: merged / 2025-07-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `b024a42e93d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +396/-155, 1076 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +11/-0 (11 lines); hunks: -511,6 +511,17 @@ class MiniCPMO(MiniCPMV2_6):; symbols: MiniCPMO, get_placeholder_str, __init__, touching `MiniCPMO, get_placeholder_str, __init__`; `vllm/model_executor/models/minicpmv.py` modified +9/-0 (9 lines); hunks: -735,6 +735,15 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Supp...; symbols: MiniCPMVBaseModel, get_placeholder_str, __init__, touching `MiniCPMVBaseModel, get_placeholder_str, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +11/-0 (11 lines); hunks: -511,6 +511,17 @@ class MiniCPMO(MiniCPMV2_6):; symbols: MiniCPMO, get_placeholder_str, __init__
  - `vllm/model_executor/models/minicpmv.py` modified +9/-0 (9 lines); hunks: -735,6 +735,15 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Supp...; symbols: MiniCPMVBaseModel, get_placeholder_str, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -511,6 +511,17 @@ class MiniCPMO(MiniCPMV2_6):
+    @classmethod
+    def get_placeholder_str(cls, modality: str, i: int) -> Optional[str]:
+        if modality.startswith("image"):
+            return "(<image>./</image>)"
+        if modality.startswith("video"):
+            return "(<video>./</video>)"
diff -- vllm/model_executor/models/minicpmv.py
@@ -735,6 +735,15 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, SupportsPP):
+    @classmethod
+    def get_placeholder_str(cls, modality: str, i: int) -> Optional[str]:
+        if modality.startswith("image"):
+            return "(<image>./</image>)"
+        if modality.startswith("video"):
+            return "(<video>./</video>)"
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +11/-0; `vllm/model_executor/models/minicpmv.py` modified +9/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20541 - [CI/Build] Ensure compatability with Transformers v4.53

- Link: https://github.com/vllm-project/vllm/pull/20541
- Status/date: merged / 2025-07-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `01cae3771384`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +74/-38, 259 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +11/-10 (21 lines); hunks: -30,8 +30,10; -378,14 +380,13 @@ class MiniCPMWhisperEncoderLayer(nn.Module):; symbols: MiniCPMWhisperEncoderLayer, __init__, touching `MiniCPMWhisperEncoderLayer, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +11/-10 (21 lines); hunks: -30,8 +30,10; -378,14 +380,13 @@ class MiniCPMWhisperEncoderLayer(nn.Module):; symbols: MiniCPMWhisperEncoderLayer, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -30,8 +30,10 @@
-from transformers.models.whisper.modeling_whisper import (
-    ACT2FN, WHISPER_ATTENTION_CLASSES, WhisperConfig, WhisperEncoder)
+from transformers.models.whisper.modeling_whisper import (ACT2FN,
+                                                          WhisperAttention,
+                                                          WhisperConfig,
+                                                          WhisperEncoder)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +11/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22005 - [Misc] Automatically resolve HF processor init kwargs

- Link: https://github.com/vllm-project/vllm/pull/22005
- Status/date: merged / 2025-08-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `82de9b9d468d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 40 files, +332/-725, 1712 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-4 (6 lines); hunks: -331,10 +331,8 @@ def get_hf_processor(self, **kwargs: object):; symbols: get_hf_processor, get_image_processor, get_model_version, touching `get_hf_processor, get_image_processor, get_model_version`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-4 (6 lines); hunks: -331,10 +331,8 @@ def get_hf_processor(self, **kwargs: object):; symbols: get_hf_processor, get_image_processor, get_model_version
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -331,10 +331,8 @@ def get_hf_processor(self, **kwargs: object):
-    def get_image_processor(self):
-        hf_processor = self.get_hf_processor()
-        image_processor = hf_processor.image_processor  # type: ignore
-        return image_processor
+    def get_image_processor(self, **kwargs: object):
+        return self.get_hf_processor(**kwargs).image_processor
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22166 - [model] Support MiniCPM-V 4.0

- Link: https://github.com/vllm-project/vllm/pull/22166
- Status/date: merged / 2025-08-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `41b67f4263e6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +140/-12, 221 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +138/-10 (148 lines); hunks: -38,6 +38,8; -339,7 +341,9 @@ def get_model_version(self):; symbols: get_model_version, get_supported_mm_limits, _base_call_hf_processor, _get_prompt_updates, touching `get_model_version, get_supported_mm_limits, _base_call_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +138/-10 (148 lines); hunks: -38,6 +38,8; -339,7 +341,9 @@ def get_model_version(self):; symbols: get_model_version, get_supported_mm_limits, _base_call_hf_processor, _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -38,6 +38,8 @@
+from vllm.model_executor.layers.quantization.awq import AWQConfig
+from vllm.model_executor.layers.quantization.awq_marlin import AWQMarlinConfig
@@ -339,7 +341,9 @@ def get_model_version(self):
-        if self.get_model_version() == (2, 6):
+        if self.get_model_version() == (2,
+                                        6) or self.get_model_version() == (4,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +138/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22464 - Optimize MiniCPMO mask creation with vectorized implementation

- Link: https://github.com/vllm-project/vllm/pull/22464
- Status/date: merged / 2025-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `6f287915d8e4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +23/-9, 39 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +23/-9 (32 lines); hunks: -587,15 +587,29 @@ def subsequent_chunk_mask(; symbols: subsequent_chunk_mask, _get_feat_extract_output_lengths, touching `subsequent_chunk_mask, _get_feat_extract_output_lengths`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +23/-9 (32 lines); hunks: -587,15 +587,29 @@ def subsequent_chunk_mask(; symbols: subsequent_chunk_mask, _get_feat_extract_output_lengths
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -587,15 +587,29 @@ def subsequent_chunk_mask(
-        for i in range(size):
-            if num_left_chunks < 0:
-                start = 0
-            else:
-                start = max((i // chunk_size - num_left_chunks) * chunk_size,
-                            0)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +23/-9
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22487 - Fix pre-commit

- Link: https://github.com/vllm-project/vllm/pull/22487
- Status/date: merged / 2025-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `157f9c13687e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-2, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -589,15 +589,15 @@ def subsequent_chunk_mask(; symbols: subsequent_chunk_mask, touching `subsequent_chunk_mask`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -589,15 +589,15 @@ def subsequent_chunk_mask(; symbols: subsequent_chunk_mask
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -589,15 +589,15 @@ def subsequent_chunk_mask(
-        chunk_indices = row_indices // chunk_size
+        chunk_indices = row_indices // chunk_size
-            start_indices = start_chunk_indices * chunk_size
+            start_indices = start_chunk_indices * chunk_size
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22528 - Remove redundant row_indices unsqueeze operation in MiniCPMO

- Link: https://github.com/vllm-project/vllm/pull/22528
- Status/date: merged / 2025-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `8c50d62f5a51`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +0/-1, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +0/-1 (1 lines); hunks: -605,7 +605,6 @@ def subsequent_chunk_mask(; symbols: subsequent_chunk_mask, touching `subsequent_chunk_mask`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +0/-1 (1 lines); hunks: -605,7 +605,6 @@ def subsequent_chunk_mask(; symbols: subsequent_chunk_mask
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -605,7 +605,6 @@ def subsequent_chunk_mask(
-        row_indices = row_indices.unsqueeze(1)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21939 - Migrate MiniCPMVImageInputs to TensorSchema

- Link: https://github.com/vllm-project/vllm/pull/21939
- Status/date: merged / 2025-08-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `467850347687`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +36/-29, 100 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +36/-29 (65 lines); hunks: -27,7 +27,7; -63,6 +63,7; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _parse_and_validate_vision_input, touching `MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _parse_and_validate_vision_input`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +36/-29 (65 lines); hunks: -27,7 +27,7; -63,6 +63,7; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, _parse_and_validate_vision_input
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -27,7 +27,7 @@
-from typing import Any, Callable, Literal, Optional, TypedDict, Union
+from typing import Annotated, Any, Callable, Literal, Optional, Union
@@ -63,6 +63,7 @@
+from vllm.utils.tensor_schema import TensorSchema, TensorShape
@@ -74,36 +75,47 @@
-class MiniCPMVImagePixelInputs(TypedDict):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +36/-29
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22813 - [Bugfix] Fix MiniCPMV Image input inference failed

- Link: https://github.com/vllm-project/vllm/pull/22813
- Status/date: merged / 2025-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `9bd9294f0e04`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +60/-27, 137 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +17/-0 (17 lines); hunks: -85,6 +85,23 @@ class MiniCPMVImagePixelInputs(TensorSchema):; symbols: MiniCPMVImagePixelInputs, _validate_nested_tensors, touching `MiniCPMVImagePixelInputs, _validate_nested_tensors`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +17/-0 (17 lines); hunks: -85,6 +85,23 @@ class MiniCPMVImagePixelInputs(TensorSchema):; symbols: MiniCPMVImagePixelInputs, _validate_nested_tensors
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -85,6 +85,23 @@ class MiniCPMVImagePixelInputs(TensorSchema):
+    def _validate_nested_tensors(
+        self,
+        value: Union[list[torch.Tensor], tuple[torch.Tensor, ...]],
+        field_name: str,
+        expected_shape: tuple[Union[int, str], ...],
+        dynamic_dims: set[str],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +17/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22841 - [CI/Build] Update VLM common tests

- Link: https://github.com/vllm-project/vllm/pull/22841
- Status/date: merged / 2025-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `c9232d41f433`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +2/-33, 69 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-18 (19 lines); hunks: -85,30 +85,13 @@ class MiniCPMVImagePixelInputs(TensorSchema):; symbols: MiniCPMVImagePixelInputs, _validate_nested_tensors, touching `MiniCPMVImagePixelInputs, _validate_nested_tensors`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-18 (19 lines); hunks: -85,30 +85,13 @@ class MiniCPMVImagePixelInputs(TensorSchema):; symbols: MiniCPMVImagePixelInputs, _validate_nested_tensors
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -85,30 +85,13 @@ class MiniCPMVImagePixelInputs(TensorSchema):
-    def _validate_nested_tensors(
-        self,
-        value: Union[list[torch.Tensor], tuple[torch.Tensor, ...]],
-        field_name: str,
-        expected_shape: tuple[Union[int, str], ...],
-        dynamic_dims: set[str],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-18
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23053 - [Refactor] Define MultiModalKwargsItems separate from MultiModalKwargs

- Link: https://github.com/vllm-project/vllm/pull/23053
- Status/date: merged / 2025-08-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `27e8d1ea3ea9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +431/-383, 2313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -40,7 +40,7; -316,7 +316,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, touching `_get_prompt_updates`; `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -48,7 +48,7; -694,7 +694,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, touching `_get_prompt_updates`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -40,7 +40,7; -316,7 +316,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -48,7 +48,7; -694,7 +694,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -40,7 +40,7 @@
-from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargs
+from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargsItems
@@ -316,7 +316,7 @@ def _get_prompt_updates(
-        out_mm_kwargs: MultiModalKwargs,
+        out_mm_kwargs: MultiModalKwargsItems,
diff -- vllm/model_executor/models/minicpmv.py
@@ -48,7 +48,7 @@
-from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargs
+from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargsItems
@@ -694,7 +694,7 @@ def _get_prompt_updates(
-        out_mm_kwargs: MultiModalKwargs,
+        out_mm_kwargs: MultiModalKwargsItems,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +2/-2; `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21847 - Migrate MiniCPMOAudioInputs to TensorSchema

- Link: https://github.com/vllm-project/vllm/pull/21847
- Status/date: merged / 2025-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `998720859caa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +35/-17, 86 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +35/-17 (52 lines); hunks: -24,7 +24,7; -49,6 +49,7; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +35/-17 (52 lines); hunks: -24,7 +24,7; -49,6 +49,7; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -24,7 +24,7 @@
-from typing import Any, Callable, Literal, Optional, TypedDict, Union
+from typing import Annotated, Any, Callable, Literal, Optional, Union
@@ -49,6 +49,7 @@
+from vllm.utils.tensor_schema import TensorSchema, TensorShape
@@ -61,35 +62,52 @@
-class MiniCPMOAudioFeatureInputs(TypedDict):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +35/-17
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23327 - [Model] Support DP for ViT on MiniCPM-V-4

- Link: https://github.com/vllm-project/vllm/pull/23327
- Status/date: merged / 2025-08-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `23c939fd30b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +105/-30, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +6/-3 (9 lines); hunks: -778,6 +778,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -1325,9 +1326,11 @@ def init_vision_module(; symbols: __init__, init_vision_module, touching `__init__, init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +6/-3 (9 lines); hunks: -778,6 +778,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -1325,9 +1326,11 @@ def init_vision_module(; symbols: __init__, init_vision_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -778,6 +778,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
@@ -1325,9 +1326,11 @@ def init_vision_module(
-        model = Idefics2VisionTransformer(config.vision_config,
-                                          quant_config=quant_config,
-                                          prefix=prefix)
+        model = Idefics2VisionTransformer(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +6/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23018 - [Core] Use key-only cache for `BaseMultiModalProcessor`

- Link: https://github.com/vllm-project/vllm/pull/23018
- Status/date: merged / 2025-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `69244e67e682`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +954/-394, 2156 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +39/-1 (40 lines); hunks: -58,7 +58,8; -744,6 +745,43 @@ def get_video_replacement(item_idx: int):; symbols: get_video_replacement, _recompute_cached_prompt_update, _get_mm_fields_config, touching `get_video_replacement, _recompute_cached_prompt_update, _get_mm_fields_config`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +39/-1 (40 lines); hunks: -58,7 +58,8; -744,6 +745,43 @@ def get_video_replacement(item_idx: int):; symbols: get_video_replacement, _recompute_cached_prompt_update, _get_mm_fields_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -58,7 +58,8 @@
-                                        PromptUpdate, PromptUpdateDetails)
+                                        PromptUpdate, PromptUpdateDetails,
+                                        ResolvedPromptUpdate, _seq2text)
@@ -744,6 +745,43 @@ def get_video_replacement(item_idx: int):
+    def _recompute_cached_prompt_update(
+        self,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +39/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23586 - [model] Support MiniCPM-V 4.5

- Link: https://github.com/vllm-project/vllm/pull/23586
- Status/date: merged / 2025-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`, `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja`; associated commits `9d30de44698e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +407/-15, 521 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +301/-13 (314 lines); hunks: -27,12 +27,14; -47,10 +49,11; symbols: forward, Resampler4_5, __init__, get_1d_sincos_pos_embed_from_temporal_size, touching `forward, Resampler4_5, __init__`; `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` added +93/-0 (93 lines); hunks: -0,0 +1,93.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +301/-13 (314 lines); hunks: -27,12 +27,14; -47,10 +49,11; symbols: forward, Resampler4_5, __init__, get_1d_sincos_pos_embed_from_temporal_size
  - `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` added +93/-0 (93 lines); hunks: -0,0 +1,93
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -27,12 +27,14 @@
+from itertools import chain
+from torch.nn.init import trunc_normal_
@@ -47,10 +49,11 @@
+from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
-from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargsItems
+from vllm.multimodal import MULTIMODAL_REGISTRY
diff -- vllm/transformers_utils/chat_templates/template_minicpmv45.jinja
@@ -0,0 +1,93 @@
+{%- set enable_thinking = enable_thinking | default(false) %}
+{%- if tools %}
+    {{- '<|im_start|>system\n' }}
+    {%- if messages[0].role == 'system' %}
+        {{- messages[0].content + '\n\n' }}
+    {%- endif %}
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +301/-13; `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` added +93/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23733 - [Model] Interface to enable batch-level DP support

- Link: https://github.com/vllm-project/vllm/pull/23733
- Status/date: merged / 2025-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `fe8d7b6f03e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +38/-4, 119 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-0 (2 lines); hunks: -1521,6 +1521,8 @@ class MiniCPMV4_0(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV4_0, __init__, touching `MiniCPMV4_0, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-0 (2 lines); hunks: -1521,6 +1521,8 @@ class MiniCPMV4_0(MiniCPMVBaseModel, SupportsLoRA):; symbols: MiniCPMV4_0, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1521,6 +1521,8 @@ class MiniCPMV4_0(MiniCPMVBaseModel, SupportsLoRA):
+    supports_encoder_tp_data = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19497 - [Models] Improve iteration over layers

- Link: https://github.com/vllm-project/vllm/pull/19497
- Status/date: merged / 2025-08-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `de533ab2a141`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +129/-83, 1109 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +2/-1 (3 lines); hunks: -25,6 +25,7; -414,7 +415,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +2/-1 (3 lines); hunks: -25,6 +25,7; -414,7 +415,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -25,6 +25,7 @@
+from itertools import islice
@@ -414,7 +415,7 @@ def forward(
-        for layer in self.layers[self.start_layer:self.end_layer]:
+        for layer in islice(self.layers, self.start_layer, self.end_layer):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23948 - [Model] Enable encoder DP for MiniCPM-V

- Link: https://github.com/vllm-project/vllm/pull/23948
- Status/date: merged / 2025-08-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `3a6acad43177`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +30/-15, 108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +29/-14 (43 lines); hunks: -977,6 +977,8 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Suppo...; -990,6 +992,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: MiniCPMVBaseModel, get_placeholder_str, __init__, get_vision_hidden_states, touching `MiniCPMVBaseModel, get_placeholder_str, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +29/-14 (43 lines); hunks: -977,6 +977,8 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Suppo...; -990,6 +992,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: MiniCPMVBaseModel, get_placeholder_str, __init__, get_vision_hidden_states
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -977,6 +977,8 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, SupportsPP):
+    supports_encoder_tp_data = True
@@ -990,6 +992,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
@@ -1237,6 +1240,8 @@ def get_vision_hidden_states(
+    supports_encoder_tp_data = False
@@ -1351,9 +1356,12 @@ def init_vision_module(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +29/-14
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24726 - [Doc]: fix typos in various files

- Link: https://github.com/vllm-project/vllm/pull/24726
- Status/date: merged / 2025-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `bcb06d7baf22`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +11/-11, 99 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1117,7 +1117,7 @@ def _process_vision_input(; symbols: _process_vision_input, _process_multimodal_inputs, touching `_process_vision_input, _process_multimodal_inputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1117,7 +1117,7 @@ def _process_vision_input(; symbols: _process_vision_input, _process_multimodal_inputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1117,7 +1117,7 @@ def _process_vision_input(
-        # tensor correspoending to a multimodal data item (image or video).
+        # tensor corresponding to a multimodal data item (image or video).
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24862 - [Model] Pass param prefix to LLMHead

- Link: https://github.com/vllm-project/vllm/pull/24862
- Status/date: merged / 2025-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; associated commits `4a9375fe9dbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 58 files, +102/-31, 567 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +1/-0 (1 lines); hunks: -547,6 +547,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0 (1 lines); hunks: -338,6 +338,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +1/-0 (1 lines); hunks: -547,6 +547,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0 (1 lines); hunks: -338,6 +338,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -547,6 +547,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+            prefix=maybe_prefix(prefix, "lm_head"),
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -338,6 +338,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+            prefix=maybe_prefix(prefix, "lm_head"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +1/-0; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22537 - [Kernel] Delegate construction of FusedMoEQuantConfig to FusedMoEMethodBase subclasses

- Link: https://github.com/vllm-project/vllm/pull/22537
- Status/date: merged / 2025-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `5963b98b4650`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 68 files, +2675/-2503, 9071 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +13/-8 (21 lines); hunks: -39,7 +39,7; -136,13 +136,18 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +13/-8 (21 lines); hunks: -39,7 +39,7; -136,13 +136,18 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -39,7 +39,7 @@
-from vllm.model_executor.layers.fused_moe import fused_moe
+from vllm.model_executor.layers.fused_moe import fused_experts, fused_topk
@@ -136,13 +136,18 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        final_hidden_states = fused_moe(hidden_states,
-                                        self.ws,
-                                        self.w2s,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +13/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25345 - [V0 Deprecation] Remove V0 sampling metadata

- Link: https://github.com/vllm-project/vllm/pull/25345
- Status/date: merged / 2025-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `1c3ffdbeccaf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 141 files, +172/-583, 2888 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +1/-4 (5 lines); hunks: -51,7 +51,6; -583,10 +582,8 @@ def forward(; symbols: forward, compute_logits, load_weights, touching `forward, compute_logits, load_weights`; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4 (5 lines); hunks: -39,7 +39,6; -376,10 +375,8 @@ def forward(; symbols: forward, compute_logits, load_weights, touching `forward, compute_logits, load_weights`; `vllm/model_executor/models/minicpmv.py` modified +1/-3 (4 lines); hunks: -50,7 +50,6; -1194,9 +1193,8 @@ def forward(; symbols: forward, compute_logits, load_weights, touching `forward, compute_logits, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +1/-4 (5 lines); hunks: -51,7 +51,6; -583,10 +582,8 @@ def forward(; symbols: forward, compute_logits, load_weights
  - `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4 (5 lines); hunks: -39,7 +39,6; -376,10 +375,8 @@ def forward(; symbols: forward, compute_logits, load_weights
  - `vllm/model_executor/models/minicpmv.py` modified +1/-3 (4 lines); hunks: -50,7 +50,6; -1194,9 +1193,8 @@ def forward(; symbols: forward, compute_logits, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -51,7 +51,6 @@
-from vllm.model_executor.sampling_metadata import SamplingMetadata
@@ -583,10 +582,8 @@ def forward(
-        sampling_metadata: SamplingMetadata,
-        logits = self.logits_processor(self.lm_head, hidden_states,
-                                       sampling_metadata)
+        logits = self.logits_processor(self.lm_head, hidden_states)
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -39,7 +39,6 @@
-from vllm.model_executor.sampling_metadata import SamplingMetadata
@@ -376,10 +375,8 @@ def forward(
-        sampling_metadata: SamplingMetadata,
-        logits = self.logits_processor(self.lm_head, hidden_states,
-                                       sampling_metadata)
+        logits = self.logits_processor(self.lm_head, hidden_states)
diff -- vllm/model_executor/models/minicpmv.py
@@ -50,7 +50,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +1/-4; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4; `vllm/model_executor/models/minicpmv.py` modified +1/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25455 - [Quantization] Add field to skip unquantized modules for GPTQ config

- Link: https://github.com/vllm-project/vllm/pull/25455
- Status/date: merged / 2025-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `d4d9899860e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +219/-153, 716 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +1/-35 (36 lines); hunks: -28,18 +28,14; -548,36 +544,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _maybe_ignore_quant_config, init_vision_module, init_resampler, touching `__init__, _maybe_ignore_quant_config, init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +1/-35 (36 lines); hunks: -28,18 +28,14; -548,36 +544,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _maybe_ignore_quant_config, init_vision_module, init_resampler
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -28,18 +28,14 @@
-from transformers import BatchFeature, PretrainedConfig
+from transformers import BatchFeature
-from vllm.model_executor.layers.quantization import QuantizationConfig
-from vllm.model_executor.layers.quantization.gptq import GPTQConfig
-from vllm.model_executor.layers.quantization.gptq_marlin import (
-    GPTQMarlinConfig)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +1/-35
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24243 - Eagle3 that supports the Minicpm3 model

- Link: https://github.com/vllm-project/vllm/pull/24243
- Status/date: merged / 2025-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `33f6aaf9725a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +44/-9, 119 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +43/-8 (51 lines); hunks: -55,7 +55,7; -381,6 +381,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, forward, load_weights, touching `__init__, forward, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +43/-8 (51 lines); hunks: -55,7 +55,7; -381,6 +381,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, forward, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -55,7 +55,7 @@
-from .interfaces import SupportsLoRA, SupportsPP
+from .interfaces import SupportsEagle3, SupportsLoRA, SupportsPP
@@ -381,6 +381,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.aux_hidden_state_layers = tuple[int, ...]()
@@ -408,7 +411,8 @@ def forward(
-    ) -> Union[torch.Tensor, IntermediateTensors]:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +43/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16229 - [Bugfix] Merge MM embeddings by index instead of token IDs

- Link: https://github.com/vllm-project/vllm/pull/16229
- Status/date: merged / 2025-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `27d7638b9476`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 80 files, +965/-1138, 3818 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +6/-21 (27 lines); hunks: -71,8 +71,7; -1144,23 +1143,6 @@ def get_multimodal_embeddings(self,; symbols: get_multimodal_embeddings, get_input_embeddings, forward, touching `get_multimodal_embeddings, get_input_embeddings, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +6/-21 (27 lines); hunks: -71,8 +71,7; -1144,23 +1143,6 @@ def get_multimodal_embeddings(self,; symbols: get_multimodal_embeddings, get_input_embeddings, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -71,8 +71,7 @@
-from .utils import (AutoWeightsLoader, flatten_bn, maybe_prefix,
-                    merge_multimodal_embeddings)
+from .utils import AutoWeightsLoader, flatten_bn, isin_list, maybe_prefix
@@ -1144,23 +1143,6 @@ def get_multimodal_embeddings(self,
-    def get_input_embeddings(
-        self,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +6/-21
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25331 - [V0 Deprecation][Models] Remove all V0 condition for mm embeddings merge

- Link: https://github.com/vllm-project/vllm/pull/25331
- Status/date: merged / 2025-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `bd51f78e39e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +13/-809, 1283 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-14 (15 lines); hunks: -71,7 +71,7; -1154,19 +1154,6 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-14 (15 lines); hunks: -71,7 +71,7; -1154,19 +1154,6 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -71,7 +71,7 @@
-from .utils import AutoWeightsLoader, flatten_bn, isin_list, maybe_prefix
+from .utils import AutoWeightsLoader, flatten_bn, maybe_prefix
@@ -1154,19 +1154,6 @@ def forward(
-        # NOTE: In v1, inputs_embeds is always generated at model runner from
-        # `get_multimodal_embeddings` and `get_input_embeddings`, this
-        # condition is only for v0 compatibility.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-14
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25631 - [Multi Modal] Configurable MM Profiling

- Link: https://github.com/vllm-project/vllm/pull/25631
- Status/date: merged / 2025-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `79aa244678df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 60 files, +654/-99, 2421 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +9/-2 (11 lines); hunks: -39,6 +39,7; -679,6 +680,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`; `vllm/model_executor/models/minicpmo.py` modified +8/-2 (10 lines); hunks: -36,6 +36,7; -237,18 +238,23 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +9/-2 (11 lines); hunks: -39,6 +39,7; -679,6 +680,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
  - `vllm/model_executor/models/minicpmo.py` modified +8/-2 (10 lines); hunks: -36,6 +36,7; -237,18 +238,23 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -39,6 +39,7 @@
+from vllm.config.multimodal import BaseDummyOptions
@@ -679,6 +680,7 @@ def get_dummy_mm_data(
+        mm_options: Optional[Mapping[str, BaseDummyOptions]] = None,
@@ -690,15 +692,20 @@ def get_dummy_mm_data(
+        image_overrides = mm_options.get("image") if mm_options else None
+        video_overrides = mm_options.get("video") if mm_options else None
diff -- vllm/model_executor/models/minicpmo.py
@@ -36,6 +36,7 @@
+from vllm.config.multimodal import BaseDummyOptions
@@ -237,18 +238,23 @@ def get_dummy_mm_data(
+        mm_options: Optional[Mapping[str, BaseDummyOptions]] = None,
+        audio_overrides = mm_options.get("audio") if mm_options else None
-            self._get_dummy_audios(length=audio_len, num_audios=num_audios)
+            self._get_dummy_audios(length=audio_len,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +9/-2; `vllm/model_executor/models/minicpmo.py` modified +8/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26247 - Convert formatting to use `ruff` instead of `yapf` + `isort`

- Link: https://github.com/vllm-project/vllm/pull/26247
- Status/date: merged / 2025-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmo.py` and 6 files; associated commits `d6953beb91da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1508 files, +83935/-68959, 272044 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +402/-356 (758 lines); hunks: -23,6 +23,7; -43,35 +44,58; symbols: MiniCPMVImageEmbeddingInputs, Resampler2_5, __init__, _set_2d_pos_cache, touching `MiniCPMVImageEmbeddingInputs, Resampler2_5, __init__`; `vllm/model_executor/models/minicpmo.py` modified +165/-138 (303 lines); hunks: -23,38 +23,55; -68,6 +85,7 @@ class MiniCPMOAudioFeatureInputs(TensorSchema):; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config`; `vllm/model_executor/models/minicpm.py` modified +164/-125 (289 lines); hunks: -23,6 +23,7; -35,30 +36,42; symbols: MiniCPMMoE, __init__, weight_loader, forward, touching `MiniCPMMoE, __init__, weight_loader`; `vllm/model_executor/models/minicpm_eagle.py` modified +89/-77 (166 lines); hunks: -23,6 +23,7; -37,20 +38,26; symbols: EagleMiniCPMDecoderLayer, __init__, _init_attn_block, touching `EagleMiniCPMDecoderLayer, __init__, _init_attn_block`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +402/-356 (758 lines); hunks: -23,6 +23,7; -43,35 +44,58; symbols: MiniCPMVImageEmbeddingInputs, Resampler2_5, __init__, _set_2d_pos_cache
  - `vllm/model_executor/models/minicpmo.py` modified +165/-138 (303 lines); hunks: -23,38 +23,55; -68,6 +85,7 @@ class MiniCPMOAudioFeatureInputs(TensorSchema):; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config
  - `vllm/model_executor/models/minicpm.py` modified +164/-125 (289 lines); hunks: -23,6 +23,7; -35,30 +36,42; symbols: MiniCPMMoE, __init__, weight_loader, forward
  - `vllm/model_executor/models/minicpm_eagle.py` modified +89/-77 (166 lines); hunks: -23,6 +23,7; -37,20 +38,26; symbols: EagleMiniCPMDecoderLayer, __init__, _init_attn_block
  - `vllm/model_executor/models/minicpm3.py` modified +66/-58 (124 lines); hunks: -24,6 +24,7; -34,20 +35,23; symbols: MiniCPM3Attention, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -23,6 +23,7 @@
@@ -43,35 +44,58 @@
-from vllm.model_executor.layers.resampler import (BaseResampler, Resampler2,
-                                                  get_2d_sincos_pos_embed)
+from vllm.model_executor.layers.resampler import (
+    BaseResampler,
+    Resampler2,
diff -- vllm/model_executor/models/minicpmo.py
@@ -23,38 +23,55 @@
-from transformers.models.whisper.modeling_whisper import (ACT2FN,
-                                                          WhisperAttention,
-                                                          WhisperConfig,
-                                                          WhisperEncoder)
+from transformers.models.whisper.modeling_whisper import (
+    ACT2FN,
diff -- vllm/model_executor/models/minicpm.py
@@ -23,6 +23,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +402/-356; `vllm/model_executor/models/minicpmo.py` modified +165/-138; `vllm/model_executor/models/minicpm.py` modified +164/-125; `vllm/model_executor/models/minicpm_eagle.py` modified +89/-77; `vllm/model_executor/models/minicpm3.py` modified +66/-58
  - tests: `tests/lora/test_minicpmv_tp.py` modified +0/-0
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26633 - Update `Optional[x]` -> `x | None` and `Union[x, y]` to `x | y`

- Link: https://github.com/vllm-project/vllm/pull/26633
- Status/date: merged / 2025-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `8fcaaf6a165e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 944 files, +9491/-10122, 61484 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +37/-37 (74 lines); hunks: -26,10 +26,10; -140,12 +140,12 @@ class MiniCPMVImageEmbeddingInputs(TensorSchema):; symbols: MiniCPMVImageEmbeddingInputs, __init__, _adjust_temporal_pos_cache, _init_weights, touching `MiniCPMVImageEmbeddingInputs, __init__, _adjust_temporal_pos_cache`; `vllm/model_executor/models/minicpm.py` modified +19/-23 (42 lines); hunks: -27,7 +27,7; -89,8 +89,8 @@ def __init__(; symbols: __init__, MiniCPMDecoderLayer, touching `__init__, MiniCPMDecoderLayer`; `vllm/model_executor/models/minicpmo.py` modified +16/-14 (30 lines); hunks: -24,8 +24,8; -89,7 +89,7 @@ class MiniCPMOAudioFeatureInputs(TensorSchema):; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, __init__, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config`; `vllm/model_executor/models/minicpm_eagle.py` modified +7/-8 (15 lines); hunks: -26,7 +26,6; -61,8 +60,8 @@ class EagleMiniCPMDecoderLayer(nn.Module):; symbols: EagleMiniCPMDecoderLayer, __init__, forward, _init_layers, touching `EagleMiniCPMDecoderLayer, __init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +37/-37 (74 lines); hunks: -26,10 +26,10; -140,12 +140,12 @@ class MiniCPMVImageEmbeddingInputs(TensorSchema):; symbols: MiniCPMVImageEmbeddingInputs, __init__, _adjust_temporal_pos_cache, _init_weights
  - `vllm/model_executor/models/minicpm.py` modified +19/-23 (42 lines); hunks: -27,7 +27,7; -89,8 +89,8 @@ def __init__(; symbols: __init__, MiniCPMDecoderLayer
  - `vllm/model_executor/models/minicpmo.py` modified +16/-14 (30 lines); hunks: -24,8 +24,8; -89,7 +89,7 @@ class MiniCPMOAudioFeatureInputs(TensorSchema):; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, __init__
  - `vllm/model_executor/models/minicpm_eagle.py` modified +7/-8 (15 lines); hunks: -26,7 +26,6; -61,8 +60,8 @@ class EagleMiniCPMDecoderLayer(nn.Module):; symbols: EagleMiniCPMDecoderLayer, __init__, forward, _init_layers
  - `vllm/model_executor/models/minicpm3.py` modified +6/-6 (12 lines); hunks: -25,7 +25,7; -63,10 +63,10 @@ def __init__(; symbols: __init__, _init_layers
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -26,10 +26,10 @@
-from collections.abc import Iterable, Mapping, Sequence
+from collections.abc import Callable, Iterable, Mapping, Sequence
-from typing import Annotated, Any, Callable, Literal, Optional, Union
+from typing import Annotated, Any, Literal, TypeAlias
@@ -140,12 +140,12 @@ class MiniCPMVImageEmbeddingInputs(TensorSchema):
-        Union[torch.Tensor, list[torch.Tensor]],
diff -- vllm/model_executor/models/minicpm.py
@@ -27,7 +27,7 @@
-from typing import Any, Optional, Union
+from typing import Any
@@ -89,8 +89,8 @@ def __init__(
-        params_dtype: Optional[torch.dtype] = None,
-        tp_size: Optional[int] = None,
+        params_dtype: torch.dtype | None = None,
diff -- vllm/model_executor/models/minicpmo.py
@@ -24,8 +24,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +37/-37; `vllm/model_executor/models/minicpm.py` modified +19/-23; `vllm/model_executor/models/minicpmo.py` modified +16/-14; `vllm/model_executor/models/minicpm_eagle.py` modified +7/-8; `vllm/model_executor/models/minicpm3.py` modified +6/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26710 - [Model] Use merge_by_field_config for MM models (M-N)

- Link: https://github.com/vllm-project/vllm/pull/26710
- Status/date: merged / 2025-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `afc47e4de7a1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +126/-330, 908 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +8/-56 (64 lines); hunks: -114,7 +114,7 @@ class MiniCPMVImagePixelInputs(TensorSchema):; -453,12 +453,6 @@ def get_version_by_config(config: PretrainedConfig) -> tupl...; symbols: MiniCPMVImagePixelInputs, get_version_by_config, _minicpmv_field_config, process_images, touching `MiniCPMVImagePixelInputs, get_version_by_config, _minicpmv_field_config`; `vllm/model_executor/models/minicpmo.py` modified +5/-42 (47 lines); hunks: -71,7 +71,7; -132,15 +132,11 @@ class MiniCPMOAudioEmbeddingInputs(TensorSchema):; symbols: MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, process_audios, process_mm_inputs, touching `MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, process_audios`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +8/-56 (64 lines); hunks: -114,7 +114,7 @@ class MiniCPMVImagePixelInputs(TensorSchema):; -453,12 +453,6 @@ def get_version_by_config(config: PretrainedConfig) -> tupl...; symbols: MiniCPMVImagePixelInputs, get_version_by_config, _minicpmv_field_config, process_images
  - `vllm/model_executor/models/minicpmo.py` modified +5/-42 (47 lines); hunks: -71,7 +71,7; -132,15 +132,11 @@ class MiniCPMOAudioEmbeddingInputs(TensorSchema):; symbols: MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, process_audios, process_mm_inputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -114,7 +114,7 @@ class MiniCPMVImagePixelInputs(TensorSchema):
-    # Note that the image size may vary, so we pass it as a list instead of a
+    # Note that the patch size may vary, so we pass it as a list instead of a
@@ -453,12 +453,6 @@ def get_version_by_config(config: PretrainedConfig) -> tuple[int, ...]:
-    pixel_values = hf_inputs.get("pixel_values", torch.empty(0))
-    num_images = len(pixel_values)
-    video_pixel_values = hf_inputs.get("video_pixel_values", torch.empty(0))
diff -- vllm/model_executor/models/minicpmo.py
@@ -71,7 +71,7 @@
-from .utils import AutoWeightsLoader, cast_overflow_tensors, flatten_bn, maybe_prefix
+from .utils import AutoWeightsLoader, cast_overflow_tensors, maybe_prefix
@@ -132,15 +132,11 @@ class MiniCPMOAudioEmbeddingInputs(TensorSchema):
-    audio_features = hf_inputs.get("audio_features", torch.empty(0))
-    num_audios = len(audio_features)
-        audio_token_id=MultiModalFieldConfig.shared("audio", num_audios),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +8/-56; `vllm/model_executor/models/minicpmo.py` modified +5/-42
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26771 - [Bugfix] Standardize merging multimodal embeddings

- Link: https://github.com/vllm-project/vllm/pull/26771
- Status/date: merged / 2025-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `d2f816d6ff99`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +57/-57, 292 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +4/-4 (8 lines); hunks: -1129,12 +1129,12 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs, touching `_process_multimodal_inputs`; `vllm/model_executor/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -762,7 +762,7 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs, touching `_process_multimodal_inputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +4/-4 (8 lines); hunks: -1129,12 +1129,12 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs
  - `vllm/model_executor/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -762,7 +762,7 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1129,12 +1129,12 @@ def _process_multimodal_inputs(self, modalities: dict):
-                image_features = self._process_vision_input(image_input)
-                multimodal_embeddings += tuple(image_features)
+                image_embeddings = self._process_vision_input(image_input)
+                multimodal_embeddings += tuple(image_embeddings)
-                video_features = self._process_vision_input(video_input)
-                multimodal_embeddings += tuple(video_features)
diff -- vllm/model_executor/models/minicpmo.py
@@ -762,7 +762,7 @@ def _process_multimodal_inputs(self, modalities: dict):
-                audio_features = self._process_audio_input(audio_input)
-                multimodal_embeddings += tuple(audio_features)
+                audio_embeddings = self._process_audio_input(audio_input)
+                multimodal_embeddings += tuple(audio_embeddings)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +4/-4; `vllm/model_executor/models/minicpmo.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26752 - [CI/Build] Cleanup LoRA test

- Link: https://github.com/vllm-project/vllm/pull/26752
- Status/date: merged / 2025-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `fdd32750f0bc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +3/-11, 91 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +3/-3 (6 lines); hunks: -8,7 +8,7; -88,7 +88,7 @@ def test_minicpmv_lora(minicpmv_lora_files):; symbols: test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, test_minicpmv_tp4_fully_sharded_loras, touching `test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, test_minicpmv_tp4_fully_sharded_loras`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +3/-3 (6 lines); hunks: -8,7 +8,7; -88,7 +88,7 @@ def test_minicpmv_lora(minicpmv_lora_files):; symbols: test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, test_minicpmv_tp4_fully_sharded_loras
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -8,7 +8,7 @@
-from ..utils import create_new_process_for_each_test
+from ..utils import multi_gpu_test
@@ -88,7 +88,7 @@ def test_minicpmv_lora(minicpmv_lora_files):
-@create_new_process_for_each_test()
+@multi_gpu_test(num_gpus=4)
@@ -112,7 +112,7 @@ def test_minicpmv_tp4_wo_fully_sharded_loras(minicpmv_lora_files):
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26990 - [Chore] Separate out `vllm.utils.collections`

- Link: https://github.com/vllm-project/vllm/pull/26990
- Status/date: merged / 2025-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `d2740fafbf25`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +218/-184, 704 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -86,7 +86,7.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -86,7 +86,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -86,7 +86,7 @@
-from vllm.utils import flatten_2d_lists
+from vllm.utils.collections import flatten_2d_lists
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26908 - [Chore] Clean up pytorch helper functions in `vllm.utils`

- Link: https://github.com/vllm-project/vllm/pull/26908
- Status/date: merged / 2025-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `6ac5e06f7c5d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 119 files, +772/-714, 2519 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -49,7 +49,6; -88,6 +87,7.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -49,7 +49,6; -88,6 +87,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -49,7 +49,6 @@
-from vllm.model_executor.model_loader.utils import set_default_torch_dtype
@@ -88,6 +87,7 @@
+from vllm.utils.torch_utils import set_default_torch_dtype
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27169 - [Misc] Move utils to avoid conflicts with stdlib, and move tests

- Link: https://github.com/vllm-project/vllm/pull/27169
- Status/date: merged / 2025-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `d31f7844f8d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +246/-237, 884 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -85,7 +85,7.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -85,7 +85,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -85,7 +85,7 @@
-from vllm.utils.collections import flatten_2d_lists
+from vllm.utils.collection_utils import flatten_2d_lists
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26909 - [Quantization] Automatically infer AWQ `modules_to_not_convert` field

- Link: https://github.com/vllm-project/vllm/pull/26909
- Status/date: merged / 2025-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `352c0c8a2854`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +96/-45, 350 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-16 (16 lines); hunks: -42,8 +42,6; -1514,11 +1512,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__, _maybe_ignore_quant_config, init_llm, init_vision_module, touching `__init__, _maybe_ignore_quant_config, init_llm`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-16 (16 lines); hunks: -42,8 +42,6; -1514,11 +1512,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__, _maybe_ignore_quant_config, init_llm, init_vision_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -42,8 +42,6 @@
-from vllm.model_executor.layers.quantization.awq import AWQConfig
-from vllm.model_executor.layers.quantization.awq_marlin import AWQMarlinConfig
@@ -1514,11 +1512,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-    def _maybe_ignore_quant_config(self, quant_config: QuantizationConfig):
-        if isinstance(quant_config, (AWQConfig, AWQMarlinConfig)):
-            return None
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-16
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25311 - [BugFix] Support EP/DP + EPLB with MTP

- Link: https://github.com/vllm-project/vllm/pull/25311
- Status/date: merged / 2025-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `e50c45467215`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +956/-528, 2347 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +3/-0 (3 lines); hunks: -578,6 +578,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -613,6 +614,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, _init_model, touching `__init__, _init_model`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +3/-0 (3 lines); hunks: -578,6 +578,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -613,6 +614,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, _init_model
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -578,6 +578,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        parallel_config = vllm_config.parallel_config
@@ -613,6 +614,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        if parallel_config.enable_eplb and getattr(config, "num_experts", 0) > 0:
+            raise NotImplementedError("EPLB is not supported for MiniCPM yet.")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28259 - [Misc][Model][Refactor] Pass the prefix into Linear layers

- Link: https://github.com/vllm-project/vllm/pull/28259
- Status/date: merged / 2025-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; associated commits `1958bda9b4ed`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +190/-25, 1013 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +13/-2 (15 lines); hunks: -191,13 +191,22 @@ def __init__(; -259,12 +268,14 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/minicpm3.py` modified +4/-0 (4 lines); hunks: -96,27 +96,31 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +13/-2 (15 lines); hunks: -191,13 +191,22 @@ def __init__(; -259,12 +268,14 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/minicpm3.py` modified +4/-0 (4 lines); hunks: -96,27 +96,31 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -191,13 +191,22 @@ def __init__(
+        prefix: str = "",
-            hidden_size, [intermediate_size] * 2, bias=False, quant_config=quant_config
+            hidden_size,
+            [intermediate_size] * 2,
+            bias=False,
+            quant_config=quant_config,
diff -- vllm/model_executor/models/minicpm3.py
@@ -96,27 +96,31 @@ def __init__(
+            prefix=f"{prefix}.q_b_proj",
+            prefix=f"{prefix}.kv_a_proj_with_mqa",
+            prefix=f"{prefix}.kv_b_proj",
+            prefix=f"{prefix}.o_proj",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +13/-2; `vllm/model_executor/models/minicpm3.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27752 - `reasoning_content` -> `reasoning`

- Link: https://github.com/vllm-project/vllm/pull/27752
- Status/date: merged / 2025-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja`; associated commits `d9ab1ad9d1be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +428/-438, 2731 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` modified +6/-6 (12 lines); hunks: -30,18 +30,18.
- Code diff details:
  - `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` modified +6/-6 (12 lines); hunks: -30,18 +30,18
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/chat_templates/template_minicpmv45.jinja
@@ -30,18 +30,18 @@
-        {%- set reasoning_content = '' %}
-        {%- if message.reasoning_content is defined and message.reasoning_content is not none %}
-            {%- set reasoning_content = message.reasoning_content %}
+        {%- set reasoning = '' %}
+        {%- if message.reasoning is defined and message.reasoning is not none %}
+            {%- set reasoning = message.reasoning %}
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja` modified +6/-6
- Risk and verification: Runtime changes concentrate in `vllm/transformers_utils/chat_templates/template_minicpmv45.jinja`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28382 - [LoRA][1/N]Remove LoRA extra vocab

- Link: https://github.com/vllm-project/vllm/pull/28382
- Status/date: merged / 2025-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; associated commits `9d1c47470430`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +197/-754, 2645 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +7/-23 (30 lines); hunks: -55,7 +55,6; -405,22 +404,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/minicpm_eagle.py` modified +6/-23 (29 lines); hunks: -37,7 +37,6; -151,18 +150,13 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +7/-23 (30 lines); hunks: -55,7 +55,6; -405,22 +404,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/model_executor/models/minicpm_eagle.py` modified +6/-23 (29 lines); hunks: -37,7 +37,6; -151,18 +150,13 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -55,7 +55,6 @@
-    DEFAULT_VOCAB_PADDING_SIZE,
@@ -405,22 +404,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        lora_config = vllm_config.lora_config
-        lora_vocab = (
-            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
-            if lora_config
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -37,7 +37,6 @@
-    DEFAULT_VOCAB_PADDING_SIZE,
@@ -151,18 +150,13 @@ def __init__(
-        lora_config = vllm_config.lora_config
-        lora_vocab = (
-            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
-            if lora_config
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +7/-23; `vllm/model_executor/models/minicpm_eagle.py` modified +6/-23
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27583 - Rename clashing method names for vLLM model protocol

- Link: https://github.com/vllm-project/vllm/pull/27583
- Status/date: merged / 2025-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `97d1c99302df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 164 files, +574/-583, 4116 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +4/-4 (8 lines); hunks: -440,7 +440,7 @@ def _init_layers(; -455,7 +455,7 @@ def forward(; symbols: _init_layers, get_input_embeddings, embed_input_ids, forward, touching `_init_layers, get_input_embeddings, embed_input_ids`; `vllm/model_executor/models/minicpm_eagle.py` modified +4/-4 (8 lines); hunks: -193,7 +193,7 @@ def _init_layers(; -203,7 +203,7 @@ def forward(; symbols: _init_layers, get_input_embeddings, embed_input_ids, forward, touching `_init_layers, get_input_embeddings, embed_input_ids`; `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1139,7 +1139,7 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs, get_language_model, get_multimodal_embeddings, embed_multimodal, touching `_process_multimodal_inputs, get_language_model, get_multimodal_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +4/-4 (8 lines); hunks: -440,7 +440,7 @@ def _init_layers(; -455,7 +455,7 @@ def forward(; symbols: _init_layers, get_input_embeddings, embed_input_ids, forward
  - `vllm/model_executor/models/minicpm_eagle.py` modified +4/-4 (8 lines); hunks: -193,7 +193,7 @@ def _init_layers(; -203,7 +203,7 @@ def forward(; symbols: _init_layers, get_input_embeddings, embed_input_ids, forward
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1139,7 +1139,7 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: _process_multimodal_inputs, get_language_model, get_multimodal_embeddings, embed_multimodal
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -440,7 +440,7 @@ def _init_layers(
-    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
@@ -455,7 +455,7 @@ def forward(
-                hidden_states = self.get_input_embeddings(input_ids)
+                hidden_states = self.embed_input_ids(input_ids)
@@ -615,8 +615,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -193,7 +193,7 @@ def _init_layers(
-    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
@@ -203,7 +203,7 @@ def forward(
-        input_embeds = self.get_input_embeddings(input_ids)
+        input_embeds = self.embed_input_ids(input_ids)
@@ -354,8 +354,8 @@ def _init_model(
diff -- vllm/model_executor/models/minicpmv.py
@@ -1139,7 +1139,7 @@ def _process_multimodal_inputs(self, modalities: dict):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +4/-4; `vllm/model_executor/models/minicpm_eagle.py` modified +4/-4; `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28549 - Add support for Eagle with separate lm-head and embed_tokens layers

- Link: https://github.com/vllm-project/vllm/pull/28549
- Status/date: merged / 2025-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm_eagle.py`; associated commits `e439c784fa31`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +204/-63, 498 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm_eagle.py` modified +9/-3 (12 lines); hunks: -43,7 +43,7; -52,6 +52,7; symbols: load_weights, EagleMiniCPMForCausalLM, compute_logits, touching `load_weights, EagleMiniCPMForCausalLM, compute_logits`.
- Code diff details:
  - `vllm/model_executor/models/minicpm_eagle.py` modified +9/-3 (12 lines); hunks: -43,7 +43,7; -52,6 +52,7; symbols: load_weights, EagleMiniCPMForCausalLM, compute_logits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -43,7 +43,7 @@
-from .interfaces import SupportsLoRA, SupportsPP
+from .interfaces import SupportsEagle, SupportsLoRA, SupportsPP
@@ -52,6 +52,7 @@
+    process_eagle_weight,
@@ -289,7 +290,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-class EagleMiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm_eagle.py` modified +9/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28542 - Update `rope_scaling` to `rope_parameters` in preparation for Transformers v5

- Link: https://github.com/vllm-project/vllm/pull/28542
- Status/date: merged / 2025-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm_eagle.py`; associated commits `a8b70304d684`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 104 files, +544/-912, 4603 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +3/-9 (12 lines); hunks: -230,8 +230,7 @@ def __init__(; -257,7 +256,6 @@ def __init__(; symbols: __init__, _init_attn_block, touching `__init__, _init_attn_block`; `vllm/model_executor/models/minicpm3.py` modified +1/-9 (10 lines); hunks: -25,8 +25,6; -62,8 +60,6 @@ def __init__(; symbols: __init__, _init_attn_block, touching `__init__, _init_attn_block`; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4 (5 lines); hunks: -69,8 +69,6 @@ def __init__(; -84,8 +82,7 @@ def _init_attn_block(self):; symbols: __init__, _init_attn_block, touching `__init__, _init_attn_block`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +3/-9 (12 lines); hunks: -230,8 +230,7 @@ def __init__(; -257,7 +256,6 @@ def __init__(; symbols: __init__, _init_attn_block
  - `vllm/model_executor/models/minicpm3.py` modified +1/-9 (10 lines); hunks: -25,8 +25,6; -62,8 +60,6 @@ def __init__(; symbols: __init__, _init_attn_block
  - `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4 (5 lines); hunks: -69,8 +69,6 @@ def __init__(; -84,8 +82,7 @@ def _init_attn_block(self):; symbols: __init__, _init_attn_block
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -230,8 +230,7 @@ def __init__(
-        rope_theta: float = 10000,
-        rope_scaling: dict[str, Any] | None = None,
+        rope_parameters: dict[str, Any] | None = None,
@@ -257,7 +256,6 @@ def __init__(
-        self.rope_theta = rope_theta
@@ -281,8 +279,7 @@ def __init__(
diff -- vllm/model_executor/models/minicpm3.py
@@ -25,8 +25,6 @@
-from typing import Any
@@ -62,8 +60,6 @@ def __init__(
-        rope_theta: float = 10000,
-        rope_scaling: dict[str, Any] | None = None,
@@ -84,7 +80,6 @@ def __init__(
-        self.rope_theta = rope_theta
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -69,8 +69,6 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +3/-9; `vllm/model_executor/models/minicpm3.py` modified +1/-9; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29262 - [Core] Deprecate `xformers`

- Link: https://github.com/vllm-project/vllm/pull/29262
- Status/date: merged / 2025-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `0ff70821c9b0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 31 files, +77/-963, 1801 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +0/-12 (12 lines); hunks: -57,10 +57,6 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; -84,10 +80,6 @@ def test_minicpmv_lora(minicpmv_lora_files):; symbols: do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, touching `do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras`; `vllm/model_executor/models/ernie45_vl.py` modified +5/-28 (33 lines); hunks: -214,7 +214,6 @@ def __init__(; -259,7 +258,6 @@ def forward(; symbols: __init__, forward, rot_pos_emb, touching `__init__, forward, rot_pos_emb`; `vllm/model_executor/models/glm4_1v.py` modified +6/-25 (31 lines); hunks: -309,7 +309,6 @@ def __init__(; -345,7 +344,6 @@ def forward(; symbols: __init__, forward, rot_pos_emb, touching `__init__, forward, rot_pos_emb`; `vllm/model_executor/models/qwen2_vl.py` modified +4/-27 (31 lines); hunks: -348,7 +348,6 @@ def __init__(; -384,7 +383,6 @@ def forward(; symbols: __init__, forward, rot_pos_emb, touching `__init__, forward, rot_pos_emb`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +0/-12 (12 lines); hunks: -57,10 +57,6 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; -84,10 +80,6 @@ def test_minicpmv_lora(minicpmv_lora_files):; symbols: do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras
  - `vllm/model_executor/models/ernie45_vl.py` modified +5/-28 (33 lines); hunks: -214,7 +214,6 @@ def __init__(; -259,7 +258,6 @@ def forward(; symbols: __init__, forward, rot_pos_emb
  - `vllm/model_executor/models/glm4_1v.py` modified +6/-25 (31 lines); hunks: -309,7 +309,6 @@ def __init__(; -345,7 +344,6 @@ def forward(; symbols: __init__, forward, rot_pos_emb
  - `vllm/model_executor/models/qwen2_vl.py` modified +4/-27 (31 lines); hunks: -348,7 +348,6 @@ def __init__(; -384,7 +383,6 @@ def forward(; symbols: __init__, forward, rot_pos_emb
  - `vllm/model_executor/models/keye.py` modified +17/-13 (30 lines); hunks: -9,6 +9,7; -424,7 +425,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -57,10 +57,6 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) -> list[str]:
-@pytest.mark.xfail(
-    current_platform.is_rocm(),
-    reason="MiniCPM-V dependency xformers incompatible with ROCm",
-)
@@ -84,10 +80,6 @@ def test_minicpmv_lora(minicpmv_lora_files):
-@pytest.mark.xfail(
diff -- vllm/model_executor/models/ernie45_vl.py
@@ -214,7 +214,6 @@ def __init__(
-            AttentionBackendEnum.XFORMERS,
@@ -259,7 +258,6 @@ def forward(
-        seqlens: list[int] | None = None,  # Only used for xFormers
@@ -311,20 +309,6 @@ def forward(
-        elif self.attn_backend == AttentionBackendEnum.XFORMERS:
-            from xformers import ops as xops
diff -- vllm/model_executor/models/glm4_1v.py
@@ -309,7 +309,6 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +0/-12
  - runtime: `vllm/model_executor/models/ernie45_vl.py` modified +5/-28; `vllm/model_executor/models/glm4_1v.py` modified +6/-25; `vllm/model_executor/models/qwen2_vl.py` modified +4/-27; `vllm/model_executor/models/keye.py` modified +17/-13; `vllm/model_executor/models/dots_ocr.py` modified +4/-23; `vllm/model_executor/models/qwen2_5_vl.py` modified +4/-21
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #29342 - [Attention] Remove imports from `vllm/attention/__init__.py`

- Link: https://github.com/vllm-project/vllm/pull/29342
- Status/date: merged / 2025-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; associated commits `430dd4d9eb7e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +120/-121, 923 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +1/-1 (2 lines); hunks: -33,7 +33,7; `vllm/model_executor/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -29,7 +29,7.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +1/-1 (2 lines); hunks: -33,7 +33,7
  - `vllm/model_executor/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -29,7 +29,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -33,7 +33,7 @@
-from vllm.attention import Attention
+from vllm.attention.layer import Attention
diff -- vllm/model_executor/models/minicpm3.py
@@ -29,7 +29,7 @@
-from vllm.attention import Attention
+from vllm.attention.layer import Attention
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +1/-1; `vllm/model_executor/models/minicpm3.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29611 - [LoRA] Cleanup LoRA unused code

- Link: https://github.com/vllm-project/vllm/pull/29611
- Status/date: merged / 2025-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `39e63dec7c75`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +126/-173, 1002 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +0/-1 (1 lines); hunks: -568,7 +568,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP...; symbols: MiniCPMForCausalLM, __init__, touching `MiniCPMForCausalLM, __init__`; `vllm/model_executor/models/minicpm_eagle.py` modified +0/-1 (1 lines); hunks: -305,7 +305,6 @@ class EagleMiniCPMForCausalLM(nn.Module, SupportsLoRA, Suppo...; symbols: EagleMiniCPMForCausalLM, __init__, touching `EagleMiniCPMForCausalLM, __init__`; `vllm/model_executor/models/minicpmv.py` modified +0/-1 (1 lines); hunks: -1741,5 +1741,4 @@ def __new__(cls, *, vllm_config: VllmConfig, prefix: str =...; symbols: __new__, touching `__new__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +0/-1 (1 lines); hunks: -568,7 +568,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP...; symbols: MiniCPMForCausalLM, __init__
  - `vllm/model_executor/models/minicpm_eagle.py` modified +0/-1 (1 lines); hunks: -305,7 +305,6 @@ class EagleMiniCPMForCausalLM(nn.Module, SupportsLoRA, Suppo...; symbols: EagleMiniCPMForCausalLM, __init__
  - `vllm/model_executor/models/minicpmv.py` modified +0/-1 (1 lines); hunks: -1741,5 +1741,4 @@ def __new__(cls, *, vllm_config: VllmConfig, prefix: str =...; symbols: __new__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -568,7 +568,6 @@ class MiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP, SupportsEagle3):
-    embedding_padding_modules = ["lm_head"]
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -305,7 +305,6 @@ class EagleMiniCPMForCausalLM(nn.Module, SupportsLoRA, SupportsPP, SupportsEagle
-    embedding_padding_modules = ["lm_head"]
diff -- vllm/model_executor/models/minicpmv.py
@@ -1741,5 +1741,4 @@ def __new__(cls, *, vllm_config: VllmConfig, prefix: str = ""):
-        cls.embedding_padding_modules += instance_cls.embedding_padding_modules
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +0/-1; `vllm/model_executor/models/minicpm_eagle.py` modified +0/-1; `vllm/model_executor/models/minicpmv.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30170 - [Chore] Deprecate `SupportsMultiModal.merge_by_field_config`

- Link: https://github.com/vllm-project/vllm/pull/30170
- Status/date: merged / 2025-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `c46b932df2b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +23/-110, 568 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-2 (2 lines); hunks: -1003,8 +1003,6 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Sup...; symbols: MiniCPMVBaseModel, touching `MiniCPMVBaseModel`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-2 (2 lines); hunks: -1003,8 +1003,6 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, Sup...; symbols: MiniCPMVBaseModel
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1003,8 +1003,6 @@ class MiniCPMVBaseModel(nn.Module, SupportsMultiModal, SupportsPP):
-    merge_by_field_config = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30389 - Standardise `get_rope` to use `rope_parameters["partial_rotary_factor"]`, not `rotary_dim`

- Link: https://github.com/vllm-project/vllm/pull/30389
- Status/date: merged / 2025-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; associated commits `cf3eacfe58fa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 83 files, +238/-292, 1379 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +0/-1 (1 lines); hunks: -277,7 +277,6 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/minicpm3.py` modified +0/-1 (1 lines); hunks: -120,7 +120,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +0/-1 (1 lines); hunks: -277,7 +277,6 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/minicpm3.py` modified +0/-1 (1 lines); hunks: -120,7 +120,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -277,7 +277,6 @@ def __init__(
-            rotary_dim=self.head_dim,
diff -- vllm/model_executor/models/minicpm3.py
@@ -120,7 +120,6 @@ def __init__(
-            rotary_dim=self.qk_rope_head_dim,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +0/-1; `vllm/model_executor/models/minicpm3.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31223 - [Bugfix] Enable `dynamic_dims` for different embeds shape

- Link: https://github.com/vllm-project/vllm/pull/31223
- Status/date: merged / 2025-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `dd424571c8ed`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +3/-3, 27 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -139,7 +139,7 @@ class MiniCPMVImageEmbeddingInputs(TensorSchema):; symbols: MiniCPMVImageEmbeddingInputs, touching `MiniCPMVImageEmbeddingInputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -139,7 +139,7 @@ class MiniCPMVImageEmbeddingInputs(TensorSchema):; symbols: MiniCPMVImageEmbeddingInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -139,7 +139,7 @@ class MiniCPMVImageEmbeddingInputs(TensorSchema):
-        TensorShape("bn", "ns", "hs"),
+        TensorShape("bn", "ns", "hs", dynamic_dims={"ns"}),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31669 - [Misc][Model][Refactor] Pass the prefix into Linear layers

- Link: https://github.com/vllm-project/vllm/pull/31669
- Status/date: merged / 2026-01-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; associated commits `5708297e4e7f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +181/-40, 753 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +4/-0 (4 lines); hunks: -90,6 +90,7 @@ def __init__(; -108,6 +109,7 @@ def __init__(; symbols: __init__, _init_ffn_block, forward, touching `__init__, _init_ffn_block, forward`; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0 (1 lines); hunks: -108,6 +108,7 @@ def _init_ffn_block(self):; symbols: _init_ffn_block, forward, touching `_init_ffn_block, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +4/-0 (4 lines); hunks: -90,6 +90,7 @@ def __init__(; -108,6 +109,7 @@ def __init__(; symbols: __init__, _init_ffn_block, forward
  - `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0 (1 lines); hunks: -108,6 +108,7 @@ def _init_ffn_block(self):; symbols: _init_ffn_block, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -90,6 +90,7 @@ def __init__(
+        prefix: str = "",
@@ -108,6 +109,7 @@ def __init__(
+            prefix=f"{prefix}.gate",
@@ -352,13 +354,15 @@ def _init_ffn_block(self):
+                prefix=f"{self.prefix}.mlp",
+                prefix=f"{self.prefix}.mlp",
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -108,6 +108,7 @@ def _init_ffn_block(self):
+                prefix=f"{self.prefix}.mlp",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +4/-0; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32327 - [1/N] Reorganize multimodal processing code

- Link: https://github.com/vllm-project/vllm/pull/32327
- Status/date: merged / 2026-01-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `9ea07b41da16`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 76 files, +717/-670, 2419 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -71,7 +71,8; -80,7 +81,6.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -71,7 +71,8; -80,7 +81,6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -71,7 +71,8 @@
-from vllm.multimodal.processing import (
+from vllm.multimodal.processing import BaseDummyInputsBuilder
+from vllm.multimodal.processing.processor import (
@@ -80,7 +81,6 @@
-from vllm.multimodal.profiling import BaseDummyInputsBuilder
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32523 - [Model] Remove the unnecessary dtype conversion in MiniCPM

- Link: https://github.com/vllm-project/vllm/pull/32523
- Status/date: merged / 2026-01-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `fe36bf5e808d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +0/-3, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +0/-3 (3 lines); hunks: -300,10 +300,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +0/-3 (3 lines); hunks: -300,10 +300,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -300,10 +300,7 @@ def forward(
-        orig_dtype = q.dtype
-        q, k = q.float(), k.float()
-        q, k = q.to(orig_dtype), k.to(orig_dtype)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32663 - [4/N] Initialize MM components in context managers (M-P)

- Link: https://github.com/vllm-project/vllm/pull/32663
- Status/date: merged / 2026-01-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `fda3f03eb28c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +289/-352, 1037 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +20/-21 (41 lines); hunks: -1028,25 +1028,27 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; -1134,9 +1136,6 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: __init__, _process_multimodal_inputs, get_language_model, embed_multimodal, touching `__init__, _process_multimodal_inputs, get_language_model`; `vllm/model_executor/models/minicpmo.py` modified +5/-3 (8 lines); hunks: -553,9 +553,11 @@ def get_placeholder_str(cls, modality: str, i: int) -> str...; symbols: get_placeholder_str, __init__, init_audio_module, touching `get_placeholder_str, __init__, init_audio_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +20/-21 (41 lines); hunks: -1028,25 +1028,27 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; -1134,9 +1136,6 @@ def _process_multimodal_inputs(self, modalities: dict):; symbols: __init__, _process_multimodal_inputs, get_language_model, embed_multimodal
  - `vllm/model_executor/models/minicpmo.py` modified +5/-3 (8 lines); hunks: -553,9 +553,11 @@ def get_placeholder_str(cls, modality: str, i: int) -> str...; symbols: get_placeholder_str, __init__, init_audio_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1028,25 +1028,27 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.llm = self.init_llm(
-            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "llm")
-        )
-        self.vpm = self.init_vision_module(
-            config, quant_config, prefix=maybe_prefix(prefix, "vpm")
-        )
diff -- vllm/model_executor/models/minicpmo.py
@@ -553,9 +553,11 @@ def get_placeholder_str(cls, modality: str, i: int) -> str | None:
-        self.apm = self.init_audio_module(
-            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "apm")
-        )
+        with self._mark_tower_model(vllm_config, "audio"):
+            self.apm = self.init_audio_module(
+                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "apm")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +20/-21; `vllm/model_executor/models/minicpmo.py` modified +5/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32757 - [Model] Extend `collect_children` and `no_init_weights` contexts

- Link: https://github.com/vllm-project/vllm/pull/32757
- Status/date: merged / 2026-01-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `2b8a38b6d6be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +442/-255, 1162 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +4/-2 (6 lines); hunks: -1035,11 +1035,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +4/-2 (6 lines); hunks: -1035,11 +1035,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1035,11 +1035,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            self.vpm = vpm = self.init_vision_module(
+            self.vpm = self.init_vision_module(
-                vpm.embed_dim if self.version == (2, 0) else vpm.embeddings.embed_dim
+                self.vpm.embed_dim
+                if self.version == (2, 0)
+                else self.vpm.embeddings.embed_dim
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33063 - [Chore] Update type annotation of `input_ids` in model forward

- Link: https://github.com/vllm-project/vllm/pull/33063
- Status/date: merged / 2026-01-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `dcd80206b7a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 164 files, +243/-241, 2158 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +2/-2 (4 lines); hunks: -440,7 +440,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -620,7 +620,7 @@ def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ....; symbols: embed_input_ids, forward, get_eagle3_aux_hidden_state_layers, touching `embed_input_ids, forward, get_eagle3_aux_hidden_state_layers`; `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1147,7 +1147,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModal...; symbols: embed_multimodal, forward, touching `embed_multimodal, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +2/-2 (4 lines); hunks: -440,7 +440,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -620,7 +620,7 @@ def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ....; symbols: embed_input_ids, forward, get_eagle3_aux_hidden_state_layers
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1147,7 +1147,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModal...; symbols: embed_multimodal, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -440,7 +440,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
@@ -620,7 +620,7 @@ def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
diff -- vllm/model_executor/models/minicpmv.py
@@ -1147,7 +1147,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +2/-2; `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32064 - [5/N][Attention] Finish eliminating `vllm/attention` folder

- Link: https://github.com/vllm-project/vllm/pull/32064
- Status/date: merged / 2026-01-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; associated commits `a608b4c6c2b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 151 files, +585/-527, 2850 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +1/-1 (2 lines); hunks: -33,7 +33,6; -43,6 +42,7; `vllm/model_executor/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -29,9 +29,9.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +1/-1 (2 lines); hunks: -33,7 +33,6; -43,6 +42,7
  - `vllm/model_executor/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -29,9 +29,9
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -33,7 +33,6 @@
-from vllm.attention.layer import Attention
@@ -43,6 +42,7 @@
+from vllm.model_executor.layers.attention import Attention
diff -- vllm/model_executor/models/minicpm3.py
@@ -29,9 +29,9 @@
-from vllm.attention.layer import Attention
+from vllm.model_executor.layers.attention import Attention
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +1/-1; `vllm/model_executor/models/minicpm3.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33260 - [Refactor] Define MM data parser in processing info instead of processor itself

- Link: https://github.com/vllm-project/vllm/pull/33260
- Status/date: merged / 2026-01-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `51550179fc04`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +399/-347, 1284 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +9/-11 (20 lines); hunks: -557,6 +557,11 @@ def get_hf_processor(self, **kwargs: object):; -736,9 +741,6 @@ def get_dummy_mm_data(; symbols: get_hf_processor, get_image_processor, get_data_parser, get_model_version, touching `get_hf_processor, get_image_processor, get_data_parser`; `vllm/model_executor/models/minicpmo.py` modified +8/-10 (18 lines); hunks: -53,7 +53,6; -174,6 +173,12 @@ def _parse_audio_data(; symbols: _parse_audio_data, MiniCPMOProcessingInfo, get_data_parser, get_supported_mm_limits, touching `_parse_audio_data, MiniCPMOProcessingInfo, get_data_parser`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +9/-11 (20 lines); hunks: -557,6 +557,11 @@ def get_hf_processor(self, **kwargs: object):; -736,9 +741,6 @@ def get_dummy_mm_data(; symbols: get_hf_processor, get_image_processor, get_data_parser, get_model_version
  - `vllm/model_executor/models/minicpmo.py` modified +8/-10 (18 lines); hunks: -53,7 +53,6; -174,6 +173,12 @@ def _parse_audio_data(; symbols: _parse_audio_data, MiniCPMOProcessingInfo, get_data_parser, get_supported_mm_limits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -557,6 +557,11 @@ def get_hf_processor(self, **kwargs: object):
+    def get_data_parser(self):
+        return MiniCPMVMultiModalDataParser(
+            expected_hidden_size=self._get_expected_hidden_size(),
+        )
@@ -736,9 +741,6 @@ def get_dummy_mm_data(
-    def _get_data_parser(self) -> MultiModalDataParser:
diff -- vllm/model_executor/models/minicpmo.py
@@ -53,7 +53,6 @@
-    MultiModalDataParser,
@@ -174,6 +173,12 @@ def _parse_audio_data(
+    def get_data_parser(self):
+        return MiniCPMOMultiModalDataParser(
+            target_sr=self.get_default_audio_sampling_rate(),
+            expected_hidden_size=self._get_expected_hidden_size(),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +9/-11; `vllm/model_executor/models/minicpmo.py` modified +8/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33310 - [Chore] Remove `use_data_parallel` kwargs from ViT implementation

- Link: https://github.com/vllm-project/vllm/pull/33310
- Status/date: merged / 2026-01-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `5400014d55b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +36/-89, 686 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-4 (4 lines); hunks: -1337,7 +1337,6 @@ def init_vision_module(; -1430,7 +1429,6 @@ def init_vision_module(; symbols: init_vision_module, touching `init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-4 (4 lines); hunks: -1337,7 +1337,6 @@ def init_vision_module(; -1430,7 +1429,6 @@ def init_vision_module(; symbols: init_vision_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1337,7 +1337,6 @@ def init_vision_module(
-            use_data_parallel=self.use_data_parallel,
@@ -1430,7 +1429,6 @@ def init_vision_module(
-            use_data_parallel=self.use_data_parallel,
@@ -1528,7 +1526,6 @@ def init_vision_module(
-            use_data_parallel=self.use_data_parallel,
@@ -1626,7 +1623,6 @@ def init_vision_module(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33408 - [Refactor] Move MM data parsing outside processor

- Link: https://github.com/vllm-project/vllm/pull/33408
- Status/date: merged / 2026-01-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `88c3e114d8f5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +228/-139, 959 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +4/-2 (6 lines); hunks: -767,7 +767,8 @@ def process_images(; -793,7 +794,8 @@ def process_videos(; symbols: process_images, process_videos, touching `process_images, process_videos`; `vllm/model_executor/models/minicpmo.py` modified +2/-1 (3 lines); hunks: -300,7 +300,8 @@ def process_audios(; symbols: process_audios, touching `process_audios`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +4/-2 (6 lines); hunks: -767,7 +767,8 @@ def process_images(; -793,7 +794,8 @@ def process_videos(; symbols: process_images, process_videos
  - `vllm/model_executor/models/minicpmo.py` modified +2/-1 (3 lines); hunks: -300,7 +300,8 @@ def process_audios(; symbols: process_audios
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -767,7 +767,8 @@ def process_images(
-        parsed_images = self.data_parser.parse_mm_data({"image": images}).get_items(
+        mm_items = self.info.parse_mm_data({"image": images}, validate=False)
+        parsed_images = mm_items.get_items(
@@ -793,7 +794,8 @@ def process_videos(
-        parsed_videos = self.data_parser.parse_mm_data({"video": videos}).get_items(
+        mm_items = self.info.parse_mm_data({"video": videos}, validate=False)
diff -- vllm/model_executor/models/minicpmo.py
@@ -300,7 +300,8 @@ def process_audios(
-        parsed_audios = self.data_parser.parse_mm_data({"audio": audios}).get_items(
+        mm_items = self.info.parse_mm_data({"audio": audios}, validate=False)
+        parsed_audios = mm_items.get_items(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +4/-2; `vllm/model_executor/models/minicpmo.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33431 - [Model] Support MiniCPM-o 4.5

- Link: https://github.com/vllm-project/vllm/pull/33431
- Status/date: merged / 2026-02-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `4707f7ebb4f1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +86/-7, 118 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +86/-7 (93 lines); hunks: -64,6 +64,7; -197,7 +198,9 @@ def get_audio_placeholder(; symbols: get_audio_placeholder, get_default_audio_pool_step, get_default_audio_sampling_rate, forward, touching `get_audio_placeholder, get_default_audio_pool_step, get_default_audio_sampling_rate`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +86/-7 (93 lines); hunks: -64,6 +64,7; -197,7 +198,9 @@ def get_audio_placeholder(; symbols: get_audio_placeholder, get_default_audio_pool_step, get_default_audio_sampling_rate, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -64,6 +64,7 @@
+    MiniCPMV4_5,
@@ -197,7 +198,9 @@ def get_audio_placeholder(
-        return 2
+        hf_config = self.get_hf_config()
+        # MiniCPM-o 4.5 uses pool_step=5, older versions use 2
+        return getattr(hf_config, "audio_pool_step", 2)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +86/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34126 - Add flagos in MiniCPM-o

- Link: https://github.com/vllm-project/vllm/pull/34126
- Status/date: merged / 2026-02-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `e042d7e685da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +42/-0, 56 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +42/-0 (42 lines); hunks: -24,6 +24,7; -75,6 +76,47; symbols: MiniCPMOAudioFeatureInputs, touching `MiniCPMOAudioFeatureInputs`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +42/-0 (42 lines); hunks: -24,6 +24,7; -75,6 +76,47; symbols: MiniCPMOAudioFeatureInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -24,6 +24,7 @@
+import os
@@ -75,6 +76,47 @@
+if os.getenv("USE_FLAGOS") == "1":
+    import flag_gems
+    FLAG_GEMS_CONFIG = [
+        "sort",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +42/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34330 - [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder`

- Link: https://github.com/vllm-project/vllm/pull/34330
- Status/date: merged / 2026-02-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `0ab06100f469`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 72 files, +131/-27, 784 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +1/-0 (1 lines); hunks: -302,6 +302,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`; `vllm/model_executor/models/minicpmv.py` modified +1/-0 (1 lines); hunks: -708,6 +708,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +1/-0 (1 lines); hunks: -302,6 +302,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
  - `vllm/model_executor/models/minicpmv.py` modified +1/-0 (1 lines); hunks: -708,6 +708,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -302,6 +302,7 @@ def get_dummy_mm_data(
+        mm_processor_kwargs: Mapping[str, object] | None = None,
diff -- vllm/model_executor/models/minicpmv.py
@@ -708,6 +708,7 @@ def get_dummy_mm_data(
+        mm_processor_kwargs: Mapping[str, object] | None = None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +1/-0; `vllm/model_executor/models/minicpmv.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34344 - [Model Bash][DeepSeekR1] Remove Shared Expert Clone

- Link: https://github.com/vllm-project/vllm/pull/34344
- Status/date: merged / 2026-02-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `4685a630a293`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +11/-13, 68 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +1/-1 (2 lines); hunks: -175,7 +175,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +1/-1 (2 lines); hunks: -175,7 +175,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -175,7 +175,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-            hidden_states, self.ws, self.w2s, topk_weights, topk_ids, inplace=True
+            hidden_states, self.ws, self.w2s, topk_weights, topk_ids, inplace=False
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35025 - [Refactor] Simplify dummy data generation

- Link: https://github.com/vllm-project/vllm/pull/35025
- Status/date: merged / 2026-02-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `987506bca63d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 78 files, +282/-367, 1791 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +5/-4 (9 lines); hunks: -301,20 +301,21 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`; `vllm/model_executor/models/minicpmv.py` modified +3/-4 (7 lines); hunks: -707,8 +707,7 @@ def get_dummy_mm_data(; -719,8 +718,8 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +5/-4 (9 lines); hunks: -301,20 +301,21 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
  - `vllm/model_executor/models/minicpmv.py` modified +3/-4 (7 lines); hunks: -707,8 +707,7 @@ def get_dummy_mm_data(; -719,8 +718,8 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -301,20 +301,21 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions] | None = None,
-        mm_processor_kwargs: Mapping[str, object] | None = None,
+        mm_options: Mapping[str, BaseDummyOptions],
-        audio_overrides = mm_options.get("audio") if mm_options else None
+        audio_overrides = mm_options.get("audio")
-                length=audio_len, num_audios=num_audios, overrides=audio_overrides
diff -- vllm/model_executor/models/minicpmv.py
@@ -707,8 +707,7 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions] | None = None,
-        mm_processor_kwargs: Mapping[str, object] | None = None,
+        mm_options: Mapping[str, BaseDummyOptions],
@@ -719,8 +718,8 @@ def get_dummy_mm_data(
-        image_overrides = mm_options.get("image") if mm_options else None
-        video_overrides = mm_options.get("video") if mm_options else None
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +5/-4; `vllm/model_executor/models/minicpmv.py` modified +3/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34127 - fix minicpmo4.5: fix attn_mask in vit attn && fix resampler pos_emb i…

- Link: https://github.com/vllm-project/vllm/pull/34127
- Status/date: merged / 2026-03-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `bfdb512f1111`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +69/-7, 146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -387,8 +387,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -387,8 +387,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -387,8 +387,8 @@ def forward(
-        k = x
-        v = x + pos_embed_2d
+        k = x + pos_embed_2d
+        v = x
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36206 - [CI][MM] Gate vision encoder attention mask to MiniCPM only, fixing Aria regression

- Link: https://github.com/vllm-project/vllm/pull/36206
- Status/date: merged / 2026-03-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `2a00d3241f2c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +13/-1, 66 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +4/-0 (4 lines); hunks: -1336,6 +1336,7 @@ def init_vision_module(; -1428,6 +1429,7 @@ def init_vision_module(; symbols: init_vision_module, touching `init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +4/-0 (4 lines); hunks: -1336,6 +1336,7 @@ def init_vision_module(; -1428,6 +1429,7 @@ def init_vision_module(; symbols: init_vision_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1336,6 +1336,7 @@ def init_vision_module(
+            apply_encoder_attention_mask=True,
@@ -1428,6 +1429,7 @@ def init_vision_module(
+            apply_encoder_attention_mask=True,
@@ -1525,6 +1527,7 @@ def init_vision_module(
+            apply_encoder_attention_mask=True,
@@ -1622,6 +1625,7 @@ def init_vision_module(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36751 - fix(minicpmv): fix audio inference by handling meta device in init_re…

- Link: https://github.com/vllm-project/vllm/pull/36751
- Status/date: merged / 2026-03-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `4286cc5ec24c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +10/-8, 32 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +10/-8 (18 lines); hunks: -1453,10 +1453,11 @@ def init_resampler(; -1649,10 +1650,11 @@ def init_resampler(; symbols: init_resampler, get_vision_hidden_states, touching `init_resampler, get_vision_hidden_states`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +10/-8 (18 lines); hunks: -1453,10 +1453,11 @@ def init_resampler(; -1649,10 +1650,11 @@ def init_resampler(; symbols: init_resampler, get_vision_hidden_states
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1453,10 +1453,11 @@ def init_resampler(
-        return resampler.to(
-            device=current_platform.device_type, dtype=torch.get_default_dtype()
-        )
+        target_device = current_platform.device_type
+        target_dtype = torch.get_default_dtype()
+        if any(p.is_meta for p in resampler.parameters()):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +10/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36063 - [Refactor] Consolidate SupportsEagle

- Link: https://github.com/vllm-project/vllm/pull/36063
- Status/date: merged / 2026-03-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `8b346309a5ef`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +229/-235, 1149 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +15/-17 (32 lines); hunks: -63,7 +63,13; -391,7 +397,7 @@ def forward(; symbols: forward, MiniCPMModel, __init__, touching `forward, MiniCPMModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +15/-17 (32 lines); hunks: -63,7 +63,13; -391,7 +397,7 @@ def forward(; symbols: forward, MiniCPMModel, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -63,7 +63,13 @@
-from .interfaces import SupportsEagle3, SupportsLoRA, SupportsPP
+from .interfaces import (
+    EagleModelMixin,
+    SupportsEagle,
+    SupportsEagle3,
+    SupportsLoRA,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +15/-17
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35182 - [Misc] Reorganize inputs

- Link: https://github.com/vllm-project/vllm/pull/35182
- Status/date: merged / 2026-03-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `ba2f0acc2d69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 142 files, +1212/-1342, 6002 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +1/-2 (3 lines); hunks: -41,17 +41,16; `vllm/model_executor/models/minicpmv.py` modified +1/-2 (3 lines); hunks: -41,6 +41,7; -54,7 +55,6.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +1/-2 (3 lines); hunks: -41,17 +41,16
  - `vllm/model_executor/models/minicpmv.py` modified +1/-2 (3 lines); hunks: -41,6 +41,7; -54,7 +55,6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -41,17 +41,16 @@
+from vllm.inputs import ModalityData, MultiModalDataDict
-    MultiModalDataDict,
-    ModalityData,
diff -- vllm/model_executor/models/minicpmv.py
@@ -41,6 +41,7 @@
+from vllm.inputs import ModalityData, MultiModalDataDict
@@ -54,7 +55,6 @@
-    MultiModalDataDict,
@@ -64,7 +64,6 @@
-    ModalityData,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +1/-2; `vllm/model_executor/models/minicpmv.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39862 - fix online fp8 for MiniCPM models

- Link: https://github.com/vllm-project/vllm/pull/39862
- Status/date: merged / 2026-04-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `29e5d1020506`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +27/-24, 124 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +27/-24 (51 lines); hunks: -1050,9 +1050,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; -1171,7 +1179,9 @@ def compute_logits(; symbols: __init__, _ensure_resampler_device, _parse_and_validate_vision_input, compute_logits, touching `__init__, _ensure_resampler_device, _parse_and_validate_vision_input`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +27/-24 (51 lines); hunks: -1050,9 +1050,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; -1171,7 +1179,9 @@ def compute_logits(; symbols: __init__, _ensure_resampler_device, _parse_and_validate_vision_input, compute_logits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1050,9 +1050,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+            self._resampler_moved = False
+    def _ensure_resampler_device(self) -> None:
+        if self._resampler_moved:
+            return
+        # Only move device, DO NOT touch dtype (fp8 quant needs its own dtype)
+        self.resampler.to(current_platform.device_type)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +27/-24
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30566 - Update to transformers v5

- Link: https://github.com/vllm-project/vllm/pull/30566
- Status/date: merged / 2026-04-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `03f8d3a548ce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +445/-115, 1409 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +11/-0 (11 lines); hunks: -1,7 +1,10; -10,6 +13,14; `vllm/model_executor/models/gemma4_mm.py` modified +36/-15 (51 lines); hunks: -125,8 +125,12 @@ class Gemma4AudioInputs(TensorSchema):; -505,6 +509,8 @@ def _call_hf_processor(; symbols: Gemma4AudioInputs, _call_hf_processor, touching `Gemma4AudioInputs, _call_hf_processor`; `vllm/tokenizers/registry.py` modified +34/-1 (35 lines); hunks: -1,5 +1,6; -10,6 +11,7; symbols: get_tokenizer, touching `get_tokenizer`; `vllm/model_executor/model_loader/gguf_loader.py` modified +12/-0 (12 lines); hunks: -265,12 +265,24 @@ def find_hf_name_in_tensor_map(hf_name: str) -> str | None:; symbols: find_hf_name_in_tensor_map, touching `find_hf_name_in_tensor_map`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +11/-0 (11 lines); hunks: -1,7 +1,10; -10,6 +13,14
  - `vllm/model_executor/models/gemma4_mm.py` modified +36/-15 (51 lines); hunks: -125,8 +125,12 @@ class Gemma4AudioInputs(TensorSchema):; -505,6 +509,8 @@ def _call_hf_processor(; symbols: Gemma4AudioInputs, _call_hf_processor
  - `vllm/tokenizers/registry.py` modified +34/-1 (35 lines); hunks: -1,5 +1,6; -10,6 +11,7; symbols: get_tokenizer
  - `vllm/model_executor/model_loader/gguf_loader.py` modified +12/-0 (12 lines); hunks: -265,12 +265,24 @@ def find_hf_name_in_tensor_map(hf_name: str) -> str | None:; symbols: find_hf_name_in_tensor_map
  - `vllm/model_executor/models/transformers/base.py` modified +5/-0 (5 lines); hunks: -275,6 +275,11 @@ def _decorate_cls_for_torch_compile(; symbols: _decorate_cls_for_torch_compile, SupportTorchCompileWrapper, in
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -1,7 +1,10 @@
+from importlib.metadata import version
+from packaging.version import Version
@@ -10,6 +13,14 @@
+pytestmark = pytest.mark.skipif(
+    Version("5.0") <= Version(version("transformers")),
+    reason=(
diff -- vllm/model_executor/models/gemma4_mm.py
@@ -125,8 +125,12 @@ class Gemma4AudioInputs(TensorSchema):
-    input_features_padded: Annotated[torch.Tensor, TensorShape("bn", "s", "f")]
-    input_features_mask: Annotated[torch.Tensor, TensorShape("bn", "s")]
+    input_features_padded: Annotated[
+        torch.Tensor, TensorShape("bn", "s", "f", dynamic_dims={"s"})
+    ]
+    input_features_mask: Annotated[
diff -- vllm/tokenizers/registry.py
@@ -1,5 +1,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +11/-0
  - runtime: `vllm/model_executor/models/gemma4_mm.py` modified +36/-15; `vllm/tokenizers/registry.py` modified +34/-1; `vllm/model_executor/model_loader/gguf_loader.py` modified +12/-0; `vllm/model_executor/models/transformers/base.py` modified +5/-0; `vllm/model_executor/models/musicflamingo.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42266 - [CI/Build] Reduce LoRA model tests.

- Link: https://github.com/vllm-project/vllm/pull/42266
- Status/date: merged / 2026-05-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `05d610e5cdb7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +50/-31, 255 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +3/-0 (3 lines); hunks: -68,6 +68,9 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; symbols: do_sample, test_minicpmv_lora, touching `do_sample, test_minicpmv_lora`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +3/-0 (3 lines); hunks: -68,6 +68,9 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; symbols: do_sample, test_minicpmv_lora
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -68,6 +68,9 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) -> list[str]:
+@pytest.mark.skipif(
+    current_platform.is_cuda_alike(), reason="Skipping to avoid redundant model tests"
+)
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41254 - [Model] Support MiniCPM-V 4.6

- Link: https://github.com/vllm-project/vllm/pull/41254
- Status/date: merged / 2026-05-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `7a9cc5e7f0cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +1302/-5, 1379 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` added +1205/-0 (1205 lines); hunks: -0,0 +1,1205; symbols: _minicpmv4_6_field_config, MiniCPMV4_6MultiModalProcessor, _resolve_downsample_mode, get_image_prompt_texts, touching `_minicpmv4_6_field_config, MiniCPMV4_6MultiModalProcessor, _resolve_downsample_mode`; `vllm/model_executor/models/minicpmv.py` modified +88/-5 (93 lines); hunks: -546,8 +546,9 @@ def get_hf_processor(self, **kwargs: object):; -585,6 +586,50 @@ def get_slice_image_placeholder(; symbols: get_hf_processor, get_slice_image_placeholder, get_num_image_tokens, _base_call_hf_processor, touching `get_hf_processor, get_slice_image_placeholder, get_num_image_tokens`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` added +1205/-0 (1205 lines); hunks: -0,0 +1,1205; symbols: _minicpmv4_6_field_config, MiniCPMV4_6MultiModalProcessor, _resolve_downsample_mode, get_image_prompt_texts
  - `vllm/model_executor/models/minicpmv.py` modified +88/-5 (93 lines); hunks: -546,8 +546,9 @@ def get_hf_processor(self, **kwargs: object):; -585,6 +586,50 @@ def get_slice_image_placeholder(; symbols: get_hf_processor, get_slice_image_placeholder, get_num_image_tokens, _base_call_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -0,0 +1,1205 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only MiniCPM-V 4.6 model (MiniCPMV4_6ForConditionalGeneration)."""
+from collections.abc import Iterable, Mapping
+from typing import Any
+import torch
diff -- vllm/model_executor/models/minicpmv.py
@@ -546,8 +546,9 @@ def get_hf_processor(self, **kwargs: object):
-        for attr in ("mean", "std"):
-            val = getattr(image_processor, attr)
+        # transformers v5+ renamed `mean`/`std` -> `image_mean`/`image_std`
+        for attr in ("mean", "std", "image_mean", "image_std"):
+            val = getattr(image_processor, attr, None)
@@ -585,6 +586,50 @@ def get_slice_image_placeholder(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` added +1205/-0; `vllm/model_executor/models/minicpmv.py` modified +88/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43213 - [Model] Fix MiniCPM-V 4.6 vit_merger qkv weight loading

- Link: https://github.com/vllm-project/vllm/pull/43213
- Status/date: merged / 2026-05-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `fa1ff88b3145`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +28/-0, 42 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +28/-0 (28 lines); hunks: -23,6 +23,7; -590,6 +591,33 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; symbols: forward, load_weights, MiniCPMV4_6ViTWindowAttentionMerger, __init__, touching `forward, load_weights, MiniCPMV4_6ViTWindowAttentionMerger`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +28/-0 (28 lines); hunks: -23,6 +23,7; -590,6 +591,33 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; symbols: forward, load_weights, MiniCPMV4_6ViTWindowAttentionMerger, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -23,6 +23,7 @@
+from vllm.model_executor.model_loader.weight_utils import default_weight_loader
@@ -590,6 +591,33 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+        stacked_params_mapping = [
+            ("qkv_proj", "q_proj", "q"),
+            ("qkv_proj", "k_proj", "k"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +28/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43194 - [Bugfix] fix device mismatch in MiniCPM-o-4_5 resampler

- Link: https://github.com/vllm-project/vllm/pull/43194
- Status/date: merged / 2026-05-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `f815c9995491`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +3/-1 (4 lines); hunks: -378,7 +378,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +3/-1 (4 lines); hunks: -378,7 +378,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -378,7 +378,9 @@ def forward(
-                self.pos_embed[:tgt_h, :tgt_w, :].reshape((tgt_h * tgt_w, -1)).to(dtype)
+                self.pos_embed[:tgt_h, :tgt_w, :]
+                .reshape((tgt_h * tgt_w, -1))
+                .to(device=device, dtype=dtype)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43175 - [Frontend] Add MiniCPM5 XML tool call parser

- Link: https://github.com/vllm-project/vllm/pull/43175
- Status/date: merged / 2026-05-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_minicpm5xml_tool_parser.py`, `vllm/tool_parsers/minicpm5xml_tool_parser.py`; associated commits `683033d4ba60`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +1553/-0, 1562 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/minicpm5xml_tool_parser.py` added +814/-0 (814 lines); hunks: -0,0 +1,814; symbols: _normalize_model_output, _strip_thinking_content, _streaming_args_snapshot, _streaming_args_diff, touching `_normalize_model_output, _strip_thinking_content, _streaming_args_snapshot`; `tests/tool_parsers/test_minicpm5xml_tool_parser.py` added +735/-0 (735 lines); hunks: -0,0 +1,735; symbols: _tool, make_tools_weather, make_tools_sum, make_tools_no_required, touching `_tool, make_tools_weather, make_tools_sum`.
- Code diff details:
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` added +814/-0 (814 lines); hunks: -0,0 +1,814; symbols: _normalize_model_output, _strip_thinking_content, _streaming_args_snapshot, _streaming_args_diff
  - `tests/tool_parsers/test_minicpm5xml_tool_parser.py` added +735/-0 (735 lines); hunks: -0,0 +1,735; symbols: _tool, make_tools_weather, make_tools_sum, make_tools_no_required
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/minicpm5xml_tool_parser.py
@@ -0,0 +1,814 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import ast
+import json
+from collections.abc import Sequence
+from typing import Any
diff -- tests/tool_parsers/test_minicpm5xml_tool_parser.py
@@ -0,0 +1,735 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# ruff: noqa: E501
+import json
+import random
+from unittest.mock import MagicMock
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` added +814/-0
  - tests: `tests/tool_parsers/test_minicpm5xml_tool_parser.py` added +735/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43727 - [MoE] Remove inplace fused experts mechanism

- Link: https://github.com/vllm-project/vllm/pull/43727
- Status/date: merged / 2026-05-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `2d2c660104ee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +11/-237, 853 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +1/-1 (2 lines); hunks: -181,7 +181,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +1/-1 (2 lines); hunks: -181,7 +181,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -181,7 +181,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-            hidden_states, self.ws, self.w2s, topk_weights, topk_ids, inplace=False
+            hidden_states, self.ws, self.w2s, topk_weights, topk_ids
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38053 - [BugFix] Fix TypeError in MiniCPM-O audio feature unpadding

- Link: https://github.com/vllm-project/vllm/pull/38053
- Status/date: merged / 2026-06-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `279d25f5cbc8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +71/-4, 93 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +71/-4 (75 lines); hunks: -173,9 +173,64 @@ class MiniCPMOAudioEmbeddingInputs(TensorSchema):; -364,11 +419,23 @@ def process_audios(; symbols: MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, process_audios, touching `MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, process_audios`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +71/-4 (75 lines); hunks: -173,9 +173,64 @@ class MiniCPMOAudioEmbeddingInputs(TensorSchema):; -364,11 +419,23 @@ def process_audios(; symbols: MiniCPMOAudioEmbeddingInputs, _minicpmo_field_config, process_audios
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -173,9 +173,64 @@ class MiniCPMOAudioEmbeddingInputs(TensorSchema):
+    audio_features = hf_inputs.get("audio_features")
+    audio_feature_lens = hf_inputs.get("audio_feature_lens")
+    # For multi-chunk audio (>30s), audio_features has one item per chunk
+    # (total_chunks) while audio_feature_lens has one item per audio (N).
+    # Use flat to group audio_features by audio so both fields
+    # share the same batch size (N).
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +71/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44282 - [Bugfix] Vendor MiniCPMV/MiniCPMO processors to unblock Transformers v5

- Link: https://github.com/vllm-project/vllm/pull/44282
- Status/date: merged / 2026-06-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/transformers_utils/processors/minicpmo.py`, `vllm/transformers_utils/processors/minicpmv.py`; associated commits `0bdfd5eb843a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +965/-16, 1054 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/processors/minicpmo.py` added +603/-0 (603 lines); hunks: -0,0 +1,603; symbols: for, MiniCPMOProcessor, __init__, _safe_get_token_id, touching `for, MiniCPMOProcessor, __init__`; `vllm/transformers_utils/processors/minicpmv.py` added +314/-0 (314 lines); hunks: -0,0 +1,314; symbols: for, MiniCPMVProcessor, __init__, __call__, touching `for, MiniCPMVProcessor, __init__`; `vllm/model_executor/models/minicpmo.py` modified +36/-1 (37 lines); hunks: -26,7 +26,7; -75,6 +75,9; symbols: _parse_audio_data, MiniCPMOProcessingInfo, get_hf_processor, get_data_parser, touching `_parse_audio_data, MiniCPMOProcessingInfo, get_hf_processor`; `vllm/model_executor/models/minicpmv.py` modified +8/-0 (8 lines); hunks: -545,6 +545,14 @@ def get_hf_config(self):; symbols: get_hf_config, get_hf_processor, touching `get_hf_config, get_hf_processor`.
- Code diff details:
  - `vllm/transformers_utils/processors/minicpmo.py` added +603/-0 (603 lines); hunks: -0,0 +1,603; symbols: for, MiniCPMOProcessor, __init__, _safe_get_token_id
  - `vllm/transformers_utils/processors/minicpmv.py` added +314/-0 (314 lines); hunks: -0,0 +1,314; symbols: for, MiniCPMVProcessor, __init__, __call__
  - `vllm/model_executor/models/minicpmo.py` modified +36/-1 (37 lines); hunks: -26,7 +26,7; -75,6 +75,9; symbols: _parse_audio_data, MiniCPMOProcessingInfo, get_hf_processor, get_data_parser
  - `vllm/model_executor/models/minicpmv.py` modified +8/-0 (8 lines); hunks: -545,6 +545,14 @@ def get_hf_config(self):; symbols: get_hf_config, get_hf_processor
  - `tests/lora/test_minicpmv_tp.py` modified +0/-11 (11 lines); hunks: -1,10 +1,7; -13,14 +10,6
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/minicpmo.py
@@ -0,0 +1,603 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# coding=utf-8
+# Copyright 2025 The OpenBMB Team. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
diff -- vllm/transformers_utils/processors/minicpmv.py
@@ -0,0 +1,314 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2024 The HuggingFace Inc. team.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
diff -- vllm/model_executor/models/minicpmo.py
@@ -26,7 +26,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/processors/minicpmo.py` added +603/-0; `vllm/transformers_utils/processors/minicpmv.py` added +314/-0; `vllm/model_executor/models/minicpmo.py` modified +36/-1; `vllm/model_executor/models/minicpmv.py` modified +8/-0
  - tests: `tests/lora/test_minicpmv_tp.py` modified +0/-11
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44346 - [Refactor] Suppress SyntaxWarning from ast.literal_eval in tool parsers

- Link: https://github.com/vllm-project/vllm/pull/44346
- Status/date: merged / 2026-06-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/minicpm5xml_tool_parser.py`; associated commits `e3e132d2dd99`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +20/-15, 178 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +2/-3 (5 lines); hunks: -1,7 +1,6; -28,7 +27,7; symbols: _parse_arguments, touching `_parse_arguments`.
- Code diff details:
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +2/-3 (5 lines); hunks: -1,7 +1,6; -28,7 +27,7; symbols: _parse_arguments
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/minicpm5xml_tool_parser.py
@@ -1,7 +1,6 @@
-import ast
@@ -28,7 +27,7 @@
-from vllm.tool_parsers.utils import partial_tag_overlap
+from vllm.tool_parsers.utils import partial_tag_overlap, safe_literal_eval
@@ -116,7 +115,7 @@ def _parse_arguments(json_value: str) -> tuple[Any, bool]:
-            parsed_value = ast.literal_eval(json_value)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/minicpm5xml_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44509 - [Bugfix] MiniCPM-V-4.6 video inference crash: placeholder count mismatches visual embedding count

- Link: https://github.com/vllm-project/vllm/pull/44509
- Status/date: merged / 2026-06-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `3dbb4e0acef5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +60/-2, 118 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +52/-1 (53 lines); hunks: -5,7 +5,9; -30,7 +32,7; symbols: process_videos, _get_prompt_updates, get_image_replacement, get_video_replacement, touching `process_videos, _get_prompt_updates, get_image_replacement`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +52/-1 (53 lines); hunks: -5,7 +5,9; -30,7 +32,7; symbols: process_videos, _get_prompt_updates, get_image_replacement, get_video_replacement
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -5,7 +5,9 @@
+import numpy as np
+from PIL import Image as PILImage
@@ -30,7 +32,7 @@
-from vllm.multimodal.parse import ImageProcessorItems, VideoProcessorItems
+from vllm.multimodal.parse import ImageProcessorItems, ImageSize, VideoProcessorItems
@@ -239,12 +241,34 @@ def process_videos(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +52/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44609 - Support MiniCPMV batched preprocessing

- Link: https://github.com/vllm-project/vllm/pull/44609
- Status/date: merged / 2026-06-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/transformers_utils/processors/minicpmv.py`; associated commits `7f003a1285af`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +63/-56, 171 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/processors/minicpmv.py` modified +63/-56 (119 lines); hunks: -72,8 +72,8 @@ def __call__(; -194,7 +194,7 @@ def _convert(self, input_str, max_inp_length: int | None = N...; symbols: __call__, _convert, _convert_images_texts_to_inputs, model_input_names, touching `__call__, _convert, _convert_images_texts_to_inputs`.
- Code diff details:
  - `vllm/transformers_utils/processors/minicpmv.py` modified +63/-56 (119 lines); hunks: -72,8 +72,8 @@ def __call__(; -194,7 +194,7 @@ def _convert(self, input_str, max_inp_length: int | None = N...; symbols: __call__, _convert, _convert_images_texts_to_inputs, model_input_names
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/minicpmv.py
@@ -72,8 +72,8 @@ def __call__(
-        Only single-sample input is currently supported; batched input is
-        coming soon. ``images`` is forwarded to the underlying image
+        Batched inputs are supported following the upstream MiniCPM-V
+        processor flow. ``images`` is forwarded to the underlying image
@@ -194,7 +194,7 @@ def _convert(self, input_str, max_inp_length: int | None = None):
-        return input_ids.unsqueeze(0), image_bounds
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/processors/minicpmv.py` modified +63/-56
- Risk and verification: Runtime changes concentrate in `vllm/transformers_utils/processors/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43844 - [Bugfix][MiniCPM-o] Fix cuda/cpu device mismatch in Resampler2_5 pos_embed

- Link: https://github.com/vllm-project/vllm/pull/43844
- Status/date: merged / 2026-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `e6fc848d4ff2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +3/-1 (4 lines); hunks: -217,7 +217,9 @@ def forward(self, x: torch.Tensor, tgt_sizes: torch.Tensor)...; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +3/-1 (4 lines); hunks: -217,7 +217,9 @@ def forward(self, x: torch.Tensor, tgt_sizes: torch.Tensor)...; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -217,7 +217,9 @@ def forward(self, x: torch.Tensor, tgt_sizes: torch.Tensor) -> torch.Tensor:
-                self.pos_embed[:tgt_h, :tgt_w, :].reshape((tgt_h * tgt_w, -1)).to(dtype)
+                self.pos_embed[:tgt_h, :tgt_w, :]
+                .reshape((tgt_h * tgt_w, -1))
+                .to(device=device, dtype=dtype)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44980 - [Bugfix] minicpmv46 missing version

- Link: https://github.com/vllm-project/vllm/pull/44980
- Status/date: merged / 2026-06-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`, `vllm/transformers_utils/processors/minicpmo.py`, `vllm/transformers_utils/processors/minicpmv.py`; associated commits `aa1df36c5316`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +32/-2, 55 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +20/-0 (20 lines); hunks: -424,6 +424,26 @@ class MiniCPMV4_6ProcessingInfo(MiniCPMVProcessingInfo):; symbols: MiniCPMV4_6ProcessingInfo, get_hf_config, get_hf_processor, _get_expected_hidden_size, touching `MiniCPMV4_6ProcessingInfo, get_hf_config, get_hf_processor`; `vllm/transformers_utils/processors/minicpmo.py` modified +6/-1 (7 lines); hunks: -64,7 +64,12 @@ def __init__(; symbols: __init__, _safe_get_token_id, touching `__init__, _safe_get_token_id`; `vllm/transformers_utils/processors/minicpmv.py` modified +6/-1 (7 lines); hunks: -58,7 +58,12 @@ class MiniCPMVProcessor(ProcessorMixin):; symbols: MiniCPMVProcessor, __init__, __call__, touching `MiniCPMVProcessor, __init__, __call__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +20/-0 (20 lines); hunks: -424,6 +424,26 @@ class MiniCPMV4_6ProcessingInfo(MiniCPMVProcessingInfo):; symbols: MiniCPMV4_6ProcessingInfo, get_hf_config, get_hf_processor, _get_expected_hidden_size
  - `vllm/transformers_utils/processors/minicpmo.py` modified +6/-1 (7 lines); hunks: -64,7 +64,12 @@ def __init__(; symbols: __init__, _safe_get_token_id
  - `vllm/transformers_utils/processors/minicpmv.py` modified +6/-1 (7 lines); hunks: -58,7 +58,12 @@ class MiniCPMVProcessor(ProcessorMixin):; symbols: MiniCPMVProcessor, __init__, __call__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -424,6 +424,26 @@ class MiniCPMV4_6ProcessingInfo(MiniCPMVProcessingInfo):
+    def get_hf_processor(self, **kwargs: object):
+        # MiniCPM-V 4.6 keeps the native transformers MiniCPMV4_6Processor:
+        # this model has its own image/video handling and prompt-update logic
+        # below, so it does not need (and is incompatible with) the vendored
+        # MiniCPMVProcessor used by 2.x/4.0/4.5, whose __init__ assumes a
+        # legacy `image_processor.version` attribute that 4.6 no longer has.
diff -- vllm/transformers_utils/processors/minicpmo.py
@@ -64,7 +64,12 @@ def __init__(
-        self.version = image_processor.version
+        # Mirror the MiniCPMVProcessor guard: newer (transformers v5.7+)
+        # MiniCPM image processors may drop the legacy `version` attribute,
+        # so fall back to None instead of hard-crashing. `version` only
+        # special-cases the 2.5 tokenization path; other values take the
+        # default branch.
diff -- vllm/transformers_utils/processors/minicpmv.py
@@ -58,7 +58,12 @@ class MiniCPMVProcessor(ProcessorMixin):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +20/-0; `vllm/transformers_utils/processors/minicpmo.py` modified +6/-1; `vllm/transformers_utils/processors/minicpmv.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`, `vllm/transformers_utils/processors/minicpmo.py`, `vllm/transformers_utils/processors/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45244 - minicpmv4_6: fix ImageSize (W,H) order for placeholder token calculation

- Link: https://github.com/vllm-project/vllm/pull/45244
- Status/date: merged / 2026-06-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `ab3a1fd2e659`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +8/-81, 143 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +0/-76 (76 lines); hunks: -598,50 +598,6 @@ def get_slice_image_placeholder(; -675,44 +631,12 @@ def get_num_image_tokens(; symbols: get_slice_image_placeholder, get_num_image_tokens, touching `get_slice_image_placeholder, get_num_image_tokens`; `vllm/model_executor/models/minicpmv4_6.py` modified +8/-5 (13 lines); hunks: -509,22 +509,25 @@ def _compute_visual_tokens(; -535,15 +538,15 @@ def _compute_visual_tokens(; symbols: _compute_visual_tokens, touching `_compute_visual_tokens`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +0/-76 (76 lines); hunks: -598,50 +598,6 @@ def get_slice_image_placeholder(; -675,44 +631,12 @@ def get_num_image_tokens(; symbols: get_slice_image_placeholder, get_num_image_tokens
  - `vllm/model_executor/models/minicpmv4_6.py` modified +8/-5 (13 lines); hunks: -509,22 +509,25 @@ def _compute_visual_tokens(; -535,15 +538,15 @@ def _compute_visual_tokens(; symbols: _compute_visual_tokens
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -598,50 +598,6 @@ def get_slice_image_placeholder(
-        if version == (4, 6):
-            if max_slice_nums is None:
-                max_slice_nums = image_processor.max_slice_nums
-            grids = image_processor.get_sliced_grid(
-                image_size,
-                max_slice_nums=max_slice_nums,
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -509,22 +509,25 @@ def _compute_visual_tokens(
+        # vLLM ImageSize is (width, height); transformers expects (height, width)
+        hf_image_size = (image_size.height, image_size.width)
-                image_size,
+                hf_image_size,
-                image_size,
+                hf_image_size,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +0/-76; `vllm/model_executor/models/minicpmv4_6.py` modified +8/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42332 - [Bugfix] Fixes MiniCPM-O resampler device placement to avoid tensor device mismatch

- Link: https://github.com/vllm-project/vllm/pull/42332
- Status/date: merged / 2026-06-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `68ff30d40e9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +3/-1 (4 lines); hunks: -719,7 +719,9 @@ def init_audio_module(self, *, vllm_config: VllmConfig, pref...; symbols: init_audio_module, load_weights, subsequent_chunk_mask, touching `init_audio_module, load_weights, subsequent_chunk_mask`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +3/-1 (4 lines); hunks: -719,7 +719,9 @@ def init_audio_module(self, *, vllm_config: VllmConfig, pref...; symbols: init_audio_module, load_weights, subsequent_chunk_mask
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -719,7 +719,9 @@ def init_audio_module(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        return loader.load_weights(weights)
+        loaded = loader.load_weights(weights)
+        self._ensure_resampler_device()
+        return loaded
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46740 - [LoRA] Add language-backbone LoRA support for MiniCPM-V 4.6

- Link: https://github.com/vllm-project/vllm/pull/46740
- Status/date: merged / 2026-06-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `b5c9e1ac338c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +3/-1, 25 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +2/-0 (2 lines); hunks: -44,6 +44,7; -921,6 +922,7 @@ def forward(; symbols: forward, MiniCPMV4_6ForConditionalGeneration, touching `forward, MiniCPMV4_6ForConditionalGeneration`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +2/-0 (2 lines); hunks: -44,6 +44,7; -921,6 +922,7 @@ def forward(; symbols: forward, MiniCPMV4_6ForConditionalGeneration
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -44,6 +44,7 @@
+    SupportsLoRA,
@@ -921,6 +922,7 @@ def forward(
+    SupportsLoRA,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47058 - Remove more unnecessary `load_weights` methods

- Link: https://github.com/vllm-project/vllm/pull/47058
- Status/date: merged / 2026-06-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `1ab952293587`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 63 files, +1028/-3778, 6594 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +10/-26 (36 lines); hunks: -25,7 +25,6; -618,6 +617,14 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn, __init__, forward, touching `get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +10/-26 (36 lines); hunks: -25,7 +25,6; -618,6 +617,14 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -25,7 +25,6 @@
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
@@ -618,6 +617,14 @@ def get_num_image_tokens(
+    hf_to_vllm_mapper = WeightsMapper(
+        orig_to_new_stacked={
+            "q_proj": ("qkv_proj", "q"),
+            "k_proj": ("qkv_proj", "k"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +10/-26
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45918 - [Bugfix] MiniCPM-V 4.6: fix grid rows/cols swap in placeholder generation

- Link: https://github.com/vllm-project/vllm/pull/45918
- Status/date: merged / 2026-06-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `7cf7cbcd9500`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-2, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +2/-2 (4 lines); hunks: -141,7 +141,7 @@ def get_video_prompt_texts(; -597,7 +597,7 @@ def get_slice_image_placeholder(; symbols: get_video_prompt_texts, get_slice_image_placeholder, touching `get_video_prompt_texts, get_slice_image_placeholder`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +2/-2 (4 lines); hunks: -141,7 +141,7 @@ def get_video_prompt_texts(; -597,7 +597,7 @@ def get_slice_image_placeholder(; symbols: get_video_prompt_texts, get_slice_image_placeholder
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -141,7 +141,7 @@ def get_video_prompt_texts(
-            rows = [slice_ph * grids[0] for _ in range(grids[1])]
+            rows = [slice_ph * grids[1] for _ in range(grids[0])]
@@ -597,7 +597,7 @@ def get_slice_image_placeholder(
-        num_cols, num_rows = grids[0], grids[1]
+        num_rows, num_cols = grids[0], grids[1]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41359 - Bump Transformers version to 5.10.4

- Link: https://github.com/vllm-project/vllm/pull/41359
- Status/date: merged / 2026-07-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`, `vllm/transformers_utils/processors/minicpmo.py`, `vllm/transformers_utils/processors/minicpmv.py`; associated commits `dd944845777b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 51 files, +271/-234, 1315 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +31/-0 (31 lines); hunks: -35,6 +35,8; -408,6 +410,35 @@ def get_video_replacement(item_idx: int):; symbols: get_video_replacement, _recompute_cached_prompt_update, only, _get_mm_fields_config, touching `get_video_replacement, _recompute_cached_prompt_update, only`; `vllm/transformers_utils/processors/minicpmv.py` modified +5/-10 (15 lines); hunks: -56,14 +56,9 @@ class MiniCPMVProcessor(ProcessorMixin):; -100,7 +95,7 @@ def __call__(; symbols: MiniCPMVProcessor, __init__, __call__, touching `MiniCPMVProcessor, __init__, __call__`; `vllm/transformers_utils/processors/minicpmo.py` modified +2/-2 (4 lines); hunks: -268,7 +268,7 @@ def audio_feature_extract(; -289,7 +289,7 @@ def batch_decode(self, *args, **kwargs):; symbols: audio_feature_extract, batch_decode, decode, touching `audio_feature_extract, batch_decode, decode`; `vllm/model_executor/models/minicpmv.py` modified +1/-0 (1 lines); hunks: -552,6 +552,7 @@ def get_hf_processor(self, **kwargs: object):; symbols: get_hf_processor, touching `get_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +31/-0 (31 lines); hunks: -35,6 +35,8; -408,6 +410,35 @@ def get_video_replacement(item_idx: int):; symbols: get_video_replacement, _recompute_cached_prompt_update, only, _get_mm_fields_config
  - `vllm/transformers_utils/processors/minicpmv.py` modified +5/-10 (15 lines); hunks: -56,14 +56,9 @@ class MiniCPMVProcessor(ProcessorMixin):; -100,7 +95,7 @@ def __call__(; symbols: MiniCPMVProcessor, __init__, __call__
  - `vllm/transformers_utils/processors/minicpmo.py` modified +2/-2 (4 lines); hunks: -268,7 +268,7 @@ def audio_feature_extract(; -289,7 +289,7 @@ def batch_decode(self, *args, **kwargs):; symbols: audio_feature_extract, batch_decode, decode
  - `vllm/model_executor/models/minicpmv.py` modified +1/-0 (1 lines); hunks: -552,6 +552,7 @@ def get_hf_processor(self, **kwargs: object):; symbols: get_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -35,6 +35,8 @@
+    ResolvedPromptUpdate,
+    _seq2text,
@@ -408,6 +410,35 @@ def get_video_replacement(item_idx: int):
+    def _recompute_cached_prompt_update(
+        self, cached_update: ResolvedPromptUpdate, new_item_idx: int
+    ) -> ResolvedPromptUpdate:
diff -- vllm/transformers_utils/processors/minicpmv.py
@@ -56,14 +56,9 @@ class MiniCPMVProcessor(ProcessorMixin):
-    def __init__(self, image_processor=None, tokenizer=None):
+    def __init__(self, image_processor=None, tokenizer=None, version=None):
-        # Newer (transformers v5.7+) MiniCPM-V image processors, e.g.
-        # MiniCPMV4_6ImageProcessor, no longer carry a `version` attribute.
-        # Fall back to None instead of hard-crashing: `version` is only used
-        # to special-case the 2.5 tokenization path in `_convert`, and any
diff -- vllm/transformers_utils/processors/minicpmo.py
@@ -268,7 +268,7 @@ def audio_feature_extract(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +31/-0; `vllm/transformers_utils/processors/minicpmv.py` modified +5/-10; `vllm/transformers_utils/processors/minicpmo.py` modified +2/-2; `vllm/model_executor/models/minicpmv.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`, `vllm/transformers_utils/processors/minicpmv.py`, `vllm/transformers_utils/processors/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48452 - [Bugfix][UT]Fix EagleMiniCPMForCausalLM meet TypeError

- Link: https://github.com/vllm-project/vllm/pull/48452
- Status/date: merged / 2026-07-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm_eagle.py`; associated commits `8c5dafcd0986`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +11/-3, 50 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm_eagle.py` modified +10/-2 (12 lines); hunks: -70,6 +70,9 @@ def __init__(; -125,15 +128,15 @@ def forward(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm_eagle.py` modified +10/-2 (12 lines); hunks: -70,6 +70,9 @@ def __init__(; -125,15 +128,15 @@ def forward(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -70,6 +70,9 @@ def __init__(
+        self.mup_denominator = getattr(
+            config, "mup_denominator", config.num_hidden_layers
+        )
@@ -125,15 +128,15 @@ def forward(
-            self.config.scale_depth / math.sqrt(self.config.mup_denominator)
+            self.config.scale_depth / math.sqrt(self.mup_denominator)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm_eagle.py` modified +10/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48846 - [Bugfix][Tool Parser] Preserve whitespace in parameter values (MiniMax M2, Qwen3, MiniCPM5 XML)

- Link: https://github.com/vllm-project/vllm/pull/48846
- Status/date: merged / 2026-07-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_minicpm5xml_tool_parser.py`, `vllm/tool_parsers/minicpm5xml_tool_parser.py`; associated commits `11d291511a35`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +164/-9, 249 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +52/-0 (52 lines); hunks: -733,3 +733,55 @@ def test_extract_tool_calls_streaming_multiple(parser: Tool...; symbols: test_extract_tool_calls_streaming_multiple, make_tools_write, TestParameterWhitespace, test_cdata_whitespace_preserved, touching `test_extract_tool_calls_streaming_multiple, make_tools_write, TestParameterWhitespace`; `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3 (8 lines); hunks: -360,7 +360,7 @@ def _parse_function_block(; -392,7 +392,8 @@ def _parse_function_block(; symbols: _parse_function_block, _parse_partial_params, touching `_parse_function_block, _parse_partial_params`.
- Code diff details:
  - `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +52/-0 (52 lines); hunks: -733,3 +733,55 @@ def test_extract_tool_calls_streaming_multiple(parser: Tool...; symbols: test_extract_tool_calls_streaming_multiple, make_tools_write, TestParameterWhitespace, test_cdata_whitespace_preserved
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3 (8 lines); hunks: -360,7 +360,7 @@ def _parse_function_block(; -392,7 +392,8 @@ def _parse_function_block(; symbols: _parse_function_block, _parse_partial_params
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_minicpm5xml_tool_parser.py
@@ -733,3 +733,55 @@ def test_extract_tool_calls_streaming_multiple(parser: ToolParser) -> None:
+def make_tools_write() -> list[ChatCompletionToolsParam]:
+    return [
+        _tool(
+            "write_file",
+            {
+                "type": "object",
diff -- vllm/tool_parsers/minicpm5xml_tool_parser.py
@@ -360,7 +360,7 @@ def _parse_function_block(
-                val_text = (param.text or "").strip()
+                val_text = param.text or ""
@@ -392,7 +392,8 @@ def _parse_function_block(
-                val_text = val_text.strip()
+                else:
+                    val_text = val_text.strip()
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +52/-0
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49193 - [Bugfix] Restore MiniCPM-V 4.6 ViT QKV weight loader

- Link: https://github.com/vllm-project/vllm/pull/49193
- Status/date: merged / 2026-07-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `f87836789800`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-3, 13 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +3/-3 (6 lines); hunks: -651,9 +651,9 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn, touching `get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +3/-3 (6 lines); hunks: -651,9 +651,9 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -651,9 +651,9 @@ def get_num_image_tokens(
-            "q_proj": ("qkv_proj", "q"),
-            "k_proj": ("qkv_proj", "k"),
-            "v_proj": ("qkv_proj", "v"),
+            ".q_proj": (".qkv_proj", "q"),
+            ".k_proj": (".qkv_proj", "k"),
+            ".v_proj": (".qkv_proj", "v"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49745 - [Refactor] Remove dead code in multiple files

- Link: https://github.com/vllm-project/vllm/pull/49745
- Status/date: merged / 2026-07-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/transformers_utils/processors/minicpmo.py`; associated commits `b5bcb3ce881e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +0/-519, 700 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/processors/minicpmo.py` modified +0/-13 (13 lines); hunks: -72,19 +72,6 @@ def __init__(; symbols: __init__, _safe_get_token_id, _safe_get_token_str, __call__, touching `__init__, _safe_get_token_id, _safe_get_token_str`.
- Code diff details:
  - `vllm/transformers_utils/processors/minicpmo.py` modified +0/-13 (13 lines); hunks: -72,19 +72,6 @@ def __init__(; symbols: __init__, _safe_get_token_id, _safe_get_token_str, __call__
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/minicpmo.py
@@ -72,19 +72,6 @@ def __init__(
-    def _safe_get_token_id(self, attr_name, default_token_str):
-        """Get token ID safely, with fallback to default."""
-        val = getattr(self.tokenizer, attr_name, None)
-        if val is None:
-            val = self.tokenizer.convert_tokens_to_ids(default_token_str)
-        if val is None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/processors/minicpmo.py` modified +0/-13
- Risk and verification: Runtime changes concentrate in `vllm/transformers_utils/processors/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49750 - [Perf] RMSNorm uncontiguous support, 1.2~3.1x kernel performance improvement

- Link: https://github.com/vllm-project/vllm/pull/49750
- Status/date: merged / 2026-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm3.py`; associated commits `82642d7d6c33`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +31/-29, 211 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -146,7 +146,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -146,7 +146,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm3.py
@@ -146,7 +146,7 @@ def forward(
-        kv_a = self.kv_a_layernorm(kv_a.contiguous())
+        kv_a = self.kv_a_layernorm(kv_a)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm3.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50390 - [EPD] Remove duplicate image preprocessing in EPD and enable preprocess on GPU

- Link: https://github.com/vllm-project/vllm/pull/50390
- Status/date: merged / 2026-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `b30291cf0c9a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +903/-44, 1566 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +22/-3 (25 lines); hunks: -26,7 +26,7; -474,11 +474,14 @@ def __init__(; symbols: __init__, get_num_frames, MiniCPMVMultiModalDataParser, _parse_image_data, touching `__init__, get_num_frames, MiniCPMVMultiModalDataParser`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +22/-3 (25 lines); hunks: -26,7 +26,7; -474,11 +474,14 @@ def __init__(; symbols: __init__, get_num_frames, MiniCPMVMultiModalDataParser, _parse_image_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -26,7 +26,7 @@
-from collections.abc import Callable, Iterable, Mapping, Sequence
+from collections.abc import Callable, Iterable, Mapping, Sequence, Set
@@ -474,11 +474,14 @@ def __init__(
+        required_fields: Set[str],
+        optional_fields: Set[str] = frozenset(),
-            required_fields={"image_embeds", "image_sizes"},
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +22/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48413 - [Bugfix][MM] Fix MiniCPM-V placeholder replacement and image processor loading on Transformers v5

- Link: https://github.com/vllm-project/vllm/pull/48413
- Status/date: merged / 2026-08-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_minicpmv.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `f84df12c6ac3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +218/-10, 308 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +111/-3 (114 lines); hunks: -27,7 +27,7; -37,6 +37,10; symbols: MiniCPMVProcessingInfo, _image_processor_cls, get_hf_config, get_hf_processor, touching `MiniCPMVProcessingInfo, _image_processor_cls, get_hf_config`; `tests/models/multimodal/processing/test_minicpmv.py` added +74/-0 (74 lines); hunks: -0,0 +1,74; symbols: test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_dif_model, test_prompt_has_dif_BPE_boundaries_in_context, touching `test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_dif_model, test_prompt_has_dif_BPE_boundaries_in_context`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +111/-3 (114 lines); hunks: -27,7 +27,7; -37,6 +37,10; symbols: MiniCPMVProcessingInfo, _image_processor_cls, get_hf_config, get_hf_processor
  - `tests/models/multimodal/processing/test_minicpmv.py` added +74/-0 (74 lines); hunks: -0,0 +1,74; symbols: test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_dif_model, test_prompt_has_dif_BPE_boundaries_in_context
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -27,7 +27,7 @@
-from functools import partial
+from functools import cached_property, partial
@@ -37,6 +37,10 @@
+from transformers.dynamic_module_utils import (
+    get_class_from_dynamic_module,
+    resolve_trust_remote_code,
diff -- tests/models/multimodal/processing/test_minicpmv.py
@@ -0,0 +1,74 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tests for MiniCPMV's multimodal preprocessing."""
+import numpy as np
+import pytest
+from vllm.multimodal import MULTIMODAL_REGISTRY
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +111/-3
  - tests: `tests/models/multimodal/processing/test_minicpmv.py` added +74/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52122 - [Bugfix][MiniCPM-V] Fix AssertionError in get_dummy_mm_data when passing VideoDummyOptions to _get_dummy_images

- Link: https://github.com/vllm-project/vllm/pull/52122
- Status/date: merged / 2026-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `96acd473a7f1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +18/-2, 41 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +18/-2 (20 lines); hunks: -44,7 +44,11; -811,6 +815,18 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +18/-2 (20 lines); hunks: -44,7 +44,11; -811,6 +815,18 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -44,7 +44,11 @@
-from vllm.config.multimodal import BaseDummyOptions
+from vllm.config.multimodal import (
+    BaseDummyOptions,
+    ImageDummyOptions,
+    VideoDummyOptions,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +18/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43107 - [Core] Check for GPU CPU syncs during CI

- Link: https://github.com/vllm-project/vllm/pull/43107
- Status/date: merged / 2026-08-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `615d4cfadeb3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +607/-364, 1865 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +10/-4 (14 lines); hunks: -98,6 +98,7; -1548,7 +1549,8 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixe...; symbols: get_vision_hidden_states, touching `get_vision_hidden_states`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +10/-4 (14 lines); hunks: -98,6 +98,7; -1548,7 +1549,8 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixe...; symbols: get_vision_hidden_states
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -98,6 +98,7 @@
+from vllm.utils.gpu_sync_debug import gpu_sync_allowed
@@ -1548,7 +1549,8 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixelInputs) -> torch.Tens
-        max_patches = num_patches.max().item()
+        with gpu_sync_allowed():
+            max_patches = num_patches.max().item()
@@ -1640,7 +1642,9 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixelInputs) -> torch.Tens
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +10/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52697 - [EPD] Allow KV consumers to omit MM embeddings

- Link: https://github.com/vllm-project/vllm/pull/52697
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `b1d9337e9269`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +43/-46, 264 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -653,7 +653,7 @@ def get_image_processor(self, **kwargs: object):; symbols: get_image_processor, get_data_parser, get_model_version, touching `get_image_processor, get_data_parser, get_model_version`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -653,7 +653,7 @@ def get_image_processor(self, **kwargs: object):; symbols: get_image_processor, get_data_parser, get_model_version
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -653,7 +653,7 @@ def get_image_processor(self, **kwargs: object):
-            embeds_from_ec_connector=self.embeds_from_ec_connector,
+            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52827 - [MM] Keep more metadata tensors on CPU

- Link: https://github.com/vllm-project/vllm/pull/52827
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `deeeae75d0e4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +148/-83, 592 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +6/-4 (10 lines); hunks: -75,15 +75,17; symbols: _minicpmv4_6_field_config, touching `_minicpmv4_6_field_config`; `vllm/model_executor/models/minicpmv.py` modified +4/-4 (8 lines); hunks: -472,12 +472,12 @@ def get_version_by_config(config: PretrainedConfig) -> tup...; symbols: get_version_by_config, _minicpmv_field_config, touching `get_version_by_config, _minicpmv_field_config`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +6/-4 (10 lines); hunks: -75,15 +75,17; symbols: _minicpmv4_6_field_config
  - `vllm/model_executor/models/minicpmv.py` modified +4/-4 (8 lines); hunks: -472,12 +472,12 @@ def get_version_by_config(config: PretrainedConfig) -> tup...; symbols: get_version_by_config, _minicpmv_field_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -75,15 +75,17 @@
-        tgt_sizes=MultiModalFieldConfig.batched("image"),
+        tgt_sizes=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
-        video_image_sizes=MultiModalFieldConfig.batched("video"),
-        video_tgt_sizes=MultiModalFieldConfig.batched("video"),
+        video_image_sizes=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
+        video_tgt_sizes=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
diff -- vllm/model_executor/models/minicpmv.py
@@ -472,12 +472,12 @@ def get_version_by_config(config: PretrainedConfig) -> tuple[int, ...]:
-        image_sizes=MultiModalFieldConfig.batched("image"),
-        tgt_sizes=MultiModalFieldConfig.batched("image"),
+        image_sizes=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
+        tgt_sizes=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
-        video_image_sizes=MultiModalFieldConfig.batched("video"),
-        video_tgt_sizes=MultiModalFieldConfig.batched("video"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +6/-4; `vllm/model_executor/models/minicpmv.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52881 - [BugFix] Revert incorrect MM keep_on_cpu=True changes

- Link: https://github.com/vllm-project/vllm/pull/52881
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `ee117307512f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +17/-12, 97 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +2/-2 (4 lines); hunks: -75,11 +75,11; symbols: _minicpmv4_6_field_config, touching `_minicpmv4_6_field_config`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +2/-2 (4 lines); hunks: -75,11 +75,11; symbols: _minicpmv4_6_field_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -75,11 +75,11 @@
-        tgt_sizes=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
+        tgt_sizes=MultiModalFieldConfig.batched("image"),
-        video_tgt_sizes=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
+        video_tgt_sizes=MultiModalFieldConfig.batched("video"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51665 - Fix weight tying

- Link: https://github.com/vllm-project/vllm/pull/51665
- Status/date: merged / 2026-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; associated commits `f0c14b4f776b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 70 files, +526/-238, 1287 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +1/-4 (5 lines); hunks: -648,8 +648,5 @@ def compute_logits(; symbols: compute_logits, load_weights, touching `compute_logits, load_weights`; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4 (5 lines); hunks: -387,8 +387,5 @@ def transform(inputs):; symbols: transform, touching `transform`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +1/-4 (5 lines); hunks: -648,8 +648,5 @@ def compute_logits(; symbols: compute_logits, load_weights
  - `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4 (5 lines); hunks: -387,8 +387,5 @@ def transform(inputs):; symbols: transform
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -648,8 +648,5 @@ def compute_logits(
-        loader = AutoWeightsLoader(
-            self,
-            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
-        )
+        loader = AutoWeightsLoader(self)
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -387,8 +387,5 @@ def transform(inputs):
-        loader = AutoWeightsLoader(
-            self,
-            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
-        )
+        loader = AutoWeightsLoader(self)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +1/-4; `vllm/model_executor/models/minicpm_eagle.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53106 - Reduce `AutoWeightsLoader` kwargs

- Link: https://github.com/vllm-project/vllm/pull/53106
- Status/date: merged / 2026-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `1fe3a1571ac6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 84 files, +578/-569, 2465 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +13/-7 (20 lines); hunks: -109,7 +109,7; -1567,6 +1567,10 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePix...; symbols: get_vision_hidden_states, MiniCPMV2_6, load_weights, MiniCPMV4_0, touching `get_vision_hidden_states, MiniCPMV2_6, load_weights`; `vllm/model_executor/models/minicpmo.py` modified +11/-3 (14 lines); hunks: -71,7 +71,12; -672,6 +677,9 @@ def forward(; symbols: forward, MiniCPMOBaseModel, for, init_audio_module, touching `forward, MiniCPMOBaseModel, for`; `vllm/model_executor/models/minicpmv4_6.py` modified +2/-1 (3 lines); hunks: -958,6 +958,7 @@ class MiniCPMV4_6ForConditionalGeneration(; -1281,7 +1282,7 @@ def load_weights(; symbols: MiniCPMV4_6ForConditionalGeneration, load_weights, get_mm_mapping, touching `MiniCPMV4_6ForConditionalGeneration, load_weights, get_mm_mapping`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +13/-7 (20 lines); hunks: -109,7 +109,7; -1567,6 +1567,10 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePix...; symbols: get_vision_hidden_states, MiniCPMV2_6, load_weights, MiniCPMV4_0
  - `vllm/model_executor/models/minicpmo.py` modified +11/-3 (14 lines); hunks: -71,7 +71,12; -672,6 +677,9 @@ def forward(; symbols: forward, MiniCPMOBaseModel, for, init_audio_module
  - `vllm/model_executor/models/minicpmv4_6.py` modified +2/-1 (3 lines); hunks: -958,6 +958,7 @@ class MiniCPMV4_6ForConditionalGeneration(; -1281,7 +1282,7 @@ def load_weights(; symbols: MiniCPMV4_6ForConditionalGeneration, load_weights, get_mm_mapping
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -109,7 +109,7 @@
-from .utils import AutoWeightsLoader, flatten_bn, maybe_prefix
+from .utils import AutoWeightsLoader, WeightsMapper, flatten_bn, maybe_prefix
@@ -1567,6 +1567,10 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixelInputs) -> torch.Tens
+    hf_to_vllm_mapper = WeightsMapper(
+        # The vision-only models have no audio tower or TTS head to load weights into.
+        orig_to_new_prefix={"apm.": None, "audio": None, "tts": None}
diff -- vllm/model_executor/models/minicpmo.py
@@ -71,7 +71,12 @@
-from .utils import AutoWeightsLoader, cast_overflow_tensors, maybe_prefix
+from .utils import (
+    AutoWeightsLoader,
+    WeightsMapper,
+    cast_overflow_tensors,
+    maybe_prefix,
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -958,6 +958,7 @@ class MiniCPMV4_6ForConditionalGeneration(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +13/-7; `vllm/model_executor/models/minicpmo.py` modified +11/-3; `vllm/model_executor/models/minicpmv4_6.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53093 - [MM] Remove text components from ProcessorInputs

- Link: https://github.com/vllm-project/vllm/pull/53093
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `b00f475f09b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 92 files, +220/-806, 2780 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +4/-22 (26 lines); hunks: -869,7 +869,6 @@ def process_images(; -886,7 +885,6 @@ def process_images(; symbols: process_images, process_videos, process_mm_inputs, touching `process_images, process_videos, process_mm_inputs`; `vllm/model_executor/models/minicpmo.py` modified +2/-5 (7 lines); hunks: -431,7 +431,6 @@ def process_audios(; -448,7 +447,6 @@ def process_audios(; symbols: process_audios, process_mm_inputs, _get_prompt_updates, touching `process_audios, process_mm_inputs, _get_prompt_updates`; `vllm/model_executor/models/minicpmv4_6.py` modified +0/-2 (2 lines); hunks: -154,7 +154,6 @@ def process_images(; -221,7 +220,6 @@ def process_videos(; symbols: process_images, process_videos, touching `process_images, process_videos`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +4/-22 (26 lines); hunks: -869,7 +869,6 @@ def process_images(; -886,7 +885,6 @@ def process_images(; symbols: process_images, process_videos, process_mm_inputs
  - `vllm/model_executor/models/minicpmo.py` modified +2/-5 (7 lines); hunks: -431,7 +431,6 @@ def process_audios(; -448,7 +447,6 @@ def process_audios(; symbols: process_audios, process_mm_inputs, _get_prompt_updates
  - `vllm/model_executor/models/minicpmv4_6.py` modified +0/-2 (2 lines); hunks: -154,7 +154,6 @@ def process_images(; -221,7 +220,6 @@ def process_videos(; symbols: process_images, process_videos
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -869,7 +869,6 @@ def process_images(
-        tok_kwargs: Mapping[str, object],
@@ -886,7 +885,6 @@ def process_images(
-                tok_kwargs=tok_kwargs,
@@ -896,7 +894,6 @@ def process_videos(
-        tok_kwargs: Mapping[str, object],
@@ -918,7 +915,6 @@ def process_videos(
diff -- vllm/model_executor/models/minicpmo.py
@@ -431,7 +431,6 @@ def process_audios(
-        tok_kwargs: Mapping[str, object],
@@ -448,7 +447,6 @@ def process_audios(
-                tok_kwargs=tok_kwargs,
@@ -481,11 +479,10 @@ def process_mm_inputs(
-        tok_kwargs: Mapping[str, object],
-            **super().process_mm_inputs(mm_data, mm_kwargs, tok_kwargs),
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -154,7 +154,6 @@ def process_images(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +4/-22; `vllm/model_executor/models/minicpmo.py` modified +2/-5; `vllm/model_executor/models/minicpmv4_6.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53275
- Status/date: merged / 2026-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `0b19ebcacd0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 90 files, +1810/-1668, 5614 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +26/-18 (44 lines); hunks: -881,7 +881,7 @@ def process_images(; -906,7 +906,7 @@ def process_videos(; symbols: process_images, process_videos, _apply_prompt_updates, _base_call_hf_processor, touching `process_images, process_videos, _apply_prompt_updates`; `vllm/model_executor/models/minicpmo.py` modified +1/-1 (2 lines); hunks: -448,7 +448,7 @@ def process_audios(; symbols: process_audios, touching `process_audios`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +26/-18 (44 lines); hunks: -881,7 +881,7 @@ def process_images(; -906,7 +906,7 @@ def process_videos(; symbols: process_images, process_videos, _apply_prompt_updates, _base_call_hf_processor
  - `vllm/model_executor/models/minicpmo.py` modified +1/-1 (2 lines); hunks: -448,7 +448,7 @@ def process_audios(; symbols: process_audios
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -881,7 +881,7 @@ def process_images(
-            image_inputs = self._base_call_hf_processor(
+            image_inputs = self._call_hf_processor_on_prompts(
@@ -906,7 +906,7 @@ def process_videos(
-            video_inputs = self._base_call_hf_processor(
+            video_inputs = self._call_hf_processor_on_prompts(
@@ -983,7 +983,7 @@ def _apply_prompt_updates(
diff -- vllm/model_executor/models/minicpmo.py
@@ -448,7 +448,7 @@ def process_audios(
-            audio_inputs = self._base_call_hf_processor(
+            audio_inputs = self._call_hf_processor_on_prompts(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +26/-18; `vllm/model_executor/models/minicpmo.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53372 - [MM] Simplify prompt updates: replace `PromptSeq` with `list[int]`

- Link: https://github.com/vllm-project/vllm/pull/53372
- Status/date: merged / 2026-08-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `ebcd60646741`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +830/-854, 3481 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +48/-29 (77 lines); hunks: -36,7 +36,7; -338,20 +338,27 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_image_replacement, get_video_replacement, touching `_get_prompt_updates, get_image_replacement, get_video_replacement`; `vllm/model_executor/models/minicpmv.py` modified +40/-29 (69 lines); hunks: -88,7 +88,7; -938,30 +938,24 @@ def _apply_prompt_updates(; symbols: _apply_prompt_updates, _get_prompt_updates, get_image_replacement, get_video_replacement, touching `_apply_prompt_updates, _get_prompt_updates, get_image_replacement`; `vllm/model_executor/models/minicpmo.py` modified +15/-4 (19 lines); hunks: -58,6 +58,7; -502,7 +503,13 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_audio_replacement, touching `_get_prompt_updates, get_audio_replacement`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +48/-29 (77 lines); hunks: -36,7 +36,7; -338,20 +338,27 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_image_replacement, get_video_replacement
  - `vllm/model_executor/models/minicpmv.py` modified +40/-29 (69 lines); hunks: -88,7 +88,7; -938,30 +938,24 @@ def _apply_prompt_updates(; symbols: _apply_prompt_updates, _get_prompt_updates, get_image_replacement, get_video_replacement
  - `vllm/model_executor/models/minicpmo.py` modified +15/-4 (19 lines); hunks: -58,6 +58,7; -502,7 +503,13 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_audio_replacement
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -36,7 +36,7 @@
-    _seq2text,
+    cached_encode,
@@ -338,20 +338,27 @@ def _get_prompt_updates(
+        vocab = tokenizer.get_vocab()
+        image_embed_ids = [vocab[image_embed_text]]
+        video_embed_ids = [vocab[video_embed_text]]
diff -- vllm/model_executor/models/minicpmv.py
@@ -88,7 +88,7 @@
-    _seq2text,
+    cached_encode,
@@ -938,30 +938,24 @@ def _apply_prompt_updates(
-        tokenizer = self.info.get_tokenizer()
-        # If the search text does not represent a special token,
-        # it may have different token IDs in the prompt, because
diff -- vllm/model_executor/models/minicpmo.py
@@ -58,6 +58,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +48/-29; `vllm/model_executor/models/minicpmv.py` modified +40/-29; `vllm/model_executor/models/minicpmo.py` modified +15/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53560 - [MM] Cache common token sequences

- Link: https://github.com/vllm-project/vllm/pull/53560
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `ecfa7bb37316`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +40/-23, 221 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1050,7 +1050,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, touching `_get_prompt_updates`; `vllm/model_executor/models/minicpmv4_6.py` modified +1/-1 (2 lines); hunks: -328,7 +328,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, touching `_get_prompt_updates`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -1050,7 +1050,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates
  - `vllm/model_executor/models/minicpmv4_6.py` modified +1/-1 (2 lines); hunks: -328,7 +328,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1050,7 +1050,7 @@ def _get_prompt_updates(
-                tokenizer.encode(pattern, add_special_tokens=False)
+                cached_encode(tokenizer, pattern, add_special_tokens=False)
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -328,7 +328,7 @@ def _get_prompt_updates(
-                tokenizer.encode(pattern, add_special_tokens=False)
+                cached_encode(tokenizer, pattern, add_special_tokens=False)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +1/-1; `vllm/model_executor/models/minicpmv4_6.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54501 - [Bugfix][MM] Fix MiniCPM-o image processor reuse on Transformers v5

- Link: https://github.com/vllm-project/vllm/pull/54501
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_minicpmv.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `399247cc8877`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +41/-23, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_minicpmv.py` modified +27/-11 (38 lines); hunks: -7,6 +7,7; -27,21 +28,36 @@ def test_get_hf_processor_for_same_model_different_kwargs(mo...; symbols: test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_dif_model, test_image_processor_for_different_models, touching `test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_dif_model, test_image_processor_for_different_models`; `vllm/model_executor/models/minicpmv.py` modified +8/-6 (14 lines); hunks: -611,23 +611,25 @@ def _image_processor_cls(self):; symbols: _image_processor_cls, get_hf_config, get_hf_processor, _get_checkpoint_image_processor, touching `_image_processor_cls, get_hf_config, get_hf_processor`; `vllm/model_executor/models/minicpmo.py` modified +6/-6 (12 lines); hunks: -282,28 +282,28 @@ class MiniCPMOProcessingInfo(MiniCPMVProcessingInfo):; symbols: MiniCPMOProcessingInfo, get_hf_processor, touching `MiniCPMOProcessingInfo, get_hf_processor`.
- Code diff details:
  - `tests/models/multimodal/processing/test_minicpmv.py` modified +27/-11 (38 lines); hunks: -7,6 +7,7; -27,21 +28,36 @@ def test_get_hf_processor_for_same_model_different_kwargs(mo...; symbols: test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_dif_model, test_image_processor_for_different_models
  - `vllm/model_executor/models/minicpmv.py` modified +8/-6 (14 lines); hunks: -611,23 +611,25 @@ def _image_processor_cls(self):; symbols: _image_processor_cls, get_hf_config, get_hf_processor, _get_checkpoint_image_processor
  - `vllm/model_executor/models/minicpmo.py` modified +6/-6 (12 lines); hunks: -282,28 +282,28 @@ class MiniCPMOProcessingInfo(MiniCPMVProcessingInfo):; symbols: MiniCPMOProcessingInfo, get_hf_processor
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_minicpmv.py
@@ -7,6 +7,7 @@
+from vllm.multimodal.parse import ImageSize
@@ -27,21 +28,36 @@ def test_get_hf_processor_for_same_model_different_kwargs(model_id: str):
-    "model_ids", [("openbmb/MiniCPM-Llama3-V-2_5", "openbmb/MiniCPM-V-4")]
+    "model_ids",
+    [
+        ("openbmb/MiniCPM-Llama3-V-2_5", "openbmb/MiniCPM-V-4"),
diff -- vllm/model_executor/models/minicpmv.py
@@ -611,23 +611,25 @@ def _image_processor_cls(self):
-    def get_hf_processor(self, **kwargs: object):
+    def _get_checkpoint_image_processor(self, **kwargs: object):
-        # AutoProcessor only for tokenizer; its image_processor is resolved by
-        # class name and can pick the wrong checkpoint across MiniCPM-V versions.
-        hf_processor = self.ctx.get_hf_processor(**kwargs)
-        image_processor = cached_get_image_processor(
diff -- vllm/model_executor/models/minicpmo.py
@@ -282,28 +282,28 @@ class MiniCPMOProcessingInfo(MiniCPMVProcessingInfo):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_minicpmv.py` modified +27/-11
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +8/-6; `vllm/model_executor/models/minicpmo.py` modified +6/-6
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54492 - [Frontend] Move engine/protocol.py out openai folder

- Link: https://github.com/vllm-project/vllm/pull/54492
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_minicpm5xml_tool_parser.py`, `vllm/tool_parsers/minicpm5xml_tool_parser.py`; associated commits `eeb549a74dbf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 194 files, +550/-585, 3199 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-5 (10 lines); hunks: -8,18 +8,18; `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +1/-1 (2 lines); hunks: -9,11 +9,11.
- Code diff details:
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-5 (10 lines); hunks: -8,18 +8,18
  - `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +1/-1 (2 lines); hunks: -9,11 +9,11
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/minicpm5xml_tool_parser.py
@@ -8,18 +8,18 @@
-from vllm.entrypoints.openai.chat_completion.protocol import (
-    ChatCompletionRequest,
-    ChatCompletionToolsParam,
-)
-from vllm.entrypoints.openai.engine.protocol import (
+from vllm.entrypoints.generate.base.protocol import (
diff -- tests/tool_parsers/test_minicpm5xml_tool_parser.py
@@ -9,11 +9,11 @@
+from vllm.entrypoints.generate.base.protocol import FunctionCall, ToolCall
-from vllm.entrypoints.openai.engine.protocol import FunctionCall, ToolCall
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-5
  - tests: `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54633 - [Bugfix][MiniCPM-V] Route video_embeds to the shared vision parser

- Link: https://github.com/vllm-project/vllm/pull/54633
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_minicpmv.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `4707679cd264`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +75/-8, 117 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/model_executor/test_minicpmv.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: make_model, make_model_4_6, test_video_embeds_reach_the_vision_parser, test_video_embeds_are_embedded_by_4_6, touching `make_model, make_model_4_6, test_video_embeds_reach_the_vision_parser`; `vllm/model_executor/models/minicpmv.py` modified +17/-1 (18 lines); hunks: -469,6 +469,22 @@ def get_version_by_config(config: PretrainedConfig) -> tupl...; -1276,7 +1292,7 @@ def _parse_and_validate_multimodal_inputs(self, **kwargs:...; symbols: get_version_by_config, _image_kwargs_from_video, _minicpmv_field_config, _parse_and_validate_multimodal_inputs, touching `get_version_by_config, _image_kwargs_from_video, _minicpmv_field_config`; `vllm/model_executor/models/minicpmv4_6.py` modified +2/-7 (9 lines); hunks: -59,6 +59,7; -1200,18 +1201,12 @@ def embed_multimodal(self, **kwargs: object) -> MultiMod...; symbols: embed_multimodal, touching `embed_multimodal`.
- Code diff details:
  - `tests/model_executor/test_minicpmv.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: make_model, make_model_4_6, test_video_embeds_reach_the_vision_parser, test_video_embeds_are_embedded_by_4_6
  - `vllm/model_executor/models/minicpmv.py` modified +17/-1 (18 lines); hunks: -469,6 +469,22 @@ def get_version_by_config(config: PretrainedConfig) -> tupl...; -1276,7 +1292,7 @@ def _parse_and_validate_multimodal_inputs(self, **kwargs:...; symbols: get_version_by_config, _image_kwargs_from_video, _minicpmv_field_config, _parse_and_validate_multimodal_inputs
  - `vllm/model_executor/models/minicpmv4_6.py` modified +2/-7 (9 lines); hunks: -59,6 +59,7; -1200,18 +1201,12 @@ def embed_multimodal(self, **kwargs: object) -> MultiMod...; symbols: embed_multimodal
- Key code excerpts:

```diff
diff -- tests/model_executor/test_minicpmv.py
@@ -0,0 +1,56 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+import torch
+from vllm.model_executor.models.minicpmv import MiniCPMV2_6
+from vllm.model_executor.models.minicpmv4_6 import (
diff -- vllm/model_executor/models/minicpmv.py
@@ -469,6 +469,22 @@ def get_version_by_config(config: PretrainedConfig) -> tuple[int, ...]:
+_VIDEO_TO_IMAGE_KWARGS = {
+    "video_pixel_values": "pixel_values",
+    "video_image_sizes": "image_sizes",
+    "video_tgt_sizes": "tgt_sizes",
+    "video_embeds": "image_embeds",
+}
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -59,6 +59,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/model_executor/test_minicpmv.py` added +56/-0
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +17/-1; `vllm/model_executor/models/minicpmv4_6.py` modified +2/-7
- Risk and verification: The selected diff files include tests in `tests/model_executor/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54262 - [Mypy] Fix typing for M models

- Link: https://github.com/vllm-project/vllm/pull/54262
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `76f3249fbdff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +513/-201, 1823 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +62/-18 (80 lines); hunks: -40,7 +40,7; -66,8 +66,12; symbols: MiniCPMOAudioEmbeddingInputs, MiniCPMOMultiModalInputs, _minicpmo_field_config, get_dummy_mm_data, touching `MiniCPMOAudioEmbeddingInputs, MiniCPMOMultiModalInputs, _minicpmo_field_config`; `vllm/model_executor/models/minicpmv.py` modified +43/-13 (56 lines); hunks: -41,7 +41,7; -97,7 +97,7; symbols: forward, get_num_frames, MiniCPMVMultiModalInputs, MiniCPMVMultiModalDataParser, touching `forward, get_num_frames, MiniCPMVMultiModalInputs`; `vllm/model_executor/models/minicpm_eagle.py` modified +18/-3 (21 lines); hunks: -26,6 +26,7; -55,6 +56,14; symbols: _EagleMiniCPMSupportsPP, EagleMiniCPMDecoderLayer, __init__, load_weights, touching `_EagleMiniCPMSupportsPP, EagleMiniCPMDecoderLayer, __init__`; `vllm/model_executor/models/minicpmv4_6.py` modified +9/-2 (11 lines); hunks: -97,15 +97,19 @@ def _resolve_downsample_mode(; -127,6 +131,7 @@ def get_video_prompt_texts(; symbols: _resolve_downsample_mode, get_image_prompt_texts, get_video_prompt_texts, __init__, touching `_resolve_downsample_mode, get_image_prompt_texts, get_video_prompt_texts`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +62/-18 (80 lines); hunks: -40,7 +40,7; -66,8 +66,12; symbols: MiniCPMOAudioEmbeddingInputs, MiniCPMOMultiModalInputs, _minicpmo_field_config, get_dummy_mm_data
  - `vllm/model_executor/models/minicpmv.py` modified +43/-13 (56 lines); hunks: -41,7 +41,7; -97,7 +97,7; symbols: forward, get_num_frames, MiniCPMVMultiModalInputs, MiniCPMVMultiModalDataParser
  - `vllm/model_executor/models/minicpm_eagle.py` modified +18/-3 (21 lines); hunks: -26,6 +26,7; -55,6 +56,14; symbols: _EagleMiniCPMSupportsPP, EagleMiniCPMDecoderLayer, __init__, load_weights
  - `vllm/model_executor/models/minicpmv4_6.py` modified +9/-2 (11 lines); hunks: -97,15 +97,19 @@ def _resolve_downsample_mode(; -127,6 +131,7 @@ def get_video_prompt_texts(; symbols: _resolve_downsample_mode, get_image_prompt_texts, get_video_prompt_texts, __init__
  - `vllm/model_executor/models/minicpm.py` modified +1/-0 (1 lines); hunks: -456,6 +456,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -40,7 +40,7 @@
-from vllm.config.multimodal import BaseDummyOptions
+from vllm.config.multimodal import AudioDummyOptions, BaseDummyOptions
@@ -66,8 +66,12 @@
+    MiniCPMVBaseModel,
+    MiniCPMVImageEmbeddingInputs,
+    MiniCPMVImagePixelInputs,
diff -- vllm/model_executor/models/minicpmv.py
@@ -41,7 +41,7 @@
-from typing_extensions import TypeVar
+from typing_extensions import TypedDict, TypeVar
@@ -97,7 +97,7 @@
-from vllm.utils.collection_utils import flatten_2d_lists
+from vllm.utils.collection_utils import flatten_2d_lists, is_list_of
@@ -386,6 +386,7 @@ def forward(
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -26,6 +26,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +62/-18; `vllm/model_executor/models/minicpmv.py` modified +43/-13; `vllm/model_executor/models/minicpm_eagle.py` modified +18/-3; `vllm/model_executor/models/minicpmv4_6.py` modified +9/-2; `vllm/model_executor/models/minicpm.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42785 - [MM][CG] Enable encoder CUDA Graph for MiniCPM-V

- Link: https://github.com/vllm-project/vllm/pull/42785
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `442d36031ce7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +843/-103, 1555 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +547/-23 (570 lines); hunks: -26,10 +26,10; -100,11 +100,19; symbols: forward, get_num_frames_with_most_features, get_mm_max_tokens_per_item, __init__, touching `forward, get_num_frames_with_most_features, get_mm_max_tokens_per_item`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +547/-23 (570 lines); hunks: -26,10 +26,10; -100,11 +100,19; symbols: forward, get_num_frames_with_most_features, get_mm_max_tokens_per_item, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -26,10 +26,10 @@
-from collections.abc import Callable, Iterable, Mapping, Sequence, Set
+from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence, Set
-from typing import Annotated, Any, Literal, TypeAlias
+from typing import Annotated, Any, ClassVar, Literal, TypeAlias, cast
@@ -100,11 +100,19 @@
-from vllm.utils.torch_utils import set_default_torch_dtype
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +547/-23
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49417 - [Bugfix] MiniCPM-V 4.6: fix ViT self-attn qkv weight loading

- Link: https://github.com/vllm-project/vllm/pull/49417
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `6623fe5b4ec7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-13, 47 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +6/-13 (19 lines); hunks: -674,14 +674,6 @@ def get_num_image_tokens(; -729,10 +721,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; symbols: get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn, __init__, forward, touching `get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +6/-13 (19 lines); hunks: -674,14 +674,6 @@ def get_num_image_tokens(; -729,10 +721,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; symbols: get_num_image_tokens, MiniCPMV4_6ViTWindowAttentionSelfAttn, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -674,14 +674,6 @@ def get_num_image_tokens(
-    hf_to_vllm_mapper = WeightsMapper(
-        orig_to_new_stacked={
-            ".q_proj": (".qkv_proj", "q"),
-            ".k_proj": (".qkv_proj", "k"),
-            ".v_proj": (".qkv_proj", "v"),
-        }
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +6/-13
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- Link: https://github.com/vllm-project/vllm/pull/52136
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`, `vllm/transformers_utils/processors/minicpmo.py`, `vllm/transformers_utils/processors/minicpmv.py`; associated commits `8c1557a79c53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2002 files, +15050/-14295, 84301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +14/-22 (36 lines); hunks: -124,13 +124,12; -152,11 +151,10 @@ class MiniCPMVImagePixelInputs(TensorSchema):; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, __init__, get_1d_sincos_pos_embed_from_temporal_size, touching `MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, __init__`; `vllm/transformers_utils/processors/minicpmo.py` modified +7/-15 (22 lines); hunks: -14,9 +14,7; -35,8 +33,7; symbols: for, MiniCPMOProcessor, audio_feature_extract, touching `for, MiniCPMOProcessor, audio_feature_extract`; `vllm/model_executor/models/minicpmo.py` modified +8/-11 (19 lines); hunks: -131,13 +131,12; -163,8 +162,7 @@ class MiniCPMOAudioFeatureInputs(TensorSchema):; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, __init__, MiniCPMO, touching `MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, __init__`; `vllm/model_executor/models/minicpmv4_6.py` modified +10/-6 (16 lines); hunks: -542,19 +542,22 @@ def _get_downsample_mode(; -855,7 +858,8 @@ def forward(; symbols: _get_downsample_mode, _compute_visual_tokens, forward, MiniCPMV4_6DownsampleMLP, touching `_get_downsample_mode, _compute_visual_tokens, forward`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +14/-22 (36 lines); hunks: -124,13 +124,12; -152,11 +151,10 @@ class MiniCPMVImagePixelInputs(TensorSchema):; symbols: MiniCPMVImagePixelInputs, MiniCPMVImageEmbeddingInputs, __init__, get_1d_sincos_pos_embed_from_temporal_size
  - `vllm/transformers_utils/processors/minicpmo.py` modified +7/-15 (22 lines); hunks: -14,9 +14,7; -35,8 +33,7; symbols: for, MiniCPMOProcessor, audio_feature_extract
  - `vllm/model_executor/models/minicpmo.py` modified +8/-11 (19 lines); hunks: -131,13 +131,12; -163,8 +162,7 @@ class MiniCPMOAudioFeatureInputs(TensorSchema):; symbols: MiniCPMOAudioFeatureInputs, MiniCPMOAudioEmbeddingInputs, __init__, MiniCPMO
  - `vllm/model_executor/models/minicpmv4_6.py` modified +10/-6 (16 lines); hunks: -542,19 +542,22 @@ def _get_downsample_mode(; -855,7 +858,8 @@ def forward(; symbols: _get_downsample_mode, _compute_visual_tokens, forward, MiniCPMV4_6DownsampleMLP
  - `vllm/transformers_utils/processors/minicpmv.py` modified +5/-9 (14 lines); hunks: -13,9 +13,7; -36,8 +34,7; symbols: for, MiniCPMVProcessor, __call__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -124,13 +124,12 @@
-    """
-    Dimensions:
-        - bns: Batch size * number of images * number of slices
-        - bn: Batch size * number of images
-        - c: Number of channels
-        - h: Height
diff -- vllm/transformers_utils/processors/minicpmo.py
@@ -14,9 +14,7 @@
-"""
-Processor class for MiniCPMO.
-"""
+"""Processor class for MiniCPMO."""
@@ -35,8 +33,7 @@
-    r"""
diff -- vllm/model_executor/models/minicpmo.py
@@ -131,13 +131,12 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +14/-22; `vllm/transformers_utils/processors/minicpmo.py` modified +7/-15; `vllm/model_executor/models/minicpmo.py` modified +8/-11; `vllm/model_executor/models/minicpmv4_6.py` modified +10/-6; `vllm/transformers_utils/processors/minicpmv.py` modified +5/-9
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/transformers_utils/processors/minicpmo.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53610
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `0b9e018fb941`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +1056/-1331, 4358 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +7/-7 (14 lines); hunks: -1059,28 +1059,28 @@ def _call_hf_processor_on_prompts(; symbols: _call_hf_processor_on_prompts, _apply_hf_processor_main, _get_prompt_updates, touching `_call_hf_processor_on_prompts, _apply_hf_processor_main, _get_prompt_updates`; `vllm/model_executor/models/minicpmo.py` modified +1/-1 (2 lines); hunks: -445,7 +445,7 @@ def process_audios(; symbols: process_audios, touching `process_audios`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +7/-7 (14 lines); hunks: -1059,28 +1059,28 @@ def _call_hf_processor_on_prompts(; symbols: _call_hf_processor_on_prompts, _apply_hf_processor_main, _get_prompt_updates
  - `vllm/model_executor/models/minicpmo.py` modified +1/-1 (2 lines); hunks: -445,7 +445,7 @@ def process_audios(; symbols: process_audios
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1059,28 +1059,28 @@ def _call_hf_processor_on_prompts(
-        hf_processor_mm_kwargs: Mapping[str, object],
+        hf_kwargs: Mapping[str, object],
-        valid_mm_items = mm_items.select(
-            {k for k, c in mm_items.get_all_counts().items() if c > 0}
+        mm_data, hf_kwargs, passthrough_data = self._get_hf_mm_inputs(
+            mm_items, hf_kwargs
diff -- vllm/model_executor/models/minicpmo.py
@@ -445,7 +445,7 @@ def process_audios(
-        if (audios := mm_data.get("audios")) is None:
+        if (audios := mm_data.get("audio")) is None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +7/-7; `vllm/model_executor/models/minicpmo.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57212 - [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings

- Link: https://github.com/vllm-project/vllm/pull/57212
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `651a88c09ac6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 693 files, +2088/-4171, 20776 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +1/-2 (3 lines); hunks: -858,8 +858,7 @@ def forward(; symbols: forward, MiniCPMV4_6DownsampleMLP, __init__, touching `forward, MiniCPMV4_6DownsampleMLP, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +1/-2 (3 lines); hunks: -858,8 +858,7 @@ def forward(; symbols: forward, MiniCPMV4_6DownsampleMLP, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -858,8 +858,7 @@ def forward(
-    act/linear_2 (instead of pre_norm + Sequential(mlp.0/mlp.2)).
-    """
+    act/linear_2 (instead of pre_norm + Sequential(mlp.0/mlp.2))."""
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57576 - [Multimodal] Type dummy options per modality

- Link: https://github.com/vllm-project/vllm/pull/57576
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `8a5cf5438728`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 93 files, +461/-720, 3441 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +5/-9 (14 lines); hunks: -45,9 +45,8; -848,9 +847,8 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`; `vllm/model_executor/models/minicpmo.py` modified +4/-8 (12 lines); hunks: -40,7 +40,7; -402,22 +402,18 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +5/-9 (14 lines); hunks: -45,9 +45,8; -848,9 +847,8 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
  - `vllm/model_executor/models/minicpmo.py` modified +4/-8 (12 lines); hunks: -40,7 +40,7; -402,22 +402,18 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -45,9 +45,8 @@
-    BaseDummyOptions,
-    VideoDummyOptions,
+    MultiModalDummyOptions,
@@ -848,9 +847,8 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions],
+        mm_options: MultiModalDummyOptions,
diff -- vllm/model_executor/models/minicpmo.py
@@ -40,7 +40,7 @@
-from vllm.config.multimodal import AudioDummyOptions, BaseDummyOptions
+from vllm.config.multimodal import MultiModalDummyOptions
@@ -402,22 +402,18 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions],
+        mm_options: MultiModalDummyOptions,
-        num_audios = mm_counts.get("audio", 0)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +5/-9; `vllm/model_executor/models/minicpmo.py` modified +4/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58002 - [Refactor] Remove dead code multiple places

- Link: https://github.com/vllm-project/vllm/pull/58002
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/transformers_utils/processors/minicpmo.py`; associated commits `fae5cbfc8b7e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +3/-585, 743 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/processors/minicpmo.py` modified +1/-65 (66 lines); hunks: -17,12 +17,11; -522,66 +521,3 @@ def pad(; symbols: for, pad, MelSpectrogramFeatures, __init__, touching `for, pad, MelSpectrogramFeatures`.
- Code diff details:
  - `vllm/transformers_utils/processors/minicpmo.py` modified +1/-65 (66 lines); hunks: -17,12 +17,11; -522,66 +521,3 @@ def pad(; symbols: for, pad, MelSpectrogramFeatures, __init__
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/minicpmo.py
@@ -17,12 +17,11 @@
-from typing import Literal, TypeAlias
+from typing import TypeAlias
-import torchaudio
@@ -522,66 +521,3 @@ def pad(
-class MelSpectrogramFeatures(torch.nn.Module):
-    def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/processors/minicpmo.py` modified +1/-65
- Risk and verification: Runtime changes concentrate in `vllm/transformers_utils/processors/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58234 - [MoE] Use GateLinear for all MoE models

- Link: https://github.com/vllm-project/vllm/pull/58234
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`; associated commits `de6674b0023b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +221/-225, 1257 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm.py` modified +6/-5 (11 lines); hunks: -43,12 +43,15; -109,12 +112,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm.py` modified +6/-5 (11 lines); hunks: -43,12 +43,15; -109,12 +112,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm.py
@@ -43,12 +43,15 @@
-from vllm.model_executor.layers.fused_moe import fused_experts, fused_topk
+from vllm.model_executor.layers.fused_moe import (
+    GateLinear,
+    fused_experts,
+    fused_topk,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm.py` modified +6/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58550 - [Chore] Use Transformers v5 names and drop redundant processor `use_fast`

- Link: https://github.com/vllm-project/vllm/pull/58550
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`, `vllm/model_executor/models/minicpm_eagle.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `d881812500b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 218 files, +869/-813, 6698 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +9/-9 (18 lines); hunks: -36,7 +36,7; -468,7 +468,7 @@ def forward(; symbols: forward, get_version_by_config, __init__, init_llm, touching `forward, get_version_by_config, __init__`; `vllm/model_executor/models/minicpm.py` modified +3/-3 (6 lines); hunks: -31,7 +31,7; -316,7 +316,7 @@ def forward(; symbols: forward, MiniCPMDecoderLayer, __init__, _init_layers, touching `forward, MiniCPMDecoderLayer, __init__`; `vllm/model_executor/models/minicpm3.py` modified +3/-3 (6 lines); hunks: -27,7 +27,7; -52,7 +52,7; symbols: MiniCPM3Attention, __init__, MiniCPM3Model, _init_layers, touching `MiniCPM3Attention, __init__, MiniCPM3Model`; `vllm/model_executor/models/minicpm_eagle.py` modified +3/-3 (6 lines); hunks: -30,7 +30,7; -68,7 +68,7 @@ class _EagleMiniCPMSupportsPP:; symbols: _EagleMiniCPMSupportsPP, EagleMiniCPMDecoderLayer, __init__, _init_layers, touching `_EagleMiniCPMSupportsPP, EagleMiniCPMDecoderLayer, __init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +9/-9 (18 lines); hunks: -36,7 +36,7; -468,7 +468,7 @@ def forward(; symbols: forward, get_version_by_config, __init__, init_llm
  - `vllm/model_executor/models/minicpm.py` modified +3/-3 (6 lines); hunks: -31,7 +31,7; -316,7 +316,7 @@ def forward(; symbols: forward, MiniCPMDecoderLayer, __init__, _init_layers
  - `vllm/model_executor/models/minicpm3.py` modified +3/-3 (6 lines); hunks: -27,7 +27,7; -52,7 +52,7; symbols: MiniCPM3Attention, __init__, MiniCPM3Model, _init_layers
  - `vllm/model_executor/models/minicpm_eagle.py` modified +3/-3 (6 lines); hunks: -30,7 +30,7; -68,7 +68,7 @@ class _EagleMiniCPMSupportsPP:; symbols: _EagleMiniCPMSupportsPP, EagleMiniCPMDecoderLayer, __init__, _init_layers
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -36,7 +36,7 @@
-from transformers import BatchFeature, PretrainedConfig
+from transformers import BatchFeature, PreTrainedConfig
@@ -468,7 +468,7 @@ def forward(
-def get_version_by_config(config: PretrainedConfig) -> tuple[int, ...]:
+def get_version_by_config(config: PreTrainedConfig) -> tuple[int, ...]:
@@ -1235,7 +1235,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
diff -- vllm/model_executor/models/minicpm.py
@@ -31,7 +31,7 @@
-from transformers import PretrainedConfig
+from transformers import PreTrainedConfig
@@ -316,7 +316,7 @@ def forward(
-        config: PretrainedConfig,
+        config: PreTrainedConfig,
@@ -427,7 +427,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
diff -- vllm/model_executor/models/minicpm3.py
@@ -27,7 +27,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +9/-9; `vllm/model_executor/models/minicpm.py` modified +3/-3; `vllm/model_executor/models/minicpm3.py` modified +3/-3; `vllm/model_executor/models/minicpm_eagle.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpm.py`, `vllm/model_executor/models/minicpm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60522 - [Misc] mv chat_utils.py to renderers.

- Link: https://github.com/vllm-project/vllm/pull/60522
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/minicpm5xml_tool_parser.py`; associated commits `c1692c85f162`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 101 files, +185/-187, 1564 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +1/-1 (2 lines); hunks: -7,7 +7,6; -22,6 +21,7.
- Code diff details:
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +1/-1 (2 lines); hunks: -7,7 +7,6; -22,6 +21,7
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/minicpm5xml_tool_parser.py
@@ -7,7 +7,6 @@
-from vllm.entrypoints.chat_utils import make_tool_call_id
@@ -22,6 +21,7 @@
+from vllm.renderers.chat_utils import make_tool_call_id
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/minicpm5xml_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58674 - [Model] Support MiniCPM-V 4.7

- Link: https://github.com/vllm-project/vllm/pull/58674
- Status/date: merged / 2026-10-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_minicpmv.py`, `tests/model_executor/test_minicpmv4_7.py`, `tests/parser/engine/test_minicpmv_reasoning.py`, `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv4_7.py` and 7 files; associated commits `c85616efc6f0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +2368/-64, 2670 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_7.py` added +764/-0 (764 lines); hunks: -0,0 +1,764; symbols: MiniCPMV4_7ProcessingInfo, _mm_max_slice_nums, _configured_max_slice_nums, get_hf_processor, touching `MiniCPMV4_7ProcessingInfo, _mm_max_slice_nums, _configured_max_slice_nums`; `tests/parser/engine/test_minicpmv_reasoning.py` added +459/-0 (459 lines); hunks: -0,0 +1,459; symbols: mock_tokenizer, request_obj, _make_parser, test_reasoning_parser_is_registered, touching `mock_tokenizer, request_obj, _make_parser`; `vllm/model_executor/models/minicpmv4_6.py` modified +272/-63 (335 lines); hunks: -45,6 +45,7; -87,35 +88,186 @@ def _minicpmv4_6_field_config(hf_inputs: Mapping[str, torch...; symbols: _minicpmv4_6_field_config, _expand_flags, _vision_downsample_mode, _select_vision_items, touching `_minicpmv4_6_field_config, _expand_flags, _vision_downsample_mode`; `tests/model_executor/test_minicpmv4_7.py` added +310/-0 (310 lines); hunks: -0,0 +1,310; symbols: test_canvas_mrope_sizes_survive_prefix_cache_stripping, test_modality_mm_kwargs_resolution, read, test_vit_merger_qkv_is_stacked_before_load, touching `test_canvas_mrope_sizes_survive_prefix_cache_stripping, test_modality_mm_kwargs_resolution, read`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_7.py` added +764/-0 (764 lines); hunks: -0,0 +1,764; symbols: MiniCPMV4_7ProcessingInfo, _mm_max_slice_nums, _configured_max_slice_nums, get_hf_processor
  - `tests/parser/engine/test_minicpmv_reasoning.py` added +459/-0 (459 lines); hunks: -0,0 +1,459; symbols: mock_tokenizer, request_obj, _make_parser, test_reasoning_parser_is_registered
  - `vllm/model_executor/models/minicpmv4_6.py` modified +272/-63 (335 lines); hunks: -45,6 +45,7; -87,35 +88,186 @@ def _minicpmv4_6_field_config(hf_inputs: Mapping[str, torch...; symbols: _minicpmv4_6_field_config, _expand_flags, _vision_downsample_mode, _select_vision_items
  - `tests/model_executor/test_minicpmv4_7.py` added +310/-0 (310 lines); hunks: -0,0 +1,310; symbols: test_canvas_mrope_sizes_survive_prefix_cache_stripping, test_modality_mm_kwargs_resolution, read, test_vit_merger_qkv_is_stacked_before_load
  - `tests/model_executor/test_minicpmv.py` modified +114/-0 (114 lines); hunks: -6,6 +6,9; -54,3 +57,114 @@ def test_image_and_video_embeds_stay_in_their_own_modality():; symbols: test_image_and_video_embeds_stay_in_their_own_modality, TestPerItemMergerFlags, test_expand_flags_broadcasts_a_single_value, test_expand_flags_keeps_per_item_values
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_7.py
@@ -0,0 +1,764 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only MiniCPM-V 4.7 model.
+Same vision/LLM stack as MiniCPM-V 4.6, plus canvas 3D M-RoPE.
+"""
+import math
diff -- tests/parser/engine/test_minicpmv_reasoning.py
@@ -0,0 +1,459 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tests for the MiniCPM-V family parser."""
+import pytest
+from tests.parser.engine.conftest import make_mock_tokenizer
+from tests.parser.engine.streaming_helpers import simulate_reasoning_streaming
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -45,6 +45,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_7.py` added +764/-0; `vllm/model_executor/models/minicpmv4_6.py` modified +272/-63; `vllm/reasoning/minicpmv_reasoning_parser.py` added +16/-0; `vllm/parser/minicpmv.py` added +405/-0
  - tests: `tests/parser/engine/test_minicpmv_reasoning.py` added +459/-0; `tests/model_executor/test_minicpmv4_7.py` added +310/-0; `tests/model_executor/test_minicpmv.py` modified +114/-0
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_minicpmv_reasoning.py`, `tests/model_executor/test_minicpmv4_7.py`, `tests/model_executor/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/openbmb/MiniCPM-V-4.6.yaml`, `recipes/models/openbmb/MiniCPM5-1B.yaml`, `recipes/models/openbmb/MiniCPM5-2B.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/openbmb/MiniCPM5-1B.yaml` added +128/-0 (128 lines); hunks: -0,0 +1,128; symbols: open, touching `open`; `recipes/models/openbmb/MiniCPM5-2B.yaml` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: open, touching `open`; `recipes/models/openbmb/MiniCPM-V-4.6.yaml` added +120/-0 (120 lines); hunks: -0,0 +1,120.
- Code diff details:
  - `recipes/models/openbmb/MiniCPM5-1B.yaml` added +128/-0 (128 lines); hunks: -0,0 +1,128; symbols: open
  - `recipes/models/openbmb/MiniCPM5-2B.yaml` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: open
  - `recipes/models/openbmb/MiniCPM-V-4.6.yaml` added +120/-0 (120 lines); hunks: -0,0 +1,120
- Key code excerpts:

```diff
diff -- recipes/models/openbmb/MiniCPM5-1B.yaml
@@ -0,0 +1,128 @@
+meta:
+  title: "MiniCPM5-1B"
+  slug: "minicpm5-1b"
+  provider: "MiniCPM (OpenBMB)"
+  description: "MiniCPM5-1B — dense 1B on-device LLM with hybrid Think/No-Think reasoning, native 128K context, and strong agentic tool use, built on the standard Llama architectu
+  date_added: 2026-06-02
diff -- recipes/models/openbmb/MiniCPM5-2B.yaml
@@ -0,0 +1,123 @@
+meta:
+  title: "MiniCPM5-2B"
+  slug: "minicpm5-2b"
+  provider: "MiniCPM (OpenBMB)"
+  description: "MiniCPM5-2B — dense 2B LLM with hybrid Think/No-Think reasoning, native 128K context, and native tool calling support, built on the standard Llama architecture"
+  date_added: 2026-09-07
diff -- recipes/models/openbmb/MiniCPM-V-4.6.yaml
@@ -0,0 +1,120 @@
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/openbmb/MiniCPM5-1B.yaml` added +128/-0; `recipes/models/openbmb/MiniCPM5-2B.yaml` added +123/-0; `recipes/models/openbmb/MiniCPM-V-4.6.yaml` added +120/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/openbmb/MiniCPM5-1B.yaml`, `recipes/models/openbmb/MiniCPM5-2B.yaml`, `recipes/models/openbmb/MiniCPM-V-4.6.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55485 - [MyPy][4/N] Fix mypy errors in medium-hard tests/ dirs

- Link: https://github.com/vllm-project/vllm/pull/55485
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_minicpmv.py`; associated commits `cc8a41f32842`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +1135/-674, 5375 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/model_executor/test_minicpmv.py` modified +34/-16 (50 lines); hunks: -15,14 +15,24; -37,10 +47,10 @@ def test_video_embeds_reach_the_vision_parser():; symbols: make_model, make_model_4_6, new_model_4_6, test_video_embeds_reach_the_vision_parser, touching `make_model, make_model_4_6, new_model_4_6`; `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0 (8 lines); hunks: -672,10 +672,18 @@ def get_warmup_keys(; symbols: get_warmup_keys, TritonKernelDispatcher, __call__, register_warmup, touching `get_warmup_keys, TritonKernelDispatcher, __call__`; `vllm/renderers/params.py` modified +17/-3 (20 lines); hunks: -1,7 +1,7; -554,6 +554,20 @@ def _validate_tokens(self, tokenizer: TokenizerLike | None,...; symbols: _validate_tokens, apply_post_tokenization, touching `_validate_tokens, apply_post_tokenization`; `vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3 (4 lines); hunks: -238,9 +238,7 @@ class EMABackpressureDetector(BackpressureDetector):; symbols: EMABackpressureDetector, default_config, touching `EMABackpressureDetector, default_config`.
- Code diff details:
  - `tests/model_executor/test_minicpmv.py` modified +34/-16 (50 lines); hunks: -15,14 +15,24; -37,10 +47,10 @@ def test_video_embeds_reach_the_vision_parser():; symbols: make_model, make_model_4_6, new_model_4_6, test_video_embeds_reach_the_vision_parser
  - `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0 (8 lines); hunks: -672,10 +672,18 @@ def get_warmup_keys(; symbols: get_warmup_keys, TritonKernelDispatcher, __call__, register_warmup
  - `vllm/renderers/params.py` modified +17/-3 (20 lines); hunks: -1,7 +1,7; -554,6 +554,20 @@ def _validate_tokens(self, tokenizer: TokenizerLike | None,...; symbols: _validate_tokens, apply_post_tokenization
  - `vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3 (4 lines); hunks: -238,9 +238,7 @@ class EMABackpressureDetector(BackpressureDetector):; symbols: EMABackpressureDetector, default_config
  - `vllm/v1/metrics/ray_wrappers.py` modified +2/-1 (3 lines); hunks: -2,6 +2,7; -58,7 +59,7 @@ def _build_tags(self, *labels, **labelskwargs) -> dict[str, str]:; symbols: _build_tags, labels
- Key code excerpts:

```diff
diff -- tests/model_executor/test_minicpmv.py
@@ -15,14 +15,24 @@
-    return object.__new__(MiniCPMV2_6)
+    return object.__new__(MiniCPMV2_6)  # type: ignore[type-abstract]  # protocol attrs unset
-def make_model_4_6() -> MiniCPMV4_6ForConditionalGeneration:
-    model = object.__new__(MiniCPMV4_6ForConditionalGeneration)
-    model._process_vision_input = lambda vision_input, use_vit_merger=None: [
-        vision_input["image_embeds"]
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
```

- Extracted files (not manually reviewed):
  - tests: `tests/model_executor/test_minicpmv.py` modified +34/-16
  - runtime: `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0; `vllm/renderers/params.py` modified +17/-3; `vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3; `vllm/v1/metrics/ray_wrappers.py` modified +2/-1; `vllm/assets/audio.py` modified +1/-1; `vllm/engine/protocol.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/model_executor/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62142 - [MyPy][5/N] Fix mypy errors in hard tests/ dirs and enforce follow-imports=silent

- Link: https://github.com/vllm-project/vllm/pull/62142
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; associated commits `1e330b1019b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 118 files, +1110/-524, 5170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +1/-0 (1 lines); hunks: -394,6 +394,7 @@ def test_extract_tool_calls_streaming_incremental_arguments(; symbols: test_extract_tool_calls_streaming_incremental_arguments, touching `test_extract_tool_calls_streaming_incremental_arguments`.
- Code diff details:
  - `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +1/-0 (1 lines); hunks: -394,6 +394,7 @@ def test_extract_tool_calls_streaming_incremental_arguments(; symbols: test_extract_tool_calls_streaming_incremental_arguments
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_minicpm5xml_tool_parser.py
@@ -394,6 +394,7 @@ def test_extract_tool_calls_streaming_incremental_arguments(
+            assert delta.tool_calls[0].function is not None
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62622 - [Model][ROCm] Add Muse Spark Open support on ROCm

- Link: https://github.com/vllm-project/vllm/pull/62622
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; associated commits `6ab6bff1b6c7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 91 files, +12799/-234, 14112 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +8/-2 (10 lines); hunks: -119,15 +119,21 @@ def test_registered_in_tool_parser_manager() -> None:; symbols: test_registered_in_tool_parser_manager, test_adjust_request_skip_special_tokens, test_adjust_request_tool_choice_none, test_no_tool_call, touching `test_registered_in_tool_parser_manager, test_adjust_request_skip_special_tokens, test_adjust_request_tool_choice_none`; `vllm/models/muse_spark/amd/model.py` added +1164/-0 (1164 lines); hunks: -0,0 +1,1164; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod, apply, touching `_supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod`; `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0 (946 lines); hunks: -0,0 +1,946; `vllm/models/muse_spark/common/processor.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: PreprocessConfig, token_patch_height, token_patch_width, NativeVariableSizeImageTransformError, touching `PreprocessConfig, token_patch_height, token_patch_width`.
- Code diff details:
  - `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +8/-2 (10 lines); hunks: -119,15 +119,21 @@ def test_registered_in_tool_parser_manager() -> None:; symbols: test_registered_in_tool_parser_manager, test_adjust_request_skip_special_tokens, test_adjust_request_tool_choice_none, test_no_tool_call
  - `vllm/models/muse_spark/amd/model.py` added +1164/-0 (1164 lines); hunks: -0,0 +1,1164; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod, apply
  - `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0 (946 lines); hunks: -0,0 +1,946
  - `vllm/models/muse_spark/common/processor.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: PreprocessConfig, token_patch_height, token_patch_width, NativeVariableSizeImageTransformError
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` added +826/-0 (826 lines); hunks: -0,0 +1,826; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, validate_mxfp4_deployment, validate_fp8_deployment
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_minicpm5xml_tool_parser.py
@@ -119,15 +119,21 @@ def test_registered_in_tool_parser_manager() -> None:
-    assert request.skip_special_tokens is True
+    assert (
+        request.to_sampling_params(1, default_sampling_params={}).skip_special_tokens
+        is True
+    )
-    assert adjusted.skip_special_tokens is True
diff -- vllm/models/muse_spark/amd/model.py
@@ -0,0 +1,1164 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MuseSpark1x text model for AMD ROCm GPUs."""
+import functools
+import math
+from collections.abc import Iterable
diff -- rust/src/chat/src/multimodal/models/muse_spark/processor.rs
@@ -0,0 +1,946 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +8/-2
  - runtime: `vllm/models/muse_spark/amd/model.py` added +1164/-0; `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0; `vllm/models/muse_spark/common/processor.py` added +899/-0; `vllm/models/muse_spark/amd/muse_moe_runner.py` added +826/-0; `vllm/models/muse_spark/common/vision.py` added +783/-0; `rust/src/chat/src/multimodal/models/muse_spark.rs` added +624/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63095 - [model] Support MiniCPM-OCR 1.0

- Link: https://github.com/vllm-project/vllm/pull/63095
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_minicpm_ocr.py`, `vllm/model_executor/models/minicpm_ocr.py`; associated commits `18343393b4da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +1058/-0, 1081 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_minicpm_ocr.py` added +635/-0 (635 lines); hunks: -0,0 +1,635; symbols: ensure_divide, _StubImageProcessor, find_best_resize, get_refine_size, touching `ensure_divide, _StubImageProcessor, find_best_resize`; `vllm/model_executor/models/minicpm_ocr.py` added +413/-0 (413 lines); hunks: -0,0 +1,413; symbols: MiniCPMOcrProcessingInfo, _pinned_image_processor, get_image_size_with_most_features, get_video_frame_size_with_most_features, touching `MiniCPMOcrProcessingInfo, _pinned_image_processor, get_image_size_with_most_features`.
- Code diff details:
  - `tests/models/multimodal/processing/test_minicpm_ocr.py` added +635/-0 (635 lines); hunks: -0,0 +1,635; symbols: ensure_divide, _StubImageProcessor, find_best_resize, get_refine_size
  - `vllm/model_executor/models/minicpm_ocr.py` added +413/-0 (413 lines); hunks: -0,0 +1,413; symbols: MiniCPMOcrProcessingInfo, _pinned_image_processor, get_image_size_with_most_features, get_video_frame_size_with_most_features
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_minicpm_ocr.py
@@ -0,0 +1,635 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MiniCPM-OCR semantics that differ from MiniCPM-V 4.6.
+The model code is inherited wholesale, so what needs pinning is the image
+geometry: the `"4x"` patch-grid alignment, and the fact that the image
+placeholder is measured from the `target_sizes` the image processor returned
diff -- vllm/model_executor/models/minicpm_ocr.py
@@ -0,0 +1,413 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only MiniCPM-OCR model.
+Same vision/LLM stack as MiniCPM-V 4.6. ``MiniCPMOcrForConditionalGeneration``
+is a plain subclass of ``MiniCPMV4_6ForConditionalGeneration`` in transformers
+too; what differs is the image geometry:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_minicpm_ocr.py` added +635/-0
  - runtime: `vllm/model_executor/models/minicpm_ocr.py` added +413/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_minicpm_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64105 - [BugFix]/minicpm ocr downsample mode

- Link: https://github.com/vllm-project/vllm/pull/64105
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_minicpm_ocr.py`, `vllm/model_executor/models/minicpm_ocr.py`; associated commits `3966924d5663`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +47/-8, 143 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_minicpm_ocr.py` modified +44/-8 (52 lines); hunks: -50,21 +50,32 @@ class _StubImageProcessor:; -74,6 +85,7 @@ def get_refine_size(; symbols: _StubImageProcessor, find_best_resize, get_refine_size, test_4x_mode_aligns_the_patch_grid_to_two_patches, touching `_StubImageProcessor, find_best_resize, get_refine_size`; `vllm/model_executor/models/minicpm_ocr.py` modified +3/-0 (3 lines); hunks: -147,6 +147,7 @@ def _compute_visual_tokens(; -156,6 +157,7 @@ def _compute_visual_tokens(; symbols: _compute_visual_tokens, touching `_compute_visual_tokens`.
- Code diff details:
  - `tests/models/multimodal/processing/test_minicpm_ocr.py` modified +44/-8 (52 lines); hunks: -50,21 +50,32 @@ class _StubImageProcessor:; -74,6 +85,7 @@ def get_refine_size(; symbols: _StubImageProcessor, find_best_resize, get_refine_size, test_4x_mode_aligns_the_patch_grid_to_two_patches
  - `vllm/model_executor/models/minicpm_ocr.py` modified +3/-0 (3 lines); hunks: -147,6 +147,7 @@ def _compute_visual_tokens(; -156,6 +157,7 @@ def _compute_visual_tokens(; symbols: _compute_visual_tokens
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_minicpm_ocr.py
@@ -50,21 +50,32 @@ class _StubImageProcessor:
-        self, image_size, scale_resolution, patch_size, allow_upscale=False
+        self,
+        image_size,
+        scale_resolution,
+        patch_size,
+        downsample_mode,
diff -- vllm/model_executor/models/minicpm_ocr.py
@@ -147,6 +147,7 @@ def _compute_visual_tokens(
+                downsample_mode=image_processor.downsample_mode,
@@ -156,6 +157,7 @@ def _compute_visual_tokens(
+            downsample_mode=image_processor.downsample_mode,
@@ -164,6 +166,7 @@ def _compute_visual_tokens(
+            downsample_mode=image_processor.downsample_mode,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_minicpm_ocr.py` modified +44/-8
  - runtime: `vllm/model_executor/models/minicpm_ocr.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_minicpm_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64049 - [CI] Bump Transformers version to 5.21.1

- Link: https://github.com/vllm-project/vllm/pull/64049
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `8d4c96804bbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +23/-9, 137 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +14/-0 (14 lines); hunks: -7,6 +7,8; -122,6 +124,12 @@ def _expand_flags(value: object, num_items: int) -> list[bo...; symbols: _expand_flags, _vision_downsample_mode, _compute_visual_tokens, touching `_expand_flags, _vision_downsample_mode, _compute_visual_tokens`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +14/-0 (14 lines); hunks: -7,6 +7,8; -122,6 +124,12 @@ def _expand_flags(value: object, num_items: int) -> list[bo...; symbols: _expand_flags, _vision_downsample_mode, _compute_visual_tokens
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -7,6 +7,8 @@
+import transformers
+from packaging.version import Version
@@ -122,6 +124,12 @@ def _expand_flags(value: object, num_items: int) -> list[bool | None]:
+# Transformers >= 5.21 sizes images by the `downsample_mode` merge factor
+RESIZE_TAKES_DOWNSAMPLE_MODE = Version(transformers.__version__) >= Version(
+    "5.21.0.dev0"
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +14/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64342 - [CI] Fix mypy multimodels tests folder

- Link: https://github.com/vllm-project/vllm/pull/64342
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_minicpmv.py`; associated commits `83bae4923f65`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 58 files, +319/-159, 1677 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_minicpmv.py` modified +4/-0 (4 lines); hunks: -6,6 +6,7; -21,6 +22,7 @@ def test_get_hf_processor_for_same_model_different_kwargs(mode...; symbols: test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_different_models, touching `test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_different_models`; `vllm/config/multimodal.py` modified +7/-7 (14 lines); hunks: -212,31 +212,31 @@ def _merge_mm_processor_kwargs(; symbols: _merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions, ImageDummyOptions, touching `_merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions`; `vllm/model_executor/models/ming_v3_asr.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -441,7 +441,7 @@ def get_speech_to_text_config(; symbols: get_speech_to_text_config, get_generation_prompt, touching `get_speech_to_text_config, get_generation_prompt`; `vllm/model_executor/models/interfaces.py` modified +1/-1 (2 lines); hunks: -736,7 +736,7 @@ class SupportsLoRA(Protocol):; symbols: SupportsLoRA, touching `SupportsLoRA`.
- Code diff details:
  - `tests/models/multimodal/processing/test_minicpmv.py` modified +4/-0 (4 lines); hunks: -6,6 +6,7; -21,6 +22,7 @@ def test_get_hf_processor_for_same_model_different_kwargs(mode...; symbols: test_get_hf_processor_for_same_model_different_kwargs, test_image_processor_for_different_models
  - `vllm/config/multimodal.py` modified +7/-7 (14 lines); hunks: -212,31 +212,31 @@ def _merge_mm_processor_kwargs(; symbols: _merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions, ImageDummyOptions
  - `vllm/model_executor/models/ming_v3_asr.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -441,7 +441,7 @@ def get_speech_to_text_config(; symbols: get_speech_to_text_config, get_generation_prompt
  - `vllm/model_executor/models/interfaces.py` modified +1/-1 (2 lines); hunks: -736,7 +736,7 @@ class SupportsLoRA(Protocol):; symbols: SupportsLoRA
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_minicpmv.py
@@ -6,6 +6,7 @@
+from vllm.model_executor.models.minicpmv import MiniCPMVProcessingInfo
@@ -21,6 +22,7 @@ def test_get_hf_processor_for_same_model_different_kwargs(model_id: str):
+    assert isinstance(info, MiniCPMVProcessingInfo)
@@ -42,13 +44,15 @@ def test_image_processor_for_different_models(model_ids):
+    assert isinstance(first_processor.info, MiniCPMVProcessingInfo)
+    assert isinstance(second_processor.info, MiniCPMVProcessingInfo)
diff -- vllm/config/multimodal.py
@@ -212,31 +212,31 @@ def _merge_mm_processor_kwargs(
-    count: int = Field(999, ge=0)
+    count: int = Field(default=999, ge=0)
-    num_frames: int | None = Field(None, gt=0)
-    width: int | None = Field(None, gt=0)
-    height: int | None = Field(None, gt=0)
+    num_frames: int | None = Field(default=None, gt=0)
diff -- vllm/model_executor/models/ming_v3_asr.py
@@ -58,7 +58,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_minicpmv.py` modified +4/-0
  - runtime: `vllm/config/multimodal.py` modified +7/-7; `vllm/model_executor/models/ming_v3_asr.py` modified +2/-2; `vllm/model_executor/models/interfaces.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64518 - [Bugfix][Tool Parser] Keep raw text for string parameters with union/enum/$ref schemas (Muse, MiniCPM5, Poolside)

- Link: https://github.com/vllm-project/vllm/pull/64518
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_minicpm5xml_tool_parser.py`, `vllm/tool_parsers/minicpm5xml_tool_parser.py`; associated commits `1fc9d008ebe8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +455/-151, 1056 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +31/-55 (86 lines); hunks: -27,6 +27,11; -121,35 +126,19 @@ def _parse_arguments(json_value: str) -> tuple[Any, bool]:; symbols: _parse_arguments, _get_argument_type, _coerce_argument_value, _add_argument, touching `_parse_arguments, _get_argument_type, _coerce_argument_value`; `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +24/-0 (24 lines); hunks: -792,3 +792,27 @@ def test_cdata_whitespace_preserved_streaming(self, parser:...; symbols: test_cdata_whitespace_preserved_streaming, foo, test_nullable_string_keeps_raw_text, touching `test_cdata_whitespace_preserved_streaming, foo, test_nullable_string_keeps_raw_text`.
- Code diff details:
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +31/-55 (86 lines); hunks: -27,6 +27,11; -121,35 +126,19 @@ def _parse_arguments(json_value: str) -> tuple[Any, bool]:; symbols: _parse_arguments, _get_argument_type, _coerce_argument_value, _add_argument
  - `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +24/-0 (24 lines); hunks: -792,3 +792,27 @@ def test_cdata_whitespace_preserved_streaming(self, parser:...; symbols: test_cdata_whitespace_preserved_streaming, foo, test_nullable_string_keeps_raw_text
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/minicpm5xml_tool_parser.py
@@ -27,6 +27,11 @@
+from vllm.tool_parsers.schema_types import (
+    ParameterTypes,
+    ParameterTypesCache,
+    convert_value,
+)
@@ -121,35 +126,19 @@ def _parse_arguments(json_value: str) -> tuple[Any, bool]:
diff -- tests/tool_parsers/test_minicpm5xml_tool_parser.py
@@ -792,3 +792,27 @@ def test_cdata_whitespace_preserved_streaming(self, parser: ToolParser) -> None:
+@pytest.mark.parametrize("stream", [False, True])
+@pytest.mark.parametrize(
+    ("param", "expected"),
+    [
+        ('<param name="v">1.10</param>', "1.10"),
+        ('<param name="v">null</param>', None),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +31/-55
  - tests: `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +24/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62702 - [Perf][Core] Keep prompt token ids as int32 buffers

- Link: https://github.com/vllm-project/vllm/pull/62702
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_7.py`; associated commits `fd75a7a9202b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +784/-295, 2228 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_7.py` modified +2/-1 (3 lines); hunks: -15,6 +15,7; -199,7 +200,7 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions, touching `get_mrope_input_positions`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_7.py` modified +2/-1 (3 lines); hunks: -15,6 +15,7; -199,7 +200,7 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_7.py
@@ -15,6 +15,7 @@
+from vllm.utils.torch_utils import token_ids_to_tensor
@@ -199,7 +200,7 @@ def get_mrope_input_positions(
-        input_ids = torch.tensor(input_tokens, dtype=torch.long)
+        input_ids = token_ids_to_tensor(input_tokens)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_7.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_7.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- Link: https://github.com/vllm-project/vllm/pull/64528
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/transformers_utils/processors/minicpmo.py`; associated commits `690364833e80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 286 files, +1345/-954, 5976 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +1/-1 (2 lines); hunks: -661,7 +661,7 @@ def forward(; symbols: forward, touching `forward`; `vllm/transformers_utils/processors/minicpmo.py` modified +1/-1 (2 lines); hunks: -190,7 +190,7 @@ def audio_feature_extract(; symbols: audio_feature_extract, touching `audio_feature_extract`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +1/-1 (2 lines); hunks: -661,7 +661,7 @@ def forward(; symbols: forward
  - `vllm/transformers_utils/processors/minicpmo.py` modified +1/-1 (2 lines); hunks: -190,7 +190,7 @@ def audio_feature_extract(; symbols: audio_feature_extract
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -661,7 +661,7 @@ def forward(
-        for idx, encoder_layer in enumerate(self.layers):
+        for encoder_layer in self.layers:
diff -- vllm/transformers_utils/processors/minicpmo.py
@@ -190,7 +190,7 @@ def audio_feature_extract(
-                for aid, (part, audio) in enumerate(zip(audio_part, audios)):
+                for aid, (_, audio) in enumerate(zip(audio_part, audios)):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +1/-1; `vllm/transformers_utils/processors/minicpmo.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/transformers_utils/processors/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- Link: https://github.com/vllm-project/vllm/pull/65158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_minicpmv4_7.py`, `tests/parser/engine/test_minicpmv_reasoning.py`, `vllm/model_executor/models/minicpm_ocr.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py` and 8 files; associated commits `9b9bd049a736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1847 files, +15690/-15306, 84674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm_ocr.py` modified +39/-39 (78 lines); hunks: -2,25 +2,25; -72,9 +72,9 @@ class MiniCPMOcrProcessingInfo(MiniCPMV4_6ProcessingInfo):; symbols: MiniCPMOcrProcessingInfo, _pinned_image_processor, _compute_visual_tokens, _promote_image_upsize_kwargs, touching `MiniCPMOcrProcessingInfo, _pinned_image_processor, _compute_visual_tokens`; `tests/parser/engine/test_minicpmv_reasoning.py` modified +8/-8 (16 lines); hunks: -62,9 +62,9 @@ def request_obj():; -106,8 +106,8 @@ def test_no_minicpmv_tool_parser_is_registered():; symbols: request_obj, _make_parser, test_no_minicpmv_tool_parser_is_registered, test_tool_calls_are_parsed, touching `request_obj, _make_parser, test_no_minicpmv_tool_parser_is_registered`; `vllm/model_executor/models/minicpmv4_7.py` modified +6/-6 (12 lines); hunks: -372,9 +372,9 @@ def _canvas_layout(; -408,12 +408,12 @@ def _assign_canvas_span(; symbols: _canvas_layout, _assign_canvas_span, _group_end_pos, touching `_canvas_layout, _assign_canvas_span, _group_end_pos`; `vllm/model_executor/models/minicpmv.py` modified +5/-5 (10 lines); hunks: -1483,7 +1483,7 @@ def _mcpmv_normalize_tgt_sizes(; -1516,7 +1516,7 @@ def _mcpmv_pack_flat_pixels(; symbols: _mcpmv_normalize_tgt_sizes, _mcpmv_pack_flat_pixels, _mcpmv_patch_grid_num_patches, _mcpmv_patch_grid_keys, touching `_mcpmv_normalize_tgt_sizes, _mcpmv_pack_flat_pixels, _mcpmv_patch_grid_num_patches`.
- Code diff details:
  - `vllm/model_executor/models/minicpm_ocr.py` modified +39/-39 (78 lines); hunks: -2,25 +2,25; -72,9 +72,9 @@ class MiniCPMOcrProcessingInfo(MiniCPMV4_6ProcessingInfo):; symbols: MiniCPMOcrProcessingInfo, _pinned_image_processor, _compute_visual_tokens, _promote_image_upsize_kwargs
  - `tests/parser/engine/test_minicpmv_reasoning.py` modified +8/-8 (16 lines); hunks: -62,9 +62,9 @@ def request_obj():; -106,8 +106,8 @@ def test_no_minicpmv_tool_parser_is_registered():; symbols: request_obj, _make_parser, test_no_minicpmv_tool_parser_is_registered, test_tool_calls_are_parsed
  - `vllm/model_executor/models/minicpmv4_7.py` modified +6/-6 (12 lines); hunks: -372,9 +372,9 @@ def _canvas_layout(; -408,12 +408,12 @@ def _assign_canvas_span(; symbols: _canvas_layout, _assign_canvas_span, _group_end_pos
  - `vllm/model_executor/models/minicpmv.py` modified +5/-5 (10 lines); hunks: -1483,7 +1483,7 @@ def _mcpmv_normalize_tgt_sizes(; -1516,7 +1516,7 @@ def _mcpmv_pack_flat_pixels(; symbols: _mcpmv_normalize_tgt_sizes, _mcpmv_pack_flat_pixels, _mcpmv_patch_grid_num_patches, _mcpmv_patch_grid_keys
  - `vllm/transformers_utils/processors/minicpmv.py` modified +5/-5 (10 lines); hunks: -71,12 +71,12 @@ def __call__(; symbols: __call__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm_ocr.py
@@ -2,25 +2,25 @@
-Same vision/LLM stack as MiniCPM-V 4.6. ``MiniCPMOcrForConditionalGeneration``
-is a plain subclass of ``MiniCPMV4_6ForConditionalGeneration`` in transformers
+Same vision/LLM stack as MiniCPM-V 4.6. `MiniCPMOcrForConditionalGeneration`
+is a plain subclass of `MiniCPMV4_6ForConditionalGeneration` in transformers
-* ``downsample_mode`` defaults to ``"4x"``, and in that mode
-  ``MiniCPMOcrImageProcessor.find_best_resize`` aligns the patch grid to
diff -- tests/parser/engine/test_minicpmv_reasoning.py
@@ -62,9 +62,9 @@ def request_obj():
-    Everything is built through ``ParserManager`` so the tests exercise the
-    ``DelegatingParser`` the server actually drives, not the parser engine on
-    its own. Tool calling goes through ``qwen3_coder``: MiniCPM-V emits that
+    Everything is built through `ParserManager` so the tests exercise the
+    `DelegatingParser` the server actually drives, not the parser engine on
+    its own. Tool calling goes through `qwen3_coder`: MiniCPM-V emits that
diff -- vllm/model_executor/models/minicpmv4_7.py
@@ -372,9 +372,9 @@ def _canvas_layout(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm_ocr.py` modified +39/-39; `vllm/model_executor/models/minicpmv4_7.py` modified +6/-6; `vllm/model_executor/models/minicpmv.py` modified +5/-5; `vllm/transformers_utils/processors/minicpmv.py` modified +5/-5; `vllm/model_executor/models/minicpmv4_6.py` modified +2/-2; `vllm/parser/minicpmv.py` modified +11/-11
  - tests: `tests/parser/engine/test_minicpmv_reasoning.py` modified +8/-8; `tests/model_executor/test_minicpmv4_7.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_minicpmv_reasoning.py`, `tests/model_executor/test_minicpmv4_7.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/openbmb/MiniCPM-V-4.6.yaml`, `recipes/models/openbmb/MiniCPM5-1B.yaml`, `recipes/models/openbmb/MiniCPM5-2B.yaml`, `tests/lora/test_minicpmv_tp.py`, `tests/model_executor/test_minicpmv.py` and 24 files; associated commits `1bd28e713bb9`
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

### PR #66608 - [Bugfix][Multimodal] Pass only the video count to get_num_frames_with_most_features

- Link: https://github.com/vllm-project/vllm/pull/66608
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `b6f417fcd1c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +154/-131, 714 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +8/-12 (20 lines); hunks: -786,7 +786,9 @@ def get_max_video_tokens(; -806,15 +808,11 @@ def get_max_video_frames(self, max_tokens: int) -> int:; symbols: get_max_video_tokens, get_max_video_frames, get_num_frames_with_most_features, get_dummy_mm_data, touching `get_max_video_tokens, get_max_video_frames, get_num_frames_with_most_features`; `vllm/model_executor/models/minicpmo.py` modified +3/-11 (14 lines); hunks: -372,19 +372,11 @@ def get_audio_len_by_num_chunks(self, num_chunks: int) ->...; symbols: get_audio_len_by_num_chunks, get_num_frames_with_most_features, touching `get_audio_len_by_num_chunks, get_num_frames_with_most_features`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +8/-12 (20 lines); hunks: -786,7 +786,9 @@ def get_max_video_tokens(; -806,15 +808,11 @@ def get_max_video_frames(self, max_tokens: int) -> int:; symbols: get_max_video_tokens, get_max_video_frames, get_num_frames_with_most_features, get_dummy_mm_data
  - `vllm/model_executor/models/minicpmo.py` modified +3/-11 (14 lines); hunks: -372,19 +372,11 @@ def get_audio_len_by_num_chunks(self, num_chunks: int) ->...; symbols: get_audio_len_by_num_chunks, get_num_frames_with_most_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -786,7 +786,9 @@ def get_max_video_tokens(
-        num_frames = self.get_num_frames_with_most_features(seq_len, mm_counts)
+        num_frames = self.get_num_frames_with_most_features(
+            seq_len, mm_counts.get("video", 0)
+        )
@@ -806,15 +808,11 @@ def get_max_video_frames(self, max_tokens: int) -> int:
-        mm_counts: Mapping[str, int],
diff -- vllm/model_executor/models/minicpmo.py
@@ -372,19 +372,11 @@ def get_audio_len_by_num_chunks(self, num_chunks: int) -> int:
-        mm_counts: Mapping[str, int],
+        num_videos: int,
-        max_images = mm_counts.get("image", 0)
-        max_videos = mm_counts.get("video", 0)
-        max_audios = mm_counts.get("audio", 0)
-        max_image_tokens = self.get_max_image_tokens() * max_images
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +8/-12; `vllm/model_executor/models/minicpmo.py` modified +3/-11
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66063 - [Spec Decode][PP] Run draft models as a single pipeline stage

- Link: https://github.com/vllm-project/vllm/pull/66063
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpm_eagle.py`; associated commits `663daccfb9e1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 57 files, +451/-422, 1942 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpm_eagle.py` modified +1/-3 (4 lines); hunks: -338,9 +338,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/minicpm_eagle.py` modified +1/-3 (4 lines); hunks: -338,9 +338,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpm_eagle.py
@@ -338,9 +338,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        target_layer_num = vllm_config.model_config.get_num_layers(
-            vllm_config.parallel_config
-        )
+        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpm_eagle.py` modified +1/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpm_eagle.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66821 - [Transformers backend] Serve Qwen2 with the Transformers modeling backend

- Link: https://github.com/vllm-project/vllm/pull/66821
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `0431c0f7353d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +264/-568, 1226 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +10/-3 (13 lines); hunks: -58,7 +58,6; -116,7 +115,13; symbols: init_llm, init_vision_module, touching `init_llm, init_vision_module`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +10/-3 (13 lines); hunks: -58,7 +58,6; -116,7 +115,13; symbols: init_llm, init_vision_module
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -58,7 +58,6 @@
-from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
@@ -116,7 +115,13 @@
-from .utils import AutoWeightsLoader, WeightsMapper, flatten_bn, maybe_prefix
+from .utils import (
+    AutoWeightsLoader,
+    WeightsMapper,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +10/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68078 - [Recipe] Add MiniCPM-OCR 1.0

- Link: https://github.com/vllm-project/vllm/pull/68078
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/openbmb/MiniCPM-OCR-1.0.yaml`; associated commits `592699add6b9`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +162/-0, 163 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/openbmb/MiniCPM-OCR-1.0.yaml` added +162/-0 (162 lines); hunks: -0,0 +1,162.
- Code diff details:
  - `recipes/models/openbmb/MiniCPM-OCR-1.0.yaml` added +162/-0 (162 lines); hunks: -0,0 +1,162
- Key code excerpts:

```diff
diff -- recipes/models/openbmb/MiniCPM-OCR-1.0.yaml
@@ -0,0 +1,162 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "MiniCPM-OCR 1.0"
+  slug: "minicpm-ocr-1-0"
+  provider: "MiniCPM (OpenBMB)"
+  description: "MiniCPM-OCR 1.0 (1.3B) — OCR-specific document-parsing VLM that turns page images and region crops into Markdown text, tables, formulas, charts, and seals"
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/openbmb/MiniCPM-OCR-1.0.yaml` added +162/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/openbmb/MiniCPM-OCR-1.0.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #68096 - [Bugfix][Multimodal] Use the request's max_slice_nums for MiniCPM-V/O image placeholders

- Link: https://github.com/vllm-project/vllm/pull/68096
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_minicpmv.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `82d1643db4da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +58/-2, 95 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_minicpmv.py` modified +39/-0 (39 lines); hunks: -5,6 +5,7; -92,3 +93,41 @@ def test_prompt_has_dif_BPE_boundaries_in_context(model_id: s...; symbols: test_prompt_has_dif_BPE_boundaries_in_context, test_request_slice_limit_matches_image_features, touching `test_prompt_has_dif_BPE_boundaries_in_context, test_request_slice_limit_matches_image_features`; `vllm/model_executor/models/minicpmv.py` modified +19/-2 (21 lines); hunks: -718,6 +718,10 @@ def get_slice_image_placeholder(; -895,10 +899,17 @@ def get_dummy_mm_data(; symbols: get_slice_image_placeholder, get_dummy_mm_data, MiniCPMVMultiModalProcessor, get_image_prompt_texts, touching `get_slice_image_placeholder, get_dummy_mm_data, MiniCPMVMultiModalProcessor`.
- Code diff details:
  - `tests/models/multimodal/processing/test_minicpmv.py` modified +39/-0 (39 lines); hunks: -5,6 +5,7; -92,3 +93,41 @@ def test_prompt_has_dif_BPE_boundaries_in_context(model_id: s...; symbols: test_prompt_has_dif_BPE_boundaries_in_context, test_request_slice_limit_matches_image_features
  - `vllm/model_executor/models/minicpmv.py` modified +19/-2 (21 lines); hunks: -718,6 +718,10 @@ def get_slice_image_placeholder(; -895,10 +899,17 @@ def get_dummy_mm_data(; symbols: get_slice_image_placeholder, get_dummy_mm_data, MiniCPMVMultiModalProcessor, get_image_prompt_texts
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_minicpmv.py
@@ -5,6 +5,7 @@
+import torch
@@ -92,3 +93,41 @@ def test_prompt_has_dif_BPE_boundaries_in_context(model_id: str):
+@pytest.mark.parametrize(
+    "model_id",
+    [
+        "openbmb/MiniCPM-Llama3-V-2_5",
diff -- vllm/model_executor/models/minicpmv.py
@@ -718,6 +718,10 @@ def get_slice_image_placeholder(
+            if max_slice_nums is not None:
+                image_processor = self.get_image_processor(
+                    max_slice_nums=max_slice_nums
+                )
@@ -895,10 +899,17 @@ def get_dummy_mm_data(
-    def get_image_prompt_texts(self, image_size: ImageSize, image_idx: int = 0) -> str:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_minicpmv.py` modified +39/-0
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +19/-2
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68010 - [Refactor] Remove multiple dead code in models

- Link: https://github.com/vllm-project/vllm/pull/68010
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`; associated commits `ba5477f3df9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +0/-191, 317 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +0/-3 (3 lines); hunks: -348,9 +348,6 @@ def get_default_audio_pool_step(self) -> int:; symbols: get_default_audio_pool_step, get_default_audio_sampling_rate, get_chunk_length, get_max_audio_tokens_per_chunk, touching `get_default_audio_pool_step, get_default_audio_sampling_rate, get_chunk_length`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +0/-3 (3 lines); hunks: -348,9 +348,6 @@ def get_default_audio_pool_step(self) -> int:; symbols: get_default_audio_pool_step, get_default_audio_sampling_rate, get_chunk_length, get_max_audio_tokens_per_chunk
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -348,9 +348,6 @@ def get_default_audio_pool_step(self) -> int:
-    def get_chunk_length(self) -> int:
-        return self.get_hf_config().audio_chunk_length
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67673 - [CI] Upgrade to pytest 9.2 and fix the tests that break on it

- Link: https://github.com/vllm-project/vllm/pull/67673
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_minicpmv.py`; associated commits `fd99b402afea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +192/-253, 869 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/model_executor/test_minicpmv.py` modified +13/-10 (23 lines); hunks: -27,13 +27,12 @@ def new_model_4_6() -> MiniCPMV4_6ForConditionalGeneration:; -132,15 +131,17 @@ def test_select_vision_items_preserves_order(self):; symbols: new_model_4_6, make_model_4_6, test_video_embeds_reach_the_vision_parser, test_select_vision_items_preserves_order, touching `new_model_4_6, make_model_4_6, test_video_embeds_reach_the_vision_parser`.
- Code diff details:
  - `tests/model_executor/test_minicpmv.py` modified +13/-10 (23 lines); hunks: -27,13 +27,12 @@ def new_model_4_6() -> MiniCPMV4_6ForConditionalGeneration:; -132,15 +131,17 @@ def test_select_vision_items_preserves_order(self):; symbols: new_model_4_6, make_model_4_6, test_video_embeds_reach_the_vision_parser, test_select_vision_items_preserves_order
- Key code excerpts:

```diff
diff -- tests/model_executor/test_minicpmv.py
@@ -27,13 +27,12 @@ def new_model_4_6() -> MiniCPMV4_6ForConditionalGeneration:
-    model = new_model_4_6()
-        model,
+        MiniCPMV4_6ForConditionalGeneration,
-        lambda vision_input, use_vit_merger=None: [vision_input["image_embeds"]],
+        lambda self, vision_input, use_vit_merger=None: [vision_input["image_embeds"]],
-    return model
```

- Extracted files (not manually reviewed):
  - tests: `tests/model_executor/test_minicpmv.py` modified +13/-10
- Risk and verification: The selected diff files include tests in `tests/model_executor/test_minicpmv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68793 - [Model] Use upstream Falcon and RADIO configs at the Transformers 5.16 floor

- Link: https://github.com/vllm-project/vllm/pull/68793
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv4_6.py`; associated commits `88c12de0fec7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +119/-398, 851 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +3/-25 (28 lines); hunks: -754,18 +754,9 @@ def _compute_visual_tokens(; -815,19 +806,6 @@ def get_slice_image_placeholder(; symbols: _compute_visual_tokens, get_slice_image_placeholder, touching `_compute_visual_tokens, get_slice_image_placeholder`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +3/-25 (28 lines); hunks: -754,18 +754,9 @@ def _compute_visual_tokens(; -815,19 +806,6 @@ def get_slice_image_placeholder(; symbols: _compute_visual_tokens, get_slice_image_placeholder
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -754,18 +754,9 @@ def _compute_visual_tokens(
-        # transformers v5.7+ requires `scale_resolution` arg
-        try:
-            grids = image_processor.get_sliced_grid(
-                hf_image_size,
-                max_slice_nums,
-                scale_res,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +3/-25
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68884 - [CI] Use test runner for sampling and LoRA tests

- Link: https://github.com/vllm-project/vllm/pull/68884
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_minicpmv_tp.py`; associated commits `ee1d07c7b2c3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +861/-801, 2584 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_minicpmv_tp.py` modified +29/-24 (53 lines); hunks: -60,8 +60,8 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; -71,21 +71,22 @@ def test_minicpmv_lora(minicpmv_lora_files):; symbols: do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras, touching `do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras`.
- Code diff details:
  - `tests/lora/test_minicpmv_tp.py` modified +29/-24 (53 lines); hunks: -60,8 +60,8 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) ->...; -71,21 +71,22 @@ def test_minicpmv_lora(minicpmv_lora_files):; symbols: do_sample, test_minicpmv_lora, test_minicpmv_tp4_wo_fully_sharded_loras
- Key code excerpts:

```diff
diff -- tests/lora/test_minicpmv_tp.py
@@ -60,8 +60,8 @@ def do_sample(llm: vllm.LLM, lora_path: str, lora_id: int) -> list[str]:
-def test_minicpmv_lora(minicpmv_lora_files):
-    llm = vllm.LLM(
+def test_minicpmv_lora(vllm_runner, minicpmv_lora_files):
+    with vllm_runner(
@@ -71,21 +71,22 @@ def test_minicpmv_lora(minicpmv_lora_files):
-    )
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_minicpmv_tp.py` modified +29/-24
- Risk and verification: The selected diff files include tests in `tests/lora/test_minicpmv_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69098 - [Security] Bound media preprocessing per prompt

- Link: https://github.com/vllm-project/vllm/pull/69098
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `880c63222bbf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +2119/-213, 3149 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv.py` modified +5/-1 (6 lines); hunks: -874,7 +874,11 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv.py` modified +5/-1 (6 lines); hunks: -874,7 +874,11 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -874,7 +874,11 @@ def get_dummy_mm_data(
-                    count=video_overrides.count,
+                    count=(
+                        video_overrides.count
+                        if video_overrides.count is not None
+                        else 999
+                    ),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv.py` modified +5/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69136 - [Perf][MM] Use varlen attention in MiniCPM-V vision encoder

- Link: https://github.com/vllm-project/vllm/pull/69136
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `31814a6f6f2d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +178/-21, 360 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmv4_6.py` modified +42/-8 (50 lines); hunks: -42,7 +42,7; -1293,6 +1293,23 @@ def _parse_and_validate_vision_input(; symbols: _parse_and_validate_vision_input, _run_vpm_layers, get_vision_hidden_states, touching `_parse_and_validate_vision_input, _run_vpm_layers, get_vision_hidden_states`; `vllm/model_executor/models/minicpmv.py` modified +4/-0 (4 lines); hunks: -2137,6 +2137,7 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixe...; -2237,6 +2238,7 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixe...; symbols: get_vision_hidden_states, touching `get_vision_hidden_states`.
- Code diff details:
  - `vllm/model_executor/models/minicpmv4_6.py` modified +42/-8 (50 lines); hunks: -42,7 +42,7; -1293,6 +1293,23 @@ def _parse_and_validate_vision_input(; symbols: _parse_and_validate_vision_input, _run_vpm_layers, get_vision_hidden_states
  - `vllm/model_executor/models/minicpmv.py` modified +4/-0 (4 lines); hunks: -2137,6 +2137,7 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixe...; -2237,6 +2238,7 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixe...; symbols: get_vision_hidden_states
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -42,7 +42,7 @@
-from .idefics2_vision_model import Idefics2VisionTransformer
+from .idefics2_vision_model import Idefics2VarlenMetadata, Idefics2VisionTransformer
@@ -1293,6 +1293,23 @@ def _parse_and_validate_vision_input(
+    def _run_vpm_layers(
+        self,
+        layers: Iterable[nn.Module],
diff -- vllm/model_executor/models/minicpmv.py
@@ -2137,6 +2137,7 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixelInputs) -> torch.Tens
+            use_varlen=True,
@@ -2237,6 +2238,7 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixelInputs) -> torch.Tens
+            use_varlen=True,
@@ -2336,6 +2338,7 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixelInputs) -> torch.Tens
+            use_varlen=True,
@@ -2440,6 +2443,7 @@ def get_vision_hidden_states(self, data: MiniCPMVImagePixelInputs) -> torch.Tens
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +42/-8; `vllm/model_executor/models/minicpmv.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmv4_6.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68623 - [Bugfix][Multimodal] Match multimodal token counts to the processor for Unlimited-OCR, DeepSeek-OCR, MiniCPM-V 4.6 and MiniCPM-OCR

- Link: https://github.com/vllm-project/vllm/pull/68623
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_minicpm_ocr.py`, `tests/models/multimodal/processing/test_minicpmv.py`, `vllm/model_executor/models/minicpm_ocr.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `3fadb96f1cae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +1497/-116, 2093 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_minicpmv.py` modified +611/-0 (611 lines); hunks: -6,10 +6,16; -131,3 +137,608 @@ def test_request_slice_limit_matches_image_features(model_...; symbols: test_request_slice_limit_matches_image_features, _video_item, _process_video, _num_video_embeds, touching `test_request_slice_limit_matches_image_features, _video_item, _process_video`; `vllm/model_executor/models/minicpmv4_6.py` modified +335/-6 (341 lines); hunks: -2,7 +2,9; -55,6 +57,7; symbols: _select_vision_items, _check_aspect_ratio, _fit_aspect_ratio, get_video_prompt_texts, touching `_select_vision_items, _check_aspect_ratio, _fit_aspect_ratio`; `tests/models/multimodal/processing/test_minicpm_ocr.py` modified +208/-31 (239 lines); hunks: -12,15 +12,19; -283,9 +287,6 @@ def test_placeholder_is_counted_from_target_sizes():; symbols: test_placeholder_is_counted_from_target_sizes, test_adaptive_upsize_changes_the_count_without_changing_the_image_size, test_placeholder_emits_the_slice_grid_from_the_geometry, test_placeholder_emits_differing_tiles_one_by_one, touching `test_placeholder_is_counted_from_target_sizes, test_adaptive_upsize_changes_the_count_without_changing_the_image_size, test_placeholder_emits_the_slice_grid_from_the_geometry`; `vllm/model_executor/models/minicpm_ocr.py` modified +124/-44 (168 lines); hunks: -12,8 +12,7; -24,20 +23,26; symbols: MiniCPMOcrProcessingInfo, _pinned_image_processor, touching `MiniCPMOcrProcessingInfo, _pinned_image_processor`.
- Code diff details:
  - `tests/models/multimodal/processing/test_minicpmv.py` modified +611/-0 (611 lines); hunks: -6,10 +6,16; -131,3 +137,608 @@ def test_request_slice_limit_matches_image_features(model_...; symbols: test_request_slice_limit_matches_image_features, _video_item, _process_video, _num_video_embeds
  - `vllm/model_executor/models/minicpmv4_6.py` modified +335/-6 (341 lines); hunks: -2,7 +2,9; -55,6 +57,7; symbols: _select_vision_items, _check_aspect_ratio, _fit_aspect_ratio, get_video_prompt_texts
  - `tests/models/multimodal/processing/test_minicpm_ocr.py` modified +208/-31 (239 lines); hunks: -12,15 +12,19; -283,9 +287,6 @@ def test_placeholder_is_counted_from_target_sizes():; symbols: test_placeholder_is_counted_from_target_sizes, test_adaptive_upsize_changes_the_count_without_changing_the_image_size, test_placeholder_emits_the_slice_grid_from_the_geometry, test_placeholder_emits_differing_tiles_one_by_one
  - `vllm/model_executor/models/minicpm_ocr.py` modified +124/-44 (168 lines); hunks: -12,8 +12,7; -24,20 +23,26; symbols: MiniCPMOcrProcessingInfo, _pinned_image_processor
  - `vllm/model_executor/models/minicpmv.py` modified +12/-3 (15 lines); hunks: -809,6 +809,16 @@ def get_video_frame_size_with_most_features(self) -> ImageS...; -859,9 +869,8 @@ def get_dummy_mm_data(; symbols: get_video_frame_size_with_most_features, get_video_size_and_frames_with_most_features, get_max_video_frames, get_dummy_mm_data
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_minicpmv.py
@@ -6,10 +6,16 @@
+from PIL import Image
+from vllm.config import SchedulerConfig, VllmConfig
+from vllm.model_executor.models.minicpmv4_6 import MiniCPMV4_6ProcessingInfo
+from vllm.multimodal.encoder_budget import MultiModalBudget
+from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
+from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -2,7 +2,9 @@
-from collections.abc import Iterable, Mapping
+import math
+from collections.abc import Collection, Iterable, Mapping
+from functools import cached_property
@@ -55,6 +57,7 @@
+    _MAX_FRAMES_PER_VIDEO,
diff -- tests/models/multimodal/processing/test_minicpm_ocr.py
@@ -12,15 +12,19 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_minicpmv.py` modified +611/-0; `tests/models/multimodal/processing/test_minicpm_ocr.py` modified +208/-31
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +335/-6; `vllm/model_executor/models/minicpm_ocr.py` modified +124/-44; `vllm/model_executor/models/minicpmv.py` modified +12/-3
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_minicpmv.py`, `tests/models/multimodal/processing/test_minicpm_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69127 - [Model] Add MiniCPM5-15B-A2.5B support

- Link: https://github.com/vllm-project/vllm/pull/69127
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/minicpm5_moe/__init__.py`, `vllm/models/minicpm5_moe/nvidia/__init__.py`, `vllm/models/minicpm5_moe/nvidia/attention.py`, `vllm/models/minicpm5_moe/nvidia/model.py`, `vllm/transformers_utils/configs/minicpm5_moe.py`; associated commits `77b42a284901`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +641/-0, 695 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/minicpm5_moe/nvidia/model.py` added +409/-0 (409 lines); hunks: -0,0 +1,409; symbols: MiniCPM5Attention, __init__, forward, MiniCPM5DecoderLayer, touching `MiniCPM5Attention, __init__, forward`; `vllm/transformers_utils/configs/minicpm5_moe.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: MiniCPM5MoEConfig, __init__, touching `MiniCPM5MoEConfig, __init__`; `vllm/models/minicpm5_moe/nvidia/attention.py` added +96/-0 (96 lines); hunks: -0,0 +1,96; symbols: _attention_gate_kernel, apply_attention_gate, apply_interleaved_rope, touching `_attention_gate_kernel, apply_attention_gate, apply_interleaved_rope`; `vllm/models/minicpm5_moe/__init__.py` added +19/-0 (19 lines); hunks: -0,0 +1,19; symbols: __getattr__, touching `__getattr__`.
- Code diff details:
  - `vllm/models/minicpm5_moe/nvidia/model.py` added +409/-0 (409 lines); hunks: -0,0 +1,409; symbols: MiniCPM5Attention, __init__, forward, MiniCPM5DecoderLayer
  - `vllm/transformers_utils/configs/minicpm5_moe.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: MiniCPM5MoEConfig, __init__
  - `vllm/models/minicpm5_moe/nvidia/attention.py` added +96/-0 (96 lines); hunks: -0,0 +1,96; symbols: _attention_gate_kernel, apply_attention_gate, apply_interleaved_rope
  - `vllm/models/minicpm5_moe/__init__.py` added +19/-0 (19 lines); hunks: -0,0 +1,19; symbols: __getattr__
  - `vllm/models/minicpm5_moe/nvidia/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- Key code excerpts:

```diff
diff -- vllm/models/minicpm5_moe/nvidia/model.py
@@ -0,0 +1,409 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MiniCPM5 MoE adapted from the existing checkpoint implementation.
+Reuses upstream vLLM attention, fused MoE, and quantized Linear kernels.
+The checkpoint uses GQA with head-interleaved query/output gates, no QK
+normalization, full RoPE, and FP32 sigmoid/noaux_tc routing,
diff -- vllm/transformers_utils/configs/minicpm5_moe.py
@@ -0,0 +1,103 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-FileCopyrightText: Copyright 2025-2026 SGLang Team
+# Adapted for vLLM from the SGLang MiniCPM5 configuration.
+"""Native config for the MiniCPM5 MoE model (model_type="minicpm5_moe")."""
+from transformers import PreTrainedConfig
diff -- vllm/models/minicpm5_moe/nvidia/attention.py
@@ -0,0 +1,96 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/minicpm5_moe/nvidia/model.py` added +409/-0; `vllm/transformers_utils/configs/minicpm5_moe.py` added +103/-0; `vllm/models/minicpm5_moe/nvidia/attention.py` added +96/-0; `vllm/models/minicpm5_moe/__init__.py` added +19/-0; `vllm/models/minicpm5_moe/nvidia/__init__.py` added +2/-0; `vllm/transformers_utils/configs/__init__.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/minicpm5_moe/nvidia/model.py`, `vllm/transformers_utils/configs/minicpm5_moe.py`, `vllm/models/minicpm5_moe/nvidia/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69128 - [Tool Parser] Fix MiniCPM5 XML tool calls

- Link: https://github.com/vllm-project/vllm/pull/69128
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_minicpm5xml_tool_parser.py`, `vllm/tool_parsers/minicpm5xml_tool_parser.py`; associated commits `a35ce48cafae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +395/-572, 1140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +208/-568 (776 lines); hunks: -1,11 +1,13; -20,7 +22,6; symbols: _normalize_model_output, _strip_thinking_content, _streaming_args_snapshot, _streaming_args_diff, touching `_normalize_model_output, _strip_thinking_content, _streaming_args_snapshot`; `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +187/-4 (191 lines); hunks: -7,13 +7,18; -465,7 +470,7 @@ def test_incomplete_missing_function_end(parser: ToolParser)...; symbols: test_incomplete_missing_function_end, test_param_missing_name_invalid, test_nameless_param_cannot_satisfy_required, test_duplicate_param_names_invalid, touching `test_incomplete_missing_function_end, test_param_missing_name_invalid, test_nameless_param_cannot_satisfy_required`.
- Code diff details:
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +208/-568 (776 lines); hunks: -1,11 +1,13; -20,7 +22,6; symbols: _normalize_model_output, _strip_thinking_content, _streaming_args_snapshot, _streaming_args_diff
  - `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +187/-4 (191 lines); hunks: -7,13 +7,18; -465,7 +470,7 @@ def test_incomplete_missing_function_end(parser: ToolParser)...; symbols: test_incomplete_missing_function_end, test_param_missing_name_invalid, test_nameless_param_cannot_satisfy_required, test_duplicate_param_names_invalid
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/minicpm5xml_tool_parser.py
@@ -1,11 +1,13 @@
+import html
+from openai.types.responses import FunctionTool
@@ -20,7 +22,6 @@
-from vllm.logger import init_logger
@@ -29,51 +30,39 @@
-    ParameterTypesCache,
diff -- tests/tool_parsers/test_minicpm5xml_tool_parser.py
@@ -7,13 +7,18 @@
+from tokenizers import Tokenizer
+from tokenizers.models import WordLevel
+from transformers import TokenizersBackend
+from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
+from vllm.parser import ParserManager
@@ -465,7 +470,7 @@ def test_incomplete_missing_function_end(parser: ToolParser) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +208/-568
  - tests: `tests/tool_parsers/test_minicpm5xml_tool_parser.py` modified +187/-4
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_minicpm5xml_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70990 - [Recipe] Add MiniCPM5-15B-A2.5B deployment recipe

- Link: https://github.com/vllm-project/vllm/pull/70990
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml`; associated commits `58386b2e1083`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +102/-0, 103 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102.
- Code diff details:
  - `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102
- Key code excerpts:

```diff
diff -- recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml
@@ -0,0 +1,102 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: MiniCPM5-15B-A2.5B
+  slug: minicpm5-15b-a2.5b
+  provider: MiniCPM (OpenBMB)
+  description: >-
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` added +102/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #71257 - [Bugfix][Multimodal] Fix MiniCPM-V 4.7 startup crash (cuda/cpu mismatch) in varlen vit_merger

- Link: https://github.com/vllm-project/vllm/pull/71257
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_minicpmv4_7.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `638c6e600176`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +44/-1, 70 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/model_executor/test_minicpmv4_7.py` modified +40/-0 (40 lines); hunks: -308,3 +308,43 @@ def test_canvas_mrope_delta_leaves_room_for_the_first_decod...; symbols: test_canvas_mrope_delta_leaves_room_for_the_first_decoded_token, test_minicpmv4_7_startup_and_multislice_image_varlen, touching `test_canvas_mrope_delta_leaves_room_for_the_first_decoded_token, test_minicpmv4_7_startup_and_multislice_image_varlen`; `vllm/model_executor/models/minicpmv4_6.py` modified +4/-1 (5 lines); hunks: -43,6 +43,7; -1340,7 +1341,7 @@ def forward(; symbols: forward, get_vision_hidden_states, touching `forward, get_vision_hidden_states`.
- Code diff details:
  - `tests/model_executor/test_minicpmv4_7.py` modified +40/-0 (40 lines); hunks: -308,3 +308,43 @@ def test_canvas_mrope_delta_leaves_room_for_the_first_decod...; symbols: test_canvas_mrope_delta_leaves_room_for_the_first_decoded_token, test_minicpmv4_7_startup_and_multislice_image_varlen
  - `vllm/model_executor/models/minicpmv4_6.py` modified +4/-1 (5 lines); hunks: -43,6 +43,7; -1340,7 +1341,7 @@ def forward(; symbols: forward, get_vision_hidden_states
- Key code excerpts:

```diff
diff -- tests/model_executor/test_minicpmv4_7.py
@@ -308,3 +308,43 @@ def test_canvas_mrope_delta_leaves_room_for_the_first_decoded_token():
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
+def test_minicpmv4_7_startup_and_multislice_image_varlen(vllm_runner):
+    """MiniCPM-V 4.7 keeps `tgt_sizes` on CPU for canvas M-RoPE; encoder
+    profiling at startup and multi-slice generation must work under varlen."""
+    from PIL import Image
+    from vllm.sampling_params import SamplingParams
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -43,6 +43,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -1340,7 +1341,7 @@ def forward(
-                device=device,
+                device=tgt_sizes.device,
@@ -1712,6 +1713,8 @@ def get_vision_hidden_states(
+                if merged_lens.device != device:
```

- Extracted files (not manually reviewed):
  - tests: `tests/model_executor/test_minicpmv4_7.py` modified +40/-0
  - runtime: `vllm/model_executor/models/minicpmv4_6.py` modified +4/-1
- Risk and verification: The selected diff files include tests in `tests/model_executor/test_minicpmv4_7.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- Link: https://github.com/vllm-project/vllm/pull/72092
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; associated commits `b0372ea0b95e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 130 files, +54/-799, 2348 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/minicpmo.py` modified +0/-4 (4 lines); hunks: -357,10 +357,6 @@ def get_max_audio_tokens_per_chunk(self) -> int:; symbols: get_max_audio_tokens_per_chunk, get_max_audio_chunks_with_most_features, get_max_audio_tokens, get_audio_len_by_num_chunks, touching `get_max_audio_tokens_per_chunk, get_max_audio_chunks_with_most_features, get_max_audio_tokens`; `vllm/model_executor/models/minicpmv.py` modified +1/-3 (4 lines); hunks: -29,7 +29,7; -1594,8 +1594,6 @@ def _mcpmv_pack_flat_pixels(; symbols: _mcpmv_pack_flat_pixels, _MiniCPMVEncoderCudaGraphMixin, _mcpmv_slice_pixel_size, touching `_mcpmv_pack_flat_pixels, _MiniCPMVEncoderCudaGraphMixin, _mcpmv_slice_pixel_size`.
- Code diff details:
  - `vllm/model_executor/models/minicpmo.py` modified +0/-4 (4 lines); hunks: -357,10 +357,6 @@ def get_max_audio_tokens_per_chunk(self) -> int:; symbols: get_max_audio_tokens_per_chunk, get_max_audio_chunks_with_most_features, get_max_audio_tokens, get_audio_len_by_num_chunks
  - `vllm/model_executor/models/minicpmv.py` modified +1/-3 (4 lines); hunks: -29,7 +29,7; -1594,8 +1594,6 @@ def _mcpmv_pack_flat_pixels(; symbols: _mcpmv_pack_flat_pixels, _MiniCPMVEncoderCudaGraphMixin, _mcpmv_slice_pixel_size
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/minicpmo.py
@@ -357,10 +357,6 @@ def get_max_audio_tokens_per_chunk(self) -> int:
-    def get_max_audio_tokens(self) -> int:
-        num_chunks = self.get_max_audio_chunks_with_most_features()
-        return self.get_max_audio_tokens_per_chunk() * num_chunks
diff -- vllm/model_executor/models/minicpmv.py
@@ -29,7 +29,7 @@
-from typing import Annotated, Any, ClassVar, Literal, TypeAlias, cast
+from typing import Annotated, Any, Literal, TypeAlias, cast
@@ -1594,8 +1594,6 @@ def _mcpmv_pack_flat_pixels(
-    supports_encoder_cudagraph: ClassVar[Literal[True]] = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/minicpmo.py` modified +0/-4; `vllm/model_executor/models/minicpmv.py` modified +1/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/minicpmv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72706 - [MISC] Enable nightly Docker and registry tests for MiniCPM5-15B-A2.5B

- Link: https://github.com/vllm-project/vllm/pull/72706
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml`; associated commits `d0a10399e5c9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +2/-3, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` modified +1/-2 (3 lines); hunks: -17,9 +17,8 @@ meta:.
- Code diff details:
  - `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` modified +1/-2 (3 lines); hunks: -17,9 +17,8 @@ meta:
- Key code excerpts:

```diff
diff -- recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml
@@ -17,9 +17,8 @@ meta:
+  docker_image: vllm/vllm-openai:nightly
-  install:
-    docker: false
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml` modified +1/-2
- Risk and verification: The matched documentation or recipe is in `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #71719 - [Bugfix][Spec Decode][PP] Keep the target input embedding on the last PP stage for drafters

- Link: https://github.com/vllm-project/vllm/pull/71719
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/minicpm5_moe/nvidia/model.py`; associated commits `6bd44f0c26e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +167/-203, 901 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/minicpm5_moe/nvidia/model.py` modified +2/-5 (7 lines); hunks: -50,7 +50,6; -194,10 +193,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `vllm/models/qwen3_5/amd/model.py` modified +2/-5 (7 lines); hunks: -116,7 +116,6; -396,10 +395,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `vllm/models/qwen3_5/nvidia/model.py` modified +2/-5 (7 lines); hunks: -122,7 +122,6; -514,10 +513,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `vllm/models/mistral/mistral_large4/nvidia/model.py` modified +1/-3 (4 lines); hunks: -40,7 +40,6; -163,8 +162,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/minicpm5_moe/nvidia/model.py` modified +2/-5 (7 lines); hunks: -50,7 +50,6; -194,10 +193,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/qwen3_5/amd/model.py` modified +2/-5 (7 lines); hunks: -116,7 +116,6; -396,10 +395,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/qwen3_5/nvidia/model.py` modified +2/-5 (7 lines); hunks: -122,7 +122,6; -514,10 +513,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/mistral/mistral_large4/nvidia/model.py` modified +1/-3 (4 lines); hunks: -40,7 +40,6; -163,8 +162,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/models/deepseek_v4/nvidia/model.py` modified +1/-2 (3 lines); hunks: -66,7 +66,6; -890,7 +889,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/minicpm5_moe/nvidia/model.py
@@ -50,7 +50,6 @@
-    spec_decode_needs_target_embed,
@@ -194,10 +193,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        if (
-            pp_group.is_first_rank
-            or (config.tie_word_embeddings and pp_group.is_last_rank)
-            or spec_decode_needs_target_embed(vllm_config)
diff -- vllm/models/qwen3_5/amd/model.py
@@ -116,7 +116,6 @@
-    spec_decode_needs_target_embed,
@@ -396,10 +395,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        if (
-            get_pp_group().is_first_rank
-            or (config.tie_word_embeddings and get_pp_group().is_last_rank)
-            or spec_decode_needs_target_embed(vllm_config)
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -122,7 +122,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/minicpm5_moe/nvidia/model.py` modified +2/-5; `vllm/models/qwen3_5/amd/model.py` modified +2/-5; `vllm/models/qwen3_5/nvidia/model.py` modified +2/-5; `vllm/models/mistral/mistral_large4/nvidia/model.py` modified +1/-3; `vllm/models/deepseek_v4/nvidia/model.py` modified +1/-2; `vllm/models/kimi_k3/nvidia/model.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/minicpm5_moe/nvidia/model.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70270 - [Bugfix][Multimodal] Reject text fallback matches that change special tokens

- Link: https://github.com/vllm-project/vllm/pull/70270
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/minicpmv.py`; associated commits `778527c5c04e`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +516/-43, 683 patch lines available.

- `vllm/model_executor/models/minicpmv.py` modified +1/-4 (5 lines); hunks: -1016,17 +1016,14 @@ def _apply_prompt_updates(; symbols: _apply_prompt_updates

```diff
diff -- vllm/model_executor/models/minicpmv.py
@@ -1016,17 +1016,14 @@ def _apply_prompt_updates(
-        # performing the updates on the decoded text, then encoding the
-        # result back. The segments are encoded separately to avoid BPE
-        # merges across segment boundaries.
+        # performing the updates on the decoded text.
-                encode_segments_separately=True,
```

### PR #75585 - [MM] Support mm_device_do_normalize for MiniCPM-V 4.6, 4.7 and MiniCPM-OCR

- Link: https://github.com/vllm-project/vllm/pull/75585
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_minicpmv4_7.py`, `tests/models/multimodal/generation_ppl_test/test_minicpmv.py`, `vllm/model_executor/models/minicpmv4_6.py`; associated commits `4e761c0cd480`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +72/-9, 167 patch lines available.

- `vllm/model_executor/models/minicpmv4_6.py` modified +35/-6 (41 lines); hunks: -19,6 +19,7; -83,11 +84,11; symbols: _minicpmv4_6_field_config, process_videos, process_mm_inputs, _get_prompt_updates
- `tests/models/multimodal/generation_ppl_test/test_minicpmv.py` added +30/-0 (30 lines); hunks: -0,0 +1,30; symbols: test_ppl
- `tests/model_executor/test_minicpmv4_7.py` modified +4/-3 (7 lines); hunks: -19,13 +19,14 @@ def test_canvas_mrope_sizes_survive_prefix_cache_stripping():; symbols: test_canvas_mrope_sizes_survive_prefix_cache_stripping

```diff
diff -- vllm/model_executor/models/minicpmv4_6.py
@@ -19,6 +19,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -83,11 +84,11 @@
-        tgt_sizes=MultiModalFieldConfig.batched("image"),
+        tgt_sizes=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
-        video_tgt_sizes=MultiModalFieldConfig.batched("video"),
+        video_tgt_sizes=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
diff -- tests/models/multimodal/generation_ppl_test/test_minicpmv.py
@@ -0,0 +1,30 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from tests.models.utils import GenerateModelInfo
+from .ppl_utils import vqa_ppl_test
+MODELS = [
diff -- tests/model_executor/test_minicpmv4_7.py
@@ -19,13 +19,14 @@ def test_canvas_mrope_sizes_survive_prefix_cache_stripping():
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
