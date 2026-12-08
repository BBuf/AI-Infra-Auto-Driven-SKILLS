# vLLM Phi-4-reasoning-vision-15B Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `vllm/model_executor/models/phi4siglip.py` | [#38306](https://github.com/vllm-project/vllm/pull/38306), [#69223](https://github.com/vllm-project/vllm/pull/69223) |

## PR Coverage Summary

- Git timeline checked through [b57e6c4dfb6b](https://github.com/vllm-project/vllm/commit/b57e6c4dfb6b6ecdb7358efb406ebf55f64bd2e9) on 2026-12-08
- Git-traced PRs: 2
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 2
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-04-03 | [#38306](https://github.com/vllm-project/vllm/pull/38306) | merged | [Model] Add Phi4ForCausalLMV for microsoft/Phi-4-reasoning-vision-15B | `vllm/model_executor/models/phi4siglip.py`, `tests/models/multimodal/generation/test_phi4siglip.py` |
| 2026-12-07 | [#69223](https://github.com/vllm-project/vllm/pull/69223) | merged | [MM][CG] Add encoder CUDA graph support for Phi-4-reasoning-vision | `vllm/model_executor/models/phi4siglip.py` |

## Per-PR Diff Audit Cards

### PR #38306 - [Model] Add Phi4ForCausalLMV for microsoft/Phi-4-reasoning-vision-15B

- Status/date: merged / 2026-04-03T04:14:58Z

The reasoning-vision checkpoint needs a SigLIP2 image encoder, feature projection and image token insertion alongside its language model. The new model registers Phi4ForCausalLMV and reuses the SigLIP2 component from LFM2 while defining its own processor and dummy inputs. Validate both image token features and text output against this exact checkpoint.

`class Phi4ForCausalLMV(nn.Module, SupportsMultiModal, SupportsPP):` · [Changed source: `vllm/model_executor/models/phi4siglip.py`](https://github.com/vllm-project/vllm/blob/2ad7c0335f3a3a7e726d0431bb2c26401c9a6b40/vllm/model_executor/models/phi4siglip.py) · [Full patch, 666 lines, 5 files, +622/−1](https://github.com/vllm-project/vllm/pull/38306/files)

### PR #69223 - [MM][CG] Add encoder CUDA graph support for Phi-4-reasoning-vision

- Status/date: merged / 2026-12-07T07:36:37Z

Phi4ForCausalLMV now declares encoder graph budgets and per-item specs, packs image inputs for capture, and supplies an eager reference path. The underlying SigLIP2 encoder is also used by LFM2. Compare replay with eager embeddings for single and multiple image items; encoder coverage alone cannot establish decoder speed.

`def test_phi4siglip_encoder_cudagraph(dist_init, tmp_path):` · [Changed source: `tests/models/multimodal/generation/test_vit_cudagraph.py`](https://github.com/vllm-project/vllm/blob/41b506ea7a163f15621f5fa62463bb07580064ef/tests/models/multimodal/generation/test_vit_cudagraph.py) · [Full patch, 1,126 lines, 5 files, +772/−75](https://github.com/vllm-project/vllm/pull/69223/files)

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
