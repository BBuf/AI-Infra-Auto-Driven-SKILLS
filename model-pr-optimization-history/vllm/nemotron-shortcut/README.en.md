# vLLM Nemotron Shortcut Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tests/models/nemotron_shortcut/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/configuration_nemotron4.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/moe/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/moe/test_kernels.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71541](https://github.com/vllm-project/vllm/pull/71541), [#71555](https://github.com/vllm-project/vllm/pull/71555), [#73932](https://github.com/vllm-project/vllm/pull/73932), [#73933](https://github.com/vllm-project/vllm/pull/73933) |
| `tests/models/nemotron_shortcut/moe/test_moe.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71540](https://github.com/vllm-project/vllm/pull/71540), [#74666](https://github.com/vllm-project/vllm/pull/74666) |
| `tests/models/nemotron_shortcut/moe/test_overlap.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#74692](https://github.com/vllm-project/vllm/pull/74692) |
| `tests/models/nemotron_shortcut/moe/test_router.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74666](https://github.com/vllm-project/vllm/pull/74666) |
| `tests/models/nemotron_shortcut/moe/test_selection.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71285](https://github.com/vllm-project/vllm/pull/71285), [#74298](https://github.com/vllm-project/vllm/pull/74298), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `tests/models/nemotron_shortcut/sdsa/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` | [#71062](https://github.com/vllm-project/vllm/pull/71062), [#74061](https://github.com/vllm-project/vllm/pull/74061), [#74891](https://github.com/vllm-project/vllm/pull/74891), [#76407](https://github.com/vllm-project/vllm/pull/76407) |
| `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69738](https://github.com/vllm-project/vllm/pull/69738), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#72514](https://github.com/vllm-project/vllm/pull/72514), [#74891](https://github.com/vllm-project/vllm/pull/74891), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#74061](https://github.com/vllm-project/vllm/pull/74061), [#74891](https://github.com/vllm-project/vllm/pull/74891) |
| `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` | [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#72514](https://github.com/vllm-project/vllm/pull/72514), [#76994](https://github.com/vllm-project/vllm/pull/76994) |
| `tests/models/nemotron_shortcut/test_aux_hidden_states.py` | [#74756](https://github.com/vllm-project/vllm/pull/74756) |
| `tests/models/nemotron_shortcut/test_fc1_relu2q.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `tests/models/nemotron_shortcut/test_gdp_kernels.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71316](https://github.com/vllm-project/vllm/pull/71316), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `tests/models/nemotron_shortcut/test_gdp_prefill_paths.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `tests/models/nemotron_shortcut/test_gdp_sharding.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#74298](https://github.com/vllm-project/vllm/pull/74298) |
| `tests/models/nemotron_shortcut/test_gdp_tp_transfer.py` | [#75264](https://github.com/vllm-project/vllm/pull/75264) |
| `tests/models/nemotron_shortcut/test_latent_q.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `tests/models/nemotron_shortcut/test_mixed_fast.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74566](https://github.com/vllm-project/vllm/pull/74566) |
| `tests/models/nemotron_shortcut/test_mtp.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/test_pp_engine.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71285](https://github.com/vllm-project/vllm/pull/71285), [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `tests/models/nemotron_shortcut/test_resid_quant.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `tests/models/nemotron_shortcut/test_resid_quant_engine.py` | [#74692](https://github.com/vllm-project/vllm/pull/74692) |
| `tests/models/nemotron_shortcut/test_sdsa_engine.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69642](https://github.com/vllm-project/vllm/pull/69642), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#71546](https://github.com/vllm-project/vllm/pull/71546), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#72213](https://github.com/vllm-project/vllm/pull/72213) |
| `tests/models/nemotron_shortcut/test_video_processing.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#69642](https://github.com/vllm-project/vllm/pull/69642), [#69772](https://github.com/vllm-project/vllm/pull/69772), [#71738](https://github.com/vllm-project/vllm/pull/71738) |
| `tests/models/nemotron_shortcut/test_vision.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/test_weight_prefetch.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `tests/models/nemotron_shortcut/test_wide_residual.py` | [#74666](https://github.com/vllm-project/vllm/pull/74666) |
| `tests/models/nemotron_shortcut/utils.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/fc1_relu2q.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/gdp.py` | [#52962](https://github.com/vllm-project/vllm/pull/52962), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71316](https://github.com/vllm-project/vllm/pull/71316), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74298](https://github.com/vllm-project/vllm/pull/74298), [#74666](https://github.com/vllm-project/vllm/pull/74666), [#75264](https://github.com/vllm-project/vllm/pull/75264), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/gdp_front.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/gdp_pdl.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/gdp_prefill_fast.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/gdp_recur.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/gdp_series.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/gdp_splitgather.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/gdp_splitnorm.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/kernels/__init__.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#77095](https://github.com/vllm-project/vllm/pull/77095) |
| `vllm/models/nemotron_shortcut/nvidia/mixed_fast.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74566](https://github.com/vllm-project/vllm/pull/74566) |
| `vllm/models/nemotron_shortcut/nvidia/mixfork.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/mlp.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74298](https://github.com/vllm-project/vllm/pull/74298) |
| `vllm/models/nemotron_shortcut/nvidia/model.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69642](https://github.com/vllm-project/vllm/pull/69642), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71333](https://github.com/vllm-project/vllm/pull/71333), [#71546](https://github.com/vllm-project/vllm/pull/71546), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#74061](https://github.com/vllm-project/vllm/pull/74061), [#74298](https://github.com/vllm-project/vllm/pull/74298), [#74666](https://github.com/vllm-project/vllm/pull/74666), [#74756](https://github.com/vllm-project/vllm/pull/74756) |
| `vllm/models/nemotron_shortcut/nvidia/moe/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/moe/clamped_experts.py` | [#74298](https://github.com/vllm-project/vllm/pull/74298) |
| `vllm/models/nemotron_shortcut/nvidia/moe/config.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71555](https://github.com/vllm-project/vllm/pull/71555), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71555](https://github.com/vllm-project/vllm/pull/71555), [#72653](https://github.com/vllm-project/vllm/pull/72653), [#74298](https://github.com/vllm-project/vllm/pull/74298), [#74666](https://github.com/vllm-project/vllm/pull/74666) |
| `vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71541](https://github.com/vllm-project/vllm/pull/71541), [#71555](https://github.com/vllm-project/vllm/pull/71555), [#74666](https://github.com/vllm-project/vllm/pull/74666), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/moe/fused_topk.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#73932](https://github.com/vllm-project/vllm/pull/73932), [#73933](https://github.com/vllm-project/vllm/pull/73933) |
| `vllm/models/nemotron_shortcut/nvidia/moe/layer.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71540](https://github.com/vllm-project/vllm/pull/71540), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74298](https://github.com/vllm-project/vllm/pull/74298), [#74666](https://github.com/vllm-project/vllm/pull/74666) |
| `vllm/models/nemotron_shortcut/nvidia/moe/runner.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74298](https://github.com/vllm-project/vllm/pull/74298), [#74666](https://github.com/vllm-project/vllm/pull/74666), [#74692](https://github.com/vllm-project/vllm/pull/74692) |
| `vllm/models/nemotron_shortcut/nvidia/mtp.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#74061](https://github.com/vllm-project/vllm/pull/74061) |
| `vllm/models/nemotron_shortcut/nvidia/resid_fast.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74756](https://github.com/vllm-project/vllm/pull/74756), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/resid_quant.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056), [#74756](https://github.com/vllm-project/vllm/pull/74756), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71062](https://github.com/vllm-project/vllm/pull/71062) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#72514](https://github.com/vllm-project/vllm/pull/72514), [#74298](https://github.com/vllm-project/vllm/pull/74298), [#74891](https://github.com/vllm-project/vllm/pull/74891), [#76407](https://github.com/vllm-project/vllm/pull/76407) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69738](https://github.com/vllm-project/vllm/pull/69738), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#72514](https://github.com/vllm-project/vllm/pull/72514), [#74666](https://github.com/vllm-project/vllm/pull/74666), [#74891](https://github.com/vllm-project/vllm/pull/74891), [#75967](https://github.com/vllm-project/vllm/pull/75967) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` | [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69738](https://github.com/vllm-project/vllm/pull/69738) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/mask.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/nvfp4_native.py` | [#72056](https://github.com/vllm-project/vllm/pull/72056) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69738](https://github.com/vllm-project/vllm/pull/69738), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72056](https://github.com/vllm-project/vllm/pull/72056), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#72514](https://github.com/vllm-project/vllm/pull/72514), [#74061](https://github.com/vllm-project/vllm/pull/74061), [#74891](https://github.com/vllm-project/vllm/pull/74891) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` | [#71062](https://github.com/vllm-project/vllm/pull/71062), [#74061](https://github.com/vllm-project/vllm/pull/74061) |
| `vllm/models/nemotron_shortcut/nvidia/vision.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69642](https://github.com/vllm-project/vllm/pull/69642), [#69772](https://github.com/vllm-project/vllm/pull/69772), [#70270](https://github.com/vllm-project/vllm/pull/70270), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71333](https://github.com/vllm-project/vllm/pull/71333), [#71738](https://github.com/vllm-project/vllm/pull/71738), [#71846](https://github.com/vllm-project/vllm/pull/71846), [#74298](https://github.com/vllm-project/vllm/pull/74298), [#74474](https://github.com/vllm-project/vllm/pull/74474), [#74756](https://github.com/vllm-project/vllm/pull/74756) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 37
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 37
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-11-22 | [#68198](https://github.com/vllm-project/vllm/pull/68198) | merged | [Model] Add Nemotron Shortcut (text, MTP, vision-language) | `vllm/models/nemotron_shortcut/nvidia/vision.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`, `vllm/models/nemotron_shortcut/nvidia/model.py` |
| 2026-11-25 | [#69738](https://github.com/vllm-project/vllm/pull/69738) | merged | [Perf][Model] Nemotron Shortcut SDSA: convert NVFP4 K/V once per request by key position | `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` |
| 2026-11-25 | [#69642](https://github.com/vllm-project/vllm/pull/69642) | merged | [Bugfix][Nemotron Shortcut] Fix refits and match training video preprocessing | `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` |
| 2026-11-30 | [#62891](https://github.com/vllm-project/vllm/pull/62891) | merged | [MyPy][9/N] Parent rollups and enable `tests/` | `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_video_processing.py`, `tests/models/nemotron_shortcut/moe/test_selection.py` |
| 2026-12-02 | [#71285](https://github.com/vllm-project/vllm/pull/71285) | merged | [Bugfix][MoE] Support Nemotron Shortcut BF16 without an explicit backend flag | `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/moe/test_selection.py`, `vllm/model_executor/models/config.py` |
| 2026-12-03 | [#71333](https://github.com/vllm-project/vllm/pull/71333) | merged | [Model] Nemotron Shortcut: support batch-sharded sampling | `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py` |
| 2026-12-03 | [#71276](https://github.com/vllm-project/vllm/pull/71276) | merged | [Feature][Nemotron Shortcut] Long-context BF16 serving: bounded SDSA workspaces and SDSA decode context parallelism | `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` |
| 2026-12-04 | [#71316](https://github.com/vllm-project/vllm/pull/71316) | merged | [Bugfix][Model] Nemotron Shortcut: remove GPU syncs from ragged MTP verify in GDP | `tests/models/nemotron_shortcut/test_gdp_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/gdp.py` |
| 2026-12-07 | [#71555](https://github.com/vllm-project/vllm/pull/71555) | merged | [Feature][Model] Add ordered Nemotron Shortcut expert sums | `tests/models/nemotron_shortcut/moe/test_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py`, `vllm/models/nemotron_shortcut/nvidia/moe/config.py` |
| 2026-12-07 | [#71546](https://github.com/vllm-project/vllm/pull/71546) | merged | [Bugfix][Model] Allow bucketed Nemotron Shortcut sparse refits | `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `vllm/models/nemotron_shortcut/nvidia/model.py` |
| 2026-12-07 | [#71540](https://github.com/vllm-project/vllm/pull/71540) | merged | [Bugfix][Model] Track Nemotron Shortcut expert refits | `tests/models/nemotron_shortcut/moe/test_moe.py`, `vllm/models/nemotron_shortcut/nvidia/moe/layer.py` |
| 2026-12-07 | [#71541](https://github.com/vllm-project/vllm/pull/71541) | merged | [Bugfix][Model] Preserve Nemotron Shortcut MXFP8 scale addresses | `tests/models/nemotron_shortcut/moe/test_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py` |
| 2026-12-07 | [#72213](https://github.com/vllm-project/vllm/pull/72213) | merged | [Spec Decode][Nemotron Shortcut] Reuse SDSA indices across MTP drafts | `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` |
| 2026-12-08 | [#72514](https://github.com/vllm-project/vllm/pull/72514) | merged | [Bugfix][Model] SDSA: fix the MTP head's union prefill masks | `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` |
| 2026-12-08 | [#69772](https://github.com/vllm-project/vllm/pull/69772) | merged | [Model] Nemotron Shortcut: EVS video token pruning for frames and tubelets | `vllm/models/nemotron_shortcut/nvidia/vision.py`, `tests/models/nemotron_shortcut/test_video_processing.py` |
| 2026-12-08 | [#72653](https://github.com/vllm-project/vllm/pull/72653) | merged | [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups) | `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` |
| 2026-12-08 | [#71846](https://github.com/vllm-project/vllm/pull/71846) | merged | [Misc] Raise the minimum Transformers version to 5.18.0 | `vllm/models/nemotron_shortcut/nvidia/vision.py`, `vllm/model_executor/models/llava_onevision.py`, `tests/models/multimodal/processing/test_llava_onevision.py` |
| 2026-12-09 | [#71062](https://github.com/vllm-project/vllm/pull/71062) | merged | [Perf][Model] Nemotron Shortcut SDSA: block-outer KV cache | `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` |
| 2026-12-10 | [#52962](https://github.com/vllm-project/vllm/pull/52962) | merged | [Mamba] Add INT8/FP8 Mamba2 SSM cache dtypes for FlashInfer ReplaySSM | `vllm/models/nemotron_shortcut/nvidia/gdp.py` |
| 2026-12-14 | [#72056](https://github.com/vllm-project/vllm/pull/72056) | merged | [Perf][Nemotron Shortcut] Speed up NVFP4 serving | `vllm/models/nemotron_shortcut/nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py`, `vllm/models/nemotron_shortcut/nvidia/resid_quant.py`, `vllm/models/nemotron_shortcut/nvidia/resid_fast.py` |
| 2026-12-14 | [#71738](https://github.com/vllm-project/vllm/pull/71738) | merged | [Perf][Model] Nemotron Shortcut: build image prompt token IDs from the patch grid | `vllm/models/nemotron_shortcut/nvidia/vision.py`, `tests/models/nemotron_shortcut/test_video_processing.py` |
| 2026-12-14 | [#73933](https://github.com/vllm-project/vllm/pull/73933) | merged | [Perf][MoE] Skip nonlocal Nemotron Shortcut expert projections | `tests/models/nemotron_shortcut/moe/test_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py` |
| 2026-12-15 | [#74566](https://github.com/vllm-project/vllm/pull/74566) | merged | [Bugfix][Nemotron Shortcut] Drop the prebuilt launchers' runtime bit checks | `vllm/models/nemotron_shortcut/nvidia/mixed_fast.py`, `tests/models/nemotron_shortcut/test_mixed_fast.py` |
| 2026-12-16 | [#74692](https://github.com/vllm-project/vllm/pull/74692) | merged | [Bugfix][Nemotron Shortcut] Never return the split MoE finish's input | `tests/models/nemotron_shortcut/test_resid_quant_engine.py`, `tests/models/nemotron_shortcut/moe/test_overlap.py`, `vllm/models/nemotron_shortcut/nvidia/moe/runner.py` |
| 2026-12-16 | [#74474](https://github.com/vllm-project/vllm/pull/74474) | merged | [Bugfix][Multimodal] Hash video loader metadata for raw-frame items | `vllm/models/nemotron_shortcut/nvidia/vision.py` |
| 2026-12-16 | [#74298](https://github.com/vllm-project/vllm/pull/74298) | merged | [Model] Nemotron Shortcut: support LoRA with BF16 experts (language model only) | `tests/models/nemotron_shortcut/test_gdp_sharding.py`, `vllm/models/nemotron_shortcut/nvidia/gdp.py`, `vllm/models/nemotron_shortcut/nvidia/moe/clamped_experts.py` |
| 2026-12-17 | [#70270](https://github.com/vllm-project/vllm/pull/70270) | merged | [Bugfix][Multimodal] Reject text fallback matches that change special tokens | `vllm/models/nemotron_shortcut/nvidia/vision.py` |
| 2026-12-17 | [#74666](https://github.com/vllm-project/vllm/pull/74666) | merged | [Perf][Model] Start experts after the mixer and batch prefill attention calls | `vllm/models/nemotron_shortcut/nvidia/gdp.py`, `vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py`, `vllm/models/nemotron_shortcut/nvidia/moe/runner.py` |
| 2026-12-17 | [#75264](https://github.com/vllm-project/vllm/pull/75264) | merged | [Model] Nemotron Shortcut: declare the GDP conv state's parts for heterogeneous-TP KV transfer | `tests/models/nemotron_shortcut/test_gdp_tp_transfer.py`, `vllm/models/nemotron_shortcut/nvidia/gdp.py` |
| 2026-12-20 | [#74061](https://github.com/vllm-project/vllm/pull/74061) | merged | [Model] SDSA: indexer cache follows the KV cache dtype; MTP head field | `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` |
| 2026-12-22 | [#74756](https://github.com/vllm-project/vllm/pull/74756) | merged | [Model] Support auxiliary hidden states in Nemotron Shortcut | `tests/models/nemotron_shortcut/test_aux_hidden_states.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/resid_fast.py` |
| 2026-12-22 | [#74891](https://github.com/vllm-project/vllm/pull/74891) | merged | [Model] Support FP8 indexer in Nemotron Shortcut | `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`, `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` |
| 2026-12-22 | [#73932](https://github.com/vllm-project/vllm/pull/73932) | merged | [Perf][MoE] Group Nemotron Shortcut BF16 routes for both GEMMs | `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py`, `tests/models/nemotron_shortcut/moe/test_kernels.py` |
| 2026-12-22 | [#75967](https://github.com/vllm-project/vllm/pull/75967) | merged | [Perf][Model] Limit MoE workspace, keep fusion during offload and simplify GDP and SDSA setup | `vllm/models/nemotron_shortcut/nvidia/gdp.py`, `vllm/models/nemotron_shortcut/nvidia/gdp_front.py`, `tests/models/nemotron_shortcut/test_gdp_prefill_paths.py` |
| 2026-12-22 | [#76407](https://github.com/vllm-project/vllm/pull/76407) | merged | [Bugfix][Nemotron Shortcut] Use the aligned block size for the SDSA MTP indexer | `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` |
| 2026-12-23 | [#76994](https://github.com/vllm-project/vllm/pull/76994) | merged | [CI][Bugfix] Share the caller stream in SDSA DCP tests | `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` |
| 2026-12-23 | [#77095](https://github.com/vllm-project/vllm/pull/77095) | merged | [2/3][Bugfix][Blackwell] Fix 256-col TMEM zero-base trap and missing tcgen05 wait_ld in CuTeDSL kernels | `vllm/models/nemotron_shortcut/nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py` |

## Per-PR Diff Audit Cards

### PR #68198 - [Model] Add Nemotron Shortcut (text, MTP, vision-language)

- Link: https://github.com/vllm-project/vllm/pull/68198
- Status/date: merged / 2026-11-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/__init__.py`, `tests/models/nemotron_shortcut/configuration_nemotron4.py`, `tests/models/nemotron_shortcut/moe/__init__.py`, `tests/models/nemotron_shortcut/moe/test_kernels.py`, `tests/models/nemotron_shortcut/moe/test_moe.py` and 38 files; associated commits `0fa666893b29`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +9593/-0, 9694 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0 (1140 lines); hunks: -0,0 +1,1140; symbols: get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple, group_frames_into_tubelets, touching `get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple`; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0 (929 lines); hunks: -0,0 +1,929; symbols: SdsaConfig, decode, prefill, fused, touching `SdsaConfig, decode, prefill`; `vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0 (833 lines); hunks: -0,0 +1,833; symbols: NemotronShortcutAttention, __init__, forward, project, touching `NemotronShortcutAttention, __init__, forward`; `vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: gdp_state_dtype, gdp_state_shape, missing_gdp_kernels, gdp_prefill, touching `gdp_state_dtype, gdp_state_shape, missing_gdp_kernels`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0 (1140 lines); hunks: -0,0 +1,1140; symbols: get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple, group_frames_into_tubelets
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0 (929 lines); hunks: -0,0 +1,929; symbols: SdsaConfig, decode, prefill, fused
  - `vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0 (833 lines); hunks: -0,0 +1,833; symbols: NemotronShortcutAttention, __init__, forward, project
  - `vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: gdp_state_dtype, gdp_state_shape, missing_gdp_kernels, gdp_prefill
  - `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` added +704/-0 (704 lines); hunks: -0,0 +1,704; symbols: DispatchedTokens, dispatch_tokens, run_experts, combine_tokens
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -0,0 +1,1140 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+"""Nemotron Shortcut vision-language model.
+The vision tower is vLLM's Pixtral encoder and the projector is Mistral3's
+spatial merger, in front of the Nemotron Shortcut language model.
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py
@@ -0,0 +1,929 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SDSA selection: each query row's exact Top-K keys, by one of two selectors.
+Dense: score every key of the row's request, then Top-K.
+Fused: sample a threshold, select candidates in one sweep, exact Top-K among
+them. SAMPLES keys of every PAGES 64-key pages are scored, each at its own
diff -- vllm/models/nemotron_shortcut/nvidia/model.py
@@ -0,0 +1,833 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0; `vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0; `vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0; `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` added +704/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` added +666/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/nemotron_shortcut/nvidia/vision.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69738 - [Perf][Model] Nemotron Shortcut SDSA: convert NVFP4 K/V once per request by key position

- Link: https://github.com/vllm-project/vllm/pull/69738
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`; associated commits `99d66fffac23`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +473/-70, 746 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55 (406 lines); hunks: -4,13 +4,17; -24,7 +28,11; symbols: supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl, __init__, touching `supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl`; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0 (83 lines); hunks: -24,6 +24,7; -453,3 +454,85 @@ def test_union_warm_up(monkeypatch, workspace_init) -> None:; symbols: test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip, touching `test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip`; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11 (39 lines); hunks: -88,7 +88,7 @@ class SdsaConfig:; -301,21 +301,27 @@ def _token_slots_kernel(; symbols: SdsaConfig, decode, _token_slots_kernel, _token_slots, touching `SdsaConfig, decode, _token_slots_kernel`; `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4 (15 lines); hunks: -55,10 +55,17 @@ def missing_requirements() -> tuple[str, ...]:; symbols: missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion, check_requirements, touching `missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55 (406 lines); hunks: -4,13 +4,17; -24,7 +28,11; symbols: supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl, __init__
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0 (83 lines); hunks: -24,6 +24,7; -453,3 +454,85 @@ def test_union_warm_up(monkeypatch, workspace_init) -> None:; symbols: test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11 (39 lines); hunks: -88,7 +88,7 @@ class SdsaConfig:; -301,21 +301,27 @@ def _token_slots_kernel(; symbols: SdsaConfig, decode, _token_slots_kernel, _token_slots
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4 (15 lines); hunks: -55,10 +55,17 @@ def missing_requirements() -> tuple[str, ...]:; symbols: missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion, check_requirements
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py
@@ -4,13 +4,17 @@
+import numpy as np
-from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import has_nvfp4_kv_gather
+from vllm.logger import init_logger
+from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import (
+    has_nvfp4_kv_conversion,
+)
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -24,6 +24,7 @@
+from vllm.utils.torch_utils import nvfp4_split_data_scale
@@ -453,3 +454,85 @@ def test_union_warm_up(monkeypatch, workspace_init) -> None:
+def test_nvfp4_prefill_launches() -> None:
+    """A prefill whose rows select at least its context converts it densely;
+    one whose regions exceed the workspace splits into launches that fit."""
+    launches, groups = backend._nvfp4_prefill_launches(
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py
@@ -88,7 +88,7 @@ class SdsaConfig:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11; `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69642 - [Bugfix][Nemotron Shortcut] Fix refits and match training video preprocessing

- Link: https://github.com/vllm-project/vllm/pull/69642
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `aec644a8f9e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +424/-95, 684 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: processor, process, test_t1_timestamps_survive_cache, test_loader_labels_and_frame_cap, touching `processor, process, test_t1_timestamps_survive_cache`; `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95 (225 lines); hunks: -11,9 +11,11; -69,6 +71,9; symbols: resize_video_frame, get_video_temporal_patch_size, training_video_frame_times, NemotronShortcutVideoBackend, touching `resize_video_frame, get_video_temporal_patch_size, training_video_frame_times`; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0 (15 lines); hunks: -28,6 +28,19; -48,6 +61,8 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: refit_weight_buckets, run, touching `refit_weight_buckets, run`; `vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0 (5 lines); hunks: -576,6 +576,8 @@ def mix(self, *projections: torch.Tensor) -> torch.Tensor:; -586,6 +588,9 @@ def check_sdsa_indexer_loaded(model: nn.Module, loaded: set[...; symbols: mix, check_sdsa_indexer_loaded, skip_indexer_weights, touching `mix, check_sdsa_indexer_loaded, skip_indexer_weights`.
- Code diff details:
  - `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: processor, process, test_t1_timestamps_survive_cache, test_loader_labels_and_frame_cap
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95 (225 lines); hunks: -11,9 +11,11; -69,6 +71,9; symbols: resize_video_frame, get_video_temporal_patch_size, training_video_frame_times, NemotronShortcutVideoBackend
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0 (15 lines); hunks: -28,6 +28,19; -48,6 +61,8 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: refit_weight_buckets, run
  - `vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0 (5 lines); hunks: -576,6 +576,8 @@ def mix(self, *projections: torch.Tensor) -> torch.Tensor:; -586,6 +588,9 @@ def check_sdsa_indexer_loaded(model: nn.Module, loaded: set[...; symbols: mix, check_sdsa_indexer_loaded, skip_indexer_weights
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/test_video_processing.py
@@ -0,0 +1,274 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import numpy as np
+import pytest
+import torch
+from PIL import Image
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -11,9 +11,11 @@
-from functools import cached_property
+from functools import cached_property, partial
+import cv2
+import numpy as np
@@ -69,6 +71,9 @@
+from vllm.transformers_utils.processors.nano_nemotron_vl import (
diff -- tests/models/nemotron_shortcut/test_sdsa_engine.py
@@ -28,6 +28,19 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95; `vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/test_video_processing.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62891 - [MyPy][9/N] Parent rollups and enable `tests/`

- Link: https://github.com/vllm-project/vllm/pull/62891
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` and 6 files; associated commits `deeb0ad9511b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 93 files, +433/-348, 2703 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5 (17 lines); hunks: -125,7 +125,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; -136,7 +136,9 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; symbols: __init__, check, test_decode_cudagraph_replays_changed_metadata, touching `__init__, check, test_decode_cudagraph_replays_changed_metadata`; `tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1 (4 lines); hunks: -1,6 +1,8; -209,7 +211,7 @@ def test_video_resize_is_independent_of_checkpoint_image_size(; symbols: test_video_resize_is_independent_of_checkpoint_image_size, touching `test_video_resize_is_independent_of_checkpoint_image_size`; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1 (3 lines); hunks: -100,7 +100,7 @@ def test_mixed_precision_resolves_each_expert_group(monkeypa...; -127,6 +127,7 @@ def test_unquantized_experts_prefer_flashinfer(monkeypatch,...; symbols: test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer, touching `test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer`; `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ def run(path, pipeline_parallel_size: int) -> list:; symbols: run, touching `run`.
- Code diff details:
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5 (17 lines); hunks: -125,7 +125,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; -136,7 +136,9 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; symbols: __init__, check, test_decode_cudagraph_replays_changed_metadata
  - `tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1 (4 lines); hunks: -1,6 +1,8; -209,7 +211,7 @@ def test_video_resize_is_independent_of_checkpoint_image_size(; symbols: test_video_resize_is_independent_of_checkpoint_image_size
  - `tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1 (3 lines); hunks: -100,7 +100,7 @@ def test_mixed_precision_resolves_each_expert_group(monkeypa...; -127,6 +127,7 @@ def test_unquantized_experts_prefer_flashinfer(monkeypatch,...; symbols: test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ def run(path, pipeline_parallel_size: int) -> list:; symbols: run
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: run
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -125,7 +125,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0) -> None:
-            if core.impl.fp8_kv:
+            if core.impl.fp8_kv:  # type: ignore[attr-defined]
@@ -136,7 +136,9 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0) -> None:
-            spec = cache.get_kv_cache_config(config).spec
+            kv_cache_config = cache.get_kv_cache_config(config)
+            assert kv_cache_config is not None
diff -- tests/models/nemotron_shortcut/test_video_processing.py
@@ -1,6 +1,8 @@
+from typing import cast
@@ -209,7 +211,7 @@ def test_video_resize_is_independent_of_checkpoint_image_size(
-    [video] = builder.get_dummy_mm_data(4096, {"video": 1}, {})["video"]
+    [video] = cast(list, builder.get_dummy_mm_data(4096, {"video": 1}, {})["video"])
diff -- tests/models/nemotron_shortcut/moe/test_selection.py
@@ -100,7 +100,7 @@ def test_mixed_precision_resolves_each_expert_group(monkeypatch):
-        (0, "NemotronShortcutModelOptNvFp4MoEMethod", (quant.nvfp4_config, config)),
+        (0, "NemotronShortcutModelOptNvFp4MoEMethod", (quant.nvfp4_config, config)),  # type: ignore[attr-defined]
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5; `tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1; `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +1/-1; `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_video_processing.py`, `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71285 - [Bugfix][MoE] Support Nemotron Shortcut BF16 without an explicit backend flag

- Link: https://github.com/vllm-project/vllm/pull/71285
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`; associated commits `169477f50093`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +108/-3, 155 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2 (53 lines); hunks: -1,7 +1,6; -73,3 +72,53 @@ def test_pp_matches_one_stage(tmp_path, monkeypatch) -> None:; symbols: test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend, touching `test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend`; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1 (39 lines); hunks: -1,6 +1,6; -13,6 +13,7; symbols: that, test_model_communication_restriction, _moe_config, touching `that, test_model_communication_restriction, _moe_config`; `vllm/model_executor/models/config.py` modified +19/-0 (19 lines); hunks: -1366,6 +1366,24 @@ def verify_and_update_model_config(cls, model_config: "Mo...; -1916,6 +1934,7 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config, NemotronHForCausalLMConfig, touching `verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config`.
- Code diff details:
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2 (53 lines); hunks: -1,7 +1,6; -73,3 +72,53 @@ def test_pp_matches_one_stage(tmp_path, monkeypatch) -> None:; symbols: test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend
  - `tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1 (39 lines); hunks: -1,6 +1,6; -13,6 +13,7; symbols: that, test_model_communication_restriction, _moe_config
  - `vllm/model_executor/models/config.py` modified +19/-0 (19 lines); hunks: -1366,6 +1366,24 @@ def verify_and_update_model_config(cls, model_config: "Mo...; -1916,6 +1934,7 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config, NemotronHForCausalLMConfig
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/test_pp_engine.py
@@ -1,7 +1,6 @@
-"""Pipeline parallelism through the whole engine on a tiny random-weight
-Nemotron Shortcut with `residual_in_fp32`, whose stages exchange fp32 streams."""
+"""Pipeline and expert parallelism through the engine on tiny Nemotron models."""
@@ -73,3 +72,53 @@ def test_pp_matches_one_stage(tmp_path, monkeypatch) -> None:
+def test_auto_ep_matches_explicit_backend(tmp_path, monkeypatch) -> None:
+    """Automatic EP selection must use AG/RS and preserve generated tokens."""
diff -- tests/models/nemotron_shortcut/moe/test_selection.py
@@ -1,6 +1,6 @@
-"""How Nemotron Shortcut picks its experts implementation (no GPU needed).
+"""How Nemotron Shortcut picks its experts and communication backends.
@@ -13,6 +13,7 @@
+from vllm.config import ModelConfig, ParallelConfig, VllmConfig
@@ -23,6 +24,42 @@
+from ..utils import make_config, save_checkpoint_config
diff -- vllm/model_executor/models/config.py
@@ -1366,6 +1366,24 @@ def verify_and_update_model_config(cls, model_config: "ModelConfig") -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1
  - runtime: `vllm/model_executor/models/config.py` modified +19/-0
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/moe/test_selection.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71333 - [Model] Nemotron Shortcut: support batch-sharded sampling

- Link: https://github.com/vllm-project/vllm/pull/71333
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `739290e9bef2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +6/-0, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0 (3 lines); hunks: -799,6 +799,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, get_mamba_state_dtype_from_config, touching `forward, compute_logits, compute_logits_local`; `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0 (3 lines); hunks: -1149,6 +1149,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, load_weights, touching `forward, compute_logits, compute_logits_local`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0 (3 lines); hunks: -799,6 +799,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, get_mamba_state_dtype_from_config
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0 (3 lines); hunks: -1149,6 +1149,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, load_weights
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/model.py
@@ -799,6 +799,9 @@ def forward(
+    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
+        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -1149,6 +1149,9 @@ def forward(
+    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
+        return self.language_model.compute_logits_local(hidden_states)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0; `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71276 - [Feature][Nemotron Shortcut] Long-context BF16 serving: bounded SDSA workspaces and SDSA decode context parallelism

- Link: https://github.com/vllm-project/vllm/pull/71276
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` and 7 files; associated commits `800c5749fe49`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +2171/-93, 2657 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0 (728 lines); hunks: -0,0 +1,728; symbols: dcp_local_lengths, _order_keys, _threshold_bin, _tie_share, touching `dcp_local_lengths, _order_keys, _threshold_bin`; `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: tp_group, Ranks, __init__, _wait, touching `tp_group, Ranks, __init__`; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26 (461 lines); hunks: -10,8 +10,20; -55,6 +67,9; symbols: SdsaIndexerBackend, build, DcpRound, SdsaIndexerMetadata, touching `SdsaIndexerBackend, build, DcpRound`; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24 (229 lines); hunks: -15,18 +15,29; -35,6 +46,7; symbols: SdsaIndexerCache, get_attn_backend, __init__, select, touching `SdsaIndexerCache, get_attn_backend, __init__`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0 (728 lines); hunks: -0,0 +1,728; symbols: dcp_local_lengths, _order_keys, _threshold_bin, _tie_share
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: tp_group, Ranks, __init__, _wait
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26 (461 lines); hunks: -10,8 +10,20; -55,6 +67,9; symbols: SdsaIndexerBackend, build, DcpRound, SdsaIndexerMetadata
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24 (229 lines); hunks: -15,18 +15,29; -35,6 +46,7; symbols: SdsaIndexerCache, get_attn_backend, __init__, select
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +142/-18 (160 lines); hunks: -26,6 +26,40; -44,6 +78,7 @@ def refit_weight_buckets(model: torch.nn.Module) -> None:; symbols: save_tiny_checkpoint, refit_weight_buckets, run
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py
@@ -0,0 +1,728 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SDSA under decode context parallelism (DCP), for BF16 K/V.
+With `--decode-context-parallel-size W` and W equal to the TP size, the DCP
+ranks are the TP ranks and each rank's SDSA caches (core K/V and indexer keys)
+hold the keys at positions `rank, rank + W, ...` (interleave 1): local key `j`
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py
@@ -0,0 +1,548 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SDSA under decode context parallelism (sdsa/dcp.py) on one GPU: W ranks run
+as threads, in lockstep, with emulated collectives (each rank deposits its
+input and reads every rank's; the combine merges as vLLM's DCP combine does).
+Rank r's caches hold the positions p with p % W == r, at local position
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py
@@ -10,8 +10,20 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +52/-23
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +142/-18; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +61/-2
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71316 - [Bugfix][Model] Nemotron Shortcut: remove GPU syncs from ragged MTP verify in GDP

- Status/date: merged / 2026-12-04T04:43:06Z
- Manual diff review of all 2 changed files, +77/−5, 129 diff lines. [Upstream PR](https://github.com/vllm-project/vllm/pull/71316)

A budget-trimmed MTP verification batch can give different draft counts to different requests. Building a rectangular GDP state-slot map from those ragged rows caused device-to-host synchronization and could fail during graph capture.

NemotronShortcutGDPMixer._spec_branch passes the scheduler’s num_spec_decode_tokens to both repeat_interleave calls as output_size. It marks live indices with index_fill_ so the scalar value is passed directly to the kernel. Padding slots retain -1, preventing writes to their saved states. [Source at the reviewed revision](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/nemotron_shortcut/nvidia/gdp.py#L629)

```python
padded.index_fill_(0, dst, False)
```

The patch changes gdp.py and tests/models/nemotron_shortcut/test_gdp_kernels.py. For draft counts (3, 1, 0, 3) and (0, 0), the test enables sync-debug errors in eager mode and checks graph replay against eager output, convolution state and SSM state with zero tolerance.

### PR #71555 - [Feature][Model] Add ordered Nemotron Shortcut expert sums

- Status/date: merged / 2026-12-07T09:09:12Z
- Reviewed the complete four-file diff, +81/−25 in 240 diff lines. [vLLM PR #71555](https://github.com/vllm-project/vllm/pull/71555)

Nemotron Shortcut's GDN attention limits global batch invariance. Operators can request a repeatable top-k expert sum independently with `--additional-config '{"nemotron_mxfp8_ordered_finalize":true}'`. In `nvidia/moe/config.py` the option accepts a boolean and defaults to false. In `moe/experts.py`, enabling it requires the FlashInfer CuTe DSL backend. In `moe/flashinfer.py`, the backend checks that FlashInfer accepts both options below. The global batch-invariant setting can also select this expert path. [Pinned implementation](https://github.com/vllm-project/vllm/blob/4064369ebcca527d8a38bffc38090d50cd81561b/vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py#L365-L377)

```python
options.update(use_fused_finalize=False, swap_ab=True)
```

`tests/models/nemotron_shortcut/moe/test_kernels.py` exercises the default, explicitly ordered and batch-invariant modes against the quantized reference. For ordered modes it checks exact expert outputs across repeats, reversed rows and a single row. This checks the reduction locally. The PR author's TP4+EP benchmark on four GB300s measured 2.3%, 5.4% and 9.7% lower output throughput at concurrency 1, 8 and 32 with ordering enabled.

### PR #71546 - [Bugfix][Model] Allow bucketed Nemotron Shortcut sparse refits

- Status/date: merged / 2026-12-07T10:18:45Z
- Reviewed the complete two-file diff, +28/−13 in 84 diff lines. [vLLM PR #71546](https://github.com/vllm-project/vllm/pull/71546)

After dummy startup, a partial weight bucket containing a layer norm could reach the SDSA indexer completeness check before the bucket containing the indexer. In `vllm/models/nemotron_shortcut/nvidia/model.py`, `load_nemotron_shortcut_weights` still checks sparse checkpoints on their initial plain load. `check_sdsa_indexer_loaded` now allows partial buckets during a reload session and remembers a successful plain indexer validation for later buckets. [Pinned loader](https://github.com/vllm-project/vllm/blob/4064369ebcca527d8a38bffc38090d50cd81561b/vllm/models/nemotron_shortcut/nvidia/model.py#L578-L593)

```python
if weight_update_active() or getattr(model, "_sdsa_indexer_validated", False):
    return
```

`tests/models/nemotron_shortcut/test_sdsa_engine.py` exercises both sequences on each worker. Between `start_reload` and `finish_reload` send norm, indexer, then an empty bucket. Outside the session send indexer, norm, then an empty bucket. Check exact parameter values and the returned names. The upstream GB300 TP2+MTP run used a backport on an older native runtime.

### PR #71540 - [Bugfix][Model] Track Nemotron Shortcut expert refits

- Status/date: merged / 2026-12-07T11:23:17Z

Packed up/down expert projections arrive as one checkpoint tensor per projection. The MoE loader splits that tensor by expert. During a layerwise refit, vLLM attaches a temporary loader to each parameter to record which shards have arrived. Calling the routed-experts module's loader directly skipped that bookkeeping. The change dispatches each expert slice through the destination parameter. [MoE caller](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/models/nemotron_shortcut/nvidia/moe/layer.py#L213-L249) · [Reload hook](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/model_executor/model_loader/reload/layerwise.py#L151-L164).

```python
for expert_id, expert_weight in enumerate(weight):
    param.weight_loader(
```

The test loads the same packed checkpoint into a cold module and a module after reload initialization. It finalizes the reload, then compares every named parameter with zero tolerance. On GB300 the authors reported a mismatch in all 1,024 elements of the failing tensor before the fix and both cases passing afterwards. This checks weight contents. The scale-address test below exercises graph replay separately. [Full diff, 51 lines in two files, +16/−2](https://github.com/vllm-project/vllm/pull/71540/files) · [Upstream run](https://github.com/vllm-project/vllm/pull/71540).

### PR #71541 - [Bugfix][Model] Preserve Nemotron Shortcut MXFP8 scale addresses

- Status/date: merged / 2026-12-07T11:23:28Z

A CUDA Graph captures the addresses of the MMA-layout MXFP8 scales. Replacing those tensors after a refit left replay reading their old contents even when the row-major checkpoint scales had been loaded correctly. The FlashInfer expert kernel converts both scale tensors, refills the existing storage when shape, dtype and device match, and allocates its constant per-expert alpha once. A change of geometry can require new storage. [Post-load caller](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py#L245-L269) · [Storage reuse predicate](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/model_executor/utils.py#L297-L312).

```python
refill_derived(self, "_w1_sf", w1_sf)
refill_derived(self, "_w2_sf", w2_sf)
```

The kernel test captures reads of both original scales. It writes two different pairs of checkpoint values, processes the weights and replays after each update, checking the captured values and alpha identity. The authors report that all four GB300 cases failed the stale-read assertion on the baseline and passed on the patch. [Full diff, 71 lines in two files, +26/−6](https://github.com/vllm-project/vllm/pull/71541/files) · [Upstream run and build](https://github.com/vllm-project/vllm/pull/71541).

### PR #72213 - [Spec Decode][Nemotron Shortcut] Reuse SDSA indices across MTP drafts

- Status/date: merged / 2026-12-07T16:02:06Z

Repeated MTP steps previously ran the SDSA indexer projections and selection for each draft. With `index_share_for_mtp_iteration`, the first step stores logical key positions before the prefill union or page conversion. Subsequent steps reuse the last query's selection until the next target verification. Attention still projects and writes its own K/V. DCP greater than one is rejected at startup for this option.

```python
slot = tl.argmin(keys, 0, tie_break_left=True)
tl.store(indices + slot, position)
```

With draft-key inclusion enabled, a missing causal key fills a −1 slot or replaces the smallest logical position. An existing key stays in place. Review the projection bypass in model.py, the MTP configuration, logical top-k storage in prefill.py and the update in attention.py. Backend tests exercise fused/unfused prefill and unequal query lengths. The engine test compares sharing off, frozen selection and fresh draft keys. Upstream reports acceptance by SPEED Bench split at DL7, k=2048, temperature 1 and concurrency 32. Its CPU config test and predecessor GPU results have distinct revisions. [Full diff, 752 lines across seven files, +463/−18](https://github.com/vllm-project/vllm/pull/72213/files) · [Selection and KV update](https://github.com/vllm-project/vllm/blob/ea1e6f65f2fec8acafa150f4bea697fbee75bb61/vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py#L83-L191) · [Reported measurements](https://github.com/vllm-project/vllm/pull/72213).

### PR #72514 - [Bugfix][Model] SDSA: fix the MTP head's union prefill masks

- Link: https://github.com/vllm-project/vllm/pull/72514
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`; associated commits `4b4f92cb994d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +51/-23, 238 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5 (35 lines); hunks: -97,7 +97,9 @@ class SdsaFixture:; -110,7 +112,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0,...; symbols: SdsaFixture, __init__, selected_positions, touching `SdsaFixture, __init__, selected_positions`; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4 (16 lines); hunks: -201,6 +201,15 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; -238,9 +247,6 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; symbols: __init__, build, _build_dcp, touching `__init__, build, _build_dcp`; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10 (14 lines); hunks: -224,13 +224,12 @@ def _split_at_indexer(vllm_config) -> None:; -243,15 +242,13 @@ def allocate_sdsa_buffers(vllm_config: VllmConfig, top_k:...; symbols: _split_at_indexer, SdsaBuffers, allocate_sdsa_buffers, __init__, touching `_split_at_indexer, SdsaBuffers, allocate_sdsa_buffers`; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2 (5 lines); hunks: -742,12 +742,14 @@ def __init__(; -861,7 +863,6 @@ def run(; symbols: __init__, run, touching `__init__, run`.
- Code diff details:
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5 (35 lines); hunks: -97,7 +97,9 @@ class SdsaFixture:; -110,7 +112,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0,...; symbols: SdsaFixture, __init__, selected_positions
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4 (16 lines); hunks: -201,6 +201,15 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; -238,9 +247,6 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; symbols: __init__, build, _build_dcp
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10 (14 lines); hunks: -224,13 +224,12 @@ def _split_at_indexer(vllm_config) -> None:; -243,15 +242,13 @@ def allocate_sdsa_buffers(vllm_config: VllmConfig, top_k:...; symbols: _split_at_indexer, SdsaBuffers, allocate_sdsa_buffers, __init__
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2 (5 lines); hunks: -742,12 +742,14 @@ def __init__(; -861,7 +863,6 @@ def run(; symbols: __init__, run
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` modified +2/-2 (4 lines); hunks: -424,8 +424,8 @@ def select_all(fixtures: list[DcpRankFixture]) -> None:; symbols: select_all
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -97,7 +97,9 @@ class SdsaFixture:
-    def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0, lock=True) -> None:
+    def __init__(
+        self, config, sdsa_config=NVFP4_KEYS, slack=0, lock=True, prefix="test.sdsa"
+    ) -> None:
@@ -110,7 +112,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0, lock=True) -> None:
-                prefix="test.sdsa",
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py
@@ -201,6 +201,15 @@ def __init__(self, *args, block_table_width: int, **kwargs) -> None:
+        # The union core's mask rows, in one buffer that each step's plan holds:
+        # every layer on the plan, an MTP head's too, writes its rows there.
+        group = union_group(self.heads)
+        max_model_len = config.model_config.max_model_len
+        columns = union_columns(group, self.sdsa_config.top_k, max_model_len)
+        max_tokens = config.scheduler_config.max_num_batched_tokens
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py
@@ -224,13 +224,12 @@ def _split_at_indexer(vllm_config) -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5; `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` modified +2/-2
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69772 - [Model] Nemotron Shortcut: EVS video token pruning for frames and tubelets

- Link: https://github.com/vllm-project/vllm/pull/69772
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `ef3d77311ce0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +442/-48, 682 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41 (315 lines); hunks: -8,9 +8,12; -31,6 +34,7; symbols: video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems, get_max_video_frames, touching `video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems`; `tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1 (145 lines); hunks: -1,6 +1,8; -18,6 +20,8; symbols: processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors, touching `processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41 (315 lines); hunks: -8,9 +8,12; -31,6 +34,7; symbols: video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems, get_max_video_frames
  - `tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1 (145 lines); hunks: -1,6 +1,8; -18,6 +20,8; symbols: processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -8,9 +8,12 @@
+import contextlib
+import itertools
-from collections.abc import Iterable, Mapping, Sequence
-from functools import cached_property, partial
+from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
+from fractions import Fraction
diff -- tests/models/nemotron_shortcut/test_video_processing.py
@@ -1,6 +1,8 @@
+import bisect
+from types import SimpleNamespace
@@ -18,6 +20,8 @@
+    NemotronShortcutForConditionalGeneration,
+    video_prompt_token_ids,
@@ -33,6 +37,7 @@ def processor(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41
  - tests: `tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/test_video_processing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72653 - [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups)

- Link: https://github.com/vllm-project/vllm/pull/72653
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/moe/experts.py`; associated commits `0b7e4fefc40b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +142/-850, 2098 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3 (4 lines); hunks: -701,9 +701,7 @@ def _get_quant_method(; symbols: _get_quant_method, touching `_get_quant_method`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3 (4 lines); hunks: -701,9 +701,7 @@ def _get_quant_method(; symbols: _get_quant_method
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/moe/experts.py
@@ -701,9 +701,7 @@ def _get_quant_method(
-            return NemotronShortcutModelOptNvFp4MoEMethod(
-                cast(ModelOptNvFp4Config, quant_config), moe_config
-            )
+            return NemotronShortcutModelOptNvFp4MoEMethod(quant_config, moe_config)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/nemotron_shortcut/nvidia/moe/experts.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71846 - [Misc] Raise the minimum Transformers version to 5.18.0

- Status/date: merged / 2026-12-08T01:03:45Z

Raising the Transformers floor to 5.18 also updates model configuration conventions, including the indexed-attention layer type. Check parsing of sparse-layer and MTP configuration on actual installed Transformers and checkpoint files before attributing a startup change to the kernel. This dependency change affects several model families.

`SPARSE_ATTENTION = "indexed_attention"` · [Changed source: `vllm/models/hy_v4_flash/configs.py`](https://github.com/vllm-project/vllm/blob/bc6b89ad68217d7efa9e9a59631aebc1a04464a5/vllm/models/hy_v4_flash/configs.py) · [Full patch, 647 lines, 28 files, +38/−148](https://github.com/vllm-project/vllm/pull/71846/files)

### PR #71062 - [Perf][Model] Nemotron Shortcut SDSA: block-outer KV cache

- Link: https://github.com/vllm-project/vllm/pull/71062
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` and 13 files; associated commits `b54e0cc4423e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +734/-217, 1602 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: vllm_config, default_layout, test_refuses_pp, core_spec, touching `vllm_config, default_layout, test_refuses_pp`; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37 (183 lines); hunks: -38,6 +38,11; -55,6 +60,9; symbols: SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch, supported_kv_cache_layouts, touching `SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch`; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32 (179 lines); hunks: -4,9 +4,10; -28,6 +29,8; symbols: worker_config, __init__, split_inputs, write_cached_keys, touching `worker_config, __init__, split_inputs`; `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: SelfAddressed, uses_slot_mapping, from_spec, SdsaCoreSpec, touching `SelfAddressed, uses_slot_mapping, from_spec`.
- Code diff details:
  - `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: vllm_config, default_layout, test_refuses_pp, core_spec
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37 (183 lines); hunks: -38,6 +38,11; -55,6 +60,9; symbols: SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch, supported_kv_cache_layouts
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32 (179 lines); hunks: -4,9 +4,10; -28,6 +29,8; symbols: worker_config, __init__, split_inputs, write_cached_keys
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: SelfAddressed, uses_slot_mapping, from_spec, SdsaCoreSpec
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-55 (56 lines); hunks: -1,16 +1,14; -22,58 +20,6; symbols: run, test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_block_outer.py
@@ -0,0 +1,212 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The block-outer (BLHNC) KV cache of Nemotron Shortcut, on CPU: the
+deployment the model refuses, and its block size and KV cache groups."""
+import math
+from types import SimpleNamespace
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py
@@ -38,6 +38,11 @@
+from vllm.models.nemotron_shortcut.nvidia.sdsa.sdsa_cache import (
+    SdsaCoreSpec,
+    SdsaIndexerSpec,
+    sdsa_core_cache_dtypes,
+)
@@ -55,6 +60,9 @@
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -4,9 +4,10 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32; `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-55
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37; `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +24/-11; `vllm/models/nemotron_shortcut/nvidia/model.py` modified +25/-3; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +18/-10
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52962 - [Mamba] Add INT8/FP8 Mamba2 SSM cache dtypes for FlashInfer ReplaySSM

- Link: https://github.com/vllm-project/vllm/pull/52962
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/gdp.py`; associated commits `07973b48b581`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +948/-98, 1767 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2 (4 lines); hunks: -16,7 +16,7; -45,7 +45,7; symbols: gdp_state_dtype, touching `gdp_state_dtype`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2 (4 lines); hunks: -16,7 +16,7; -45,7 +45,7; symbols: gdp_state_dtype
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/gdp.py
@@ -16,7 +16,7 @@
-from vllm.config.cache import MambaDType
+from vllm.config.cache import MambaDType, MambaSSMDType
@@ -45,7 +45,7 @@
-    mamba_ssm_cache_dtype: MambaDType = "auto",
+    mamba_ssm_cache_dtype: MambaSSMDType = "auto",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/nemotron_shortcut/nvidia/gdp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72056 - [Perf][Nemotron Shortcut] Speed up NVFP4 serving

- Link: https://github.com/vllm-project/vllm/pull/72056
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_router.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_fc1_relu2q.py`, `tests/models/nemotron_shortcut/test_gdp_kernels.py` and 37 files; associated commits `4e2e45ff4fb6`
- Generated inventory (not a manual audit): GitHub files API, 37 files, +14217/-410, 15763 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py` added +2357/-0 (2357 lines); hunks: -0,0 +1,2357; symbols: _per_token_fragment_plan, walk, _l2_cache_policy, _nemotron_shortcut_asm
- `vllm/models/nemotron_shortcut/nvidia/resid_quant.py` added +1579/-0 (1579 lines); hunks: -0,0 +1,1579; symbols: _rcp_approx, _e4m3_byte, _e2m1_nibble
- `vllm/models/nemotron_shortcut/nvidia/resid_fast.py` added +1514/-0 (1514 lines); hunks: -0,0 +1,1514; symbols: check_hidden_size, default_bpat, _ld_scalar, _retention
- `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +925/-131 (1056 lines); hunks: -6,10 +6,13; -24,23 +27,54; symbols: gdp_state_dtype, gdp_state_shape, missing_gdp_kernels, gdp_prefill
- `vllm/models/nemotron_shortcut/nvidia/mixed_fast.py` added +723/-0 (723 lines); hunks: -0,0 +1,723; symbols: _same_bits, _host_may_wait, SparseDecodeLauncher, __init__
- `vllm/models/nemotron_shortcut/nvidia/gdp_front.py` added +588/-0 (588 lines); hunks: -0,0 +1,588; symbols: _gdc, _front_gates, _front_conv, _front_kernel
- `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +394/-162 (556 lines); hunks: -13,13 +13,15; -75,9 +77,22; symbols: dcp_gather_page_bytes, _compact_nvfp4, __init__, supported_kv_cache_layouts
- `vllm/models/nemotron_shortcut/nvidia/sdsa/nvfp4_native.py` added +518/-0 (518 lines); hunks: -0,0 +1,518; symbols: _magnitude_bytes, _select_bytes, _scale_offsets, _decode_fp8

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py
@@ -0,0 +1,2357 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# ruff: noqa
+# Adapted from FlashInfer v0.7.6.post1 (BSD-3-Clause, license header below):
+# flashinfer/gemm/kernels/dense_blockscaled_gemm_sm100.py, with a fused clamped relu2 + NVFP4 quant
+# epilogue added (the Nemotron Shortcut parts below) and host attributes that nothing here reads dropped.
diff -- vllm/models/nemotron_shortcut/nvidia/resid_quant.py
@@ -0,0 +1,1579 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# ruff: noqa: E501
+"""Nemotron Shortcut residual / norm / quant folds.
+Around the fused wide-residual kernels of `resid_fast.py`, the step still runs
+separate passes that only re-read what a producer just wrote. Each fold below
diff -- vllm/models/nemotron_shortcut/nvidia/resid_fast.py
@@ -0,0 +1,1514 @@
```

### PR #71738 - [Perf][Model] Nemotron Shortcut: build image prompt token IDs from the patch grid

- Link: https://github.com/vllm-project/vllm/pull/71738
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `7917ef88ad98`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +41/-11, 87 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +36/-10 (46 lines); hunks: -13,7 +13,7; -565,6 +565,39 @@ def video_prompt_token_ids(; symbols: video_prompt_token_ids, _markers_are_added_tokens, image_grid_token_ids, profile_video_num_frames
- `tests/models/nemotron_shortcut/test_video_processing.py` modified +5/-1 (6 lines); hunks: -248,7 +248,11 @@ def test_image_size_uses_checkpoint_and_explicit_override(; symbols: test_image_size_uses_checkpoint_and_explicit_override, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -13,7 +13,7 @@
-from functools import cache, cached_property, partial
+from functools import cache, cached_property, lru_cache, partial
@@ -565,6 +565,39 @@ def video_prompt_token_ids(
+@lru_cache(maxsize=8)
+def _markers_are_added_tokens(processor: ProcessorMixin) -> bool:
+    """Whether the image markers are added tokens with the processor's IDs.
diff -- tests/models/nemotron_shortcut/test_video_processing.py
@@ -248,7 +248,11 @@ def test_image_size_uses_checkpoint_and_explicit_override(
-    assert result["prompt_token_ids"].count(1) == expected // 28 * (expected // 56)
+    hf_processor = mm_processor.info.get_hf_processor()
+    image = hf_processor.replace_image_token({"image_sizes": [pixels.shape[-2:]]}, 0)
+    assert result["prompt_token_ids"] == hf_processor.tokenizer.encode(
+        image, add_special_tokens=False
+    )
```

### PR #73933 - [Perf][MoE] Skip nonlocal Nemotron Shortcut expert projections

- Link: https://github.com/vllm-project/vllm/pull/73933
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py`; associated commits `2a675107f64e`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +32/-8, 83 patch lines available.

- `tests/models/nemotron_shortcut/moe/test_kernels.py` modified +24/-2 (26 lines); hunks: -1,7 +1,6; -12,6 +11,29; symbols: test_triton_experts_sum_only_local_routes
- `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py` modified +8/-6 (14 lines); hunks: -58,27 +58,29 @@ def _expert_mm(; -91,7 +93,7 @@ def _expert_mm(; symbols: _expert_mm

```diff
diff -- tests/models/nemotron_shortcut/moe/test_kernels.py
@@ -1,7 +1,6 @@
-"""The CuTe-DSL MXFP8 experts against a reference (the Triton experts are covered
-by `test_moe.py`)."""
+"""Kernel tests for Nemotron Shortcut's routed experts."""
@@ -12,6 +11,29 @@
+@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
+def test_triton_experts_sum_only_local_routes(mxfp8):
diff -- vllm/models/nemotron_shortcut/nvidia/moe/kernels.py
@@ -58,27 +58,29 @@ def _expert_mm(
-    token = assignment // TOP
+    if (expert < BEGIN) | (expert >= END):
+        # Both projections skip this row, and _expert_sum masks it out.
+        return
-    valid = (expert >= BEGIN) & (expert < END)
-    row = token if FIRST else assignment
```

### PR #74566 - [Bugfix][Nemotron Shortcut] Drop the prebuilt launchers' runtime bit checks

- Link: https://github.com/vllm-project/vllm/pull/74566
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/test_mixed_fast.py`, `vllm/models/nemotron_shortcut/nvidia/mixed_fast.py`; associated commits `0f76e58415bd`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +18/-183, 322 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/mixed_fast.py` modified +9/-117 (126 lines); hunks: -16,8 +16,8; -37,36 +37,12; symbols: _same_bits, _host_may_wait, SparseDecodeLauncher, __init__
- `tests/models/nemotron_shortcut/test_mixed_fast.py` modified +9/-66 (75 lines); hunks: -119,10 +119,8 @@ def _decode_wrapper(keys, values, workspace, counters, top_...; -168,53 +166,6 @@ def wrong_scale(self, *a, **kw):; symbols: _decode_wrapper, test_sparse_decode_launcher_matches_the_wrapper, wrong_scale, test_sparse_decode_launcher_checks_once_and_raises_on_a_mismatch

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/mixed_fast.py
@@ -16,8 +16,8 @@
-  once per layer call instead of once per launch (checked against the
-  wrapper's output, bit for bit, once per process; a difference raises).
+  once per layer call instead of once per launch (tests compare it with the
+  wrapper's output bit for bit).
@@ -37,36 +37,12 @@
-from vllm.logger import init_logger
diff -- tests/models/nemotron_shortcut/test_mixed_fast.py
@@ -119,10 +119,8 @@ def _decode_wrapper(keys, values, workspace, counters, top_k, bmm1, bmm2, *call)
-    under CI's sync check (no host wait), once the one-time check has run
-    (the next test checks it); a wrong argument (a doubled BMM1 scale) shows
-    in the output."""
-    monkeypatch.setattr(mixed_fast, "_FMHA_CHECKED", [True])
+    under CI's sync check (no host wait); a wrong argument (a doubled BMM1
+    scale) shows in the output."""
```

### PR #74692 - [Bugfix][Nemotron Shortcut] Never return the split MoE finish's input

- Link: https://github.com/vllm-project/vllm/pull/74692
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_overlap.py`, `tests/models/nemotron_shortcut/test_resid_quant_engine.py`, `vllm/models/nemotron_shortcut/nvidia/moe/runner.py`; associated commits `badb265cf8ba`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +96/-2, 111 patch lines available.

- `tests/models/nemotron_shortcut/test_resid_quant_engine.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: _split_finish_layers, test_tp1_engine_runs_the_compiled_split_moe_finish
- `tests/models/nemotron_shortcut/moe/test_overlap.py` modified +17/-0 (17 lines); hunks: -191,3 +191,20 @@ def test_graph_pieces_join_the_dispatch_before_they_end(gro...; symbols: test_graph_pieces_join_the_dispatch_before_they_end, test_split_finish_never_returns_its_input
- `vllm/models/nemotron_shortcut/nvidia/moe/runner.py` modified +8/-2 (10 lines); hunks: -585,9 +585,15 @@ def _finish_split(; symbols: _finish_split, _finish_split_fake

```diff
diff -- tests/models/nemotron_shortcut/test_resid_quant_engine.py
@@ -0,0 +1,71 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The residual / quant folds through the engine on a tiny random-weight model."""
+import pytest
+from tests.models.nemotron_shortcut.utils import make_config, save_checkpoint_config
+from vllm import SamplingParams
diff -- tests/models/nemotron_shortcut/moe/test_overlap.py
@@ -191,3 +191,20 @@ def test_graph_pieces_join_the_dispatch_before_they_end(group, dtype):
+def test_split_finish_never_returns_its_input(group):
+    """With TP 1 the shared output is not reduced, so the split finish must
+    copy it: a custom op may not return its input's memory."""
+    moe = _moe(torch.bfloat16)
+    routed, shared = _inputs(moe)
+    dispatch = moe.begin_staged(routed)
diff -- vllm/models/nemotron_shortcut/nvidia/moe/runner.py
@@ -585,9 +585,15 @@ def _finish_split(
```

### PR #74474 - [Bugfix][Multimodal] Hash video loader metadata for raw-frame items

- Link: https://github.com/vllm-project/vllm/pull/74474
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `88223d5a470c`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +35/-39, 103 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +0/-34 (34 lines); hunks: -58,7 +58,6; -622,40 +621,7 @@ def profile_video_num_frames(; symbols: profile_video_num_frames, _TimedVideoProcessorItems, adds, get_item_for_hash

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -58,7 +58,6 @@
-    MultiModalDataParser,
@@ -622,40 +621,7 @@ def profile_video_num_frames(
-class _TimedVideoProcessorItems(VideoProcessorItems):
-    """Video items whose processor-cache key includes the loader metadata.
-    For every T the prompt carries each frame's time, which comes from the
-    metadata (`fps`, `frames_indices`). The base class adds the metadata
```

### PR #74298 - [Model] Nemotron Shortcut: support LoRA with BF16 experts (language model only)

- Link: https://github.com/vllm-project/vllm/pull/74298
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/test_gdp_sharding.py`, `vllm/models/nemotron_shortcut/nvidia/gdp.py`, `vllm/models/nemotron_shortcut/nvidia/mlp.py`, `vllm/models/nemotron_shortcut/nvidia/model.py` and 11 files; associated commits `a565e25552ad`
- Generated inventory (not a manual audit): GitHub files API, 13 files, +221/-75, 546 patch lines available.

- `tests/models/nemotron_shortcut/test_gdp_sharding.py` modified +28/-30 (58 lines); hunks: -1,49 +1,47; symbols: _row_coded, test_in_proj_scales_follow_the_weight_rows, test_in_proj_shards_by_head
- `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +15/-27 (42 lines); hunks: -29,7 +29,10; -232,29 +235,16 @@ def weight_loader(param: nn.Parameter, loaded_weight: torc...; symbols: weight_loader, install_gdp_in_proj_loaders, gdp_in_proj_output_sizes, __init__
- `vllm/models/nemotron_shortcut/nvidia/moe/clamped_experts.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: ClampedRelu2Mixin, activation, NemotronShortcutFusedTritonExperts
- `tests/models/nemotron_shortcut/moe/test_selection.py` modified +26/-0 (26 lines); hunks: -22,6 +22,9; -168,6 +171,29 @@ def test_unquantized_experts_prefer_flashinfer(monkeypatch,...; symbols: test_unquantized_experts_prefer_flashinfer, test_lora_unquantized_experts_use_fused_triton, test_fused_triton_experts_apply_the_clamp
- `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +20/-2 (22 lines); hunks: -57,6 +57,9; -389,14 +392,19 @@ class NemotronShortcutMoEMethod(FusedMoEMethodBase):; symbols: NemotronShortcutMoEMethod, __init__, select_mxfp8_experts, _get_quant_method
- `vllm/models/nemotron_shortcut/nvidia/moe/layer.py` modified +11/-6 (17 lines); hunks: -263,6 +263,11 @@ def route_logit_space(; -271,17 +276,17 @@ def begin_staged(; symbols: route_logit_space, runner, begin_staged, receive_staged
- `vllm/models/nemotron_shortcut/nvidia/mlp.py` modified +8/-5 (13 lines); hunks: -18,6 +18,13; -27,11 +34,7 @@ def __init__(self, config: PreTrainedConfig) -> None:; symbols: soft_clamp, NemotronShortcutClampedActivation, __init__, forward
- `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +5/-3 (8 lines); hunks: -2,7 +2,7; -198,7 +198,7 @@ def nemotron_shortcut_sdsa_indexer(; symbols: nemotron_shortcut_sdsa_indexer, __init__

```diff
diff -- tests/models/nemotron_shortcut/test_gdp_sharding.py
@@ -1,49 +1,47 @@
-"""Block scales of the fused GDP in_proj are sharded like its weight under TP
-(quantized checkpoints once loaded another rank's scales)."""
-from types import SimpleNamespace
+"""The fused GDP in_proj, a MergedColumnParallelLinear with one slice per
+householder, gives every TP rank the same heads from every householder."""
-from torch import nn
diff -- vllm/models/nemotron_shortcut/nvidia/gdp.py
@@ -29,7 +29,10 @@
-from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
+from vllm.model_executor.layers.linear import (
+    MergedColumnParallelLinear,
+    RowParallelLinear,
+)
@@ -232,29 +235,16 @@ def weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
diff -- vllm/models/nemotron_shortcut/nvidia/moe/clamped_experts.py
@@ -0,0 +1,32 @@
```

### PR #70270 - [Bugfix][Multimodal] Reject text fallback matches that change special tokens

- Link: https://github.com/vllm-project/vllm/pull/70270
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `778527c5c04e`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +516/-43, 683 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +0/-8 (8 lines); hunks: -847,14 +847,6 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, NemotronShortcutMultiModalProcessor, _apply_prompt_updates_via_text, _get_cache_missing_items

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -847,14 +847,6 @@ def get_dummy_mm_data(
-    def _apply_prompt_updates_via_text(
-        self, token_ids, mm_prompt_updates, *, encode_segments_separately=False
-    ):
-        # Keep BPE merges across chat text from changing the video header.
-        return super()._apply_prompt_updates_via_text(
-            token_ids, mm_prompt_updates, encode_segments_separately=True
```

### PR #74666 - [Perf][Model] Start experts after the mixer and batch prefill attention calls

- Link: https://github.com/vllm-project/vllm/pull/74666
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_moe.py`, `tests/models/nemotron_shortcut/moe/test_router.py`, `tests/models/nemotron_shortcut/test_wide_residual.py`, `vllm/models/nemotron_shortcut/nvidia/gdp.py`, `vllm/models/nemotron_shortcut/nvidia/model.py` and 10 files; associated commits `cacd9538b7c8`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +384/-61, 638 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +96/-0 (96 lines); hunks: -49,6 +49,7; -182,6 +183,90 @@ def gdp_prefill(; symbols: gdp_prefill, GdpPrefillPlans, CompileKey, get_warmup_keys
- `vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py` modified +59/-0 (59 lines); hunks: -66,6 +66,14 @@ def _activation_type() -> Any:; -138,6 +146,13 @@ def __init__(; symbols: _activation_type, _cute_dsl_fused_moe, __init__, _supports_current_device
- `vllm/models/nemotron_shortcut/nvidia/moe/runner.py` modified +50/-6 (56 lines); hunks: -36,6 +36,8; -50,6 +52,8; symbols: _Routed, _launch_on_side_stream, _dispatch_quantizes, _capturing_graph_piece
- `vllm/models/nemotron_shortcut/nvidia/model.py` modified +43/-12 (55 lines); hunks: -241,11 +241,20 @@ def __init__(self, config: PreTrainedConfig) -> None:; -261,23 +270,41 @@ def __init__(self, config: PreTrainedConfig) -> None:; symbols: __init__, process_weights_after_loading, forward, NemotronShortcutWideResidualConnection
- `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +53/-0 (53 lines); hunks: -34,6 +34,7; -130,6 +131,58 @@ def dispatch_tokens(; symbols: dispatch_tokens, quantize_for_dispatch, gather_dispatch, run_experts
- `tests/models/nemotron_shortcut/test_wide_residual.py` added +50/-0 (50 lines); hunks: -0,0 +1,50; symbols: _loaded, test_write_uses_the_per_forward_factors, test_read_uses_the_per_forward_factors
- `vllm/models/nemotron_shortcut/nvidia/moe/layer.py` modified +7/-27 (34 lines); hunks: -17,10 +17,11; -46,27 +47,6; symbols: dp_padding_rows, NemotronShortcutMoEOutput, route_logit_space
- `tests/models/nemotron_shortcut/moe/test_moe.py` modified +21/-0 (21 lines); hunks: -200,6 +200,27 @@ def test_loads_nvfp4_expert_scales_without_folding_twice():; symbols: test_loads_nvfp4_expert_scales_without_folding_twice, test_padding_rows_get_no_experts, test_graph_replay_routes_the_new_inputs

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/gdp.py
@@ -49,6 +49,7 @@
+from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
@@ -182,6 +183,90 @@ def gdp_prefill(
+# The most sequences a warm-up prefill step holds. Past it a step of the largest
+# token count averages under max_num_batched_tokens / 64 tokens per sequence,
+# where cuDNN neither chains nor splits off a tail.
+_WARMUP_MAX_SEQS = 64
diff -- vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py
@@ -66,6 +66,14 @@ def _activation_type() -> Any:
+# FlashInfer's CUTLASS fused MoE allocates its scratch on every call unless it
+# is given one, from whatever the allocator has left once the KV cache has grown.
+# The routed experts of every layer run one after another on the compute stream,
+# so one buffer per device and size serves them all, inside CUDA graphs too.
+# Never freed: captured graphs keep its address.
+_cutlass_workspaces: dict[tuple[torch.device, int], torch.Tensor] = {}
diff -- vllm/models/nemotron_shortcut/nvidia/moe/runner.py
@@ -36,6 +36,8 @@
```

### PR #75264 - [Model] Nemotron Shortcut: declare the GDP conv state's parts for heterogeneous-TP KV transfer

- Link: https://github.com/vllm-project/vllm/pull/75264
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/test_gdp_tp_transfer.py`, `vllm/models/nemotron_shortcut/nvidia/gdp.py`; associated commits `a1192b0510da`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +184/-1, 207 patch lines available.

- `tests/models/nemotron_shortcut/test_gdp_tp_transfer.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: _layer_spec, _rank_page, shard, test_decode_ranks_get_their_channels
- `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +37/-1 (38 lines); hunks: -41,7 +41,10; -128,6 +131,26 @@ def gdp_state_shape(; symbols: gdp_state_shape, gdp_conv_parts, get_state_dtype, get_kv_cache_spec

```diff
diff -- tests/models/nemotron_shortcut/test_gdp_tp_transfer.py
@@ -0,0 +1,147 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""A GDP layer declares the parts of its conv state, so KV transfer between
+prefill and decode engines of different TP sizes hands each decode rank its own
+channels of every part."""
+from dataclasses import replace
diff -- vllm/models/nemotron_shortcut/nvidia/gdp.py
@@ -41,7 +41,10 @@
-from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
+from vllm.model_executor.layers.mamba.mamba_utils import (
+    create_conv_temporal_state_spec,
+    is_conv_state_dim_first,
+)
@@ -128,6 +131,26 @@ def gdp_state_shape(
```

### PR #74061 - [Model] SDSA: indexer cache follows the KV cache dtype; MTP head field

- Link: https://github.com/vllm-project/vllm/pull/74061
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/mtp.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` and 6 files; associated commits `dd32042a1eae`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +129/-64, 365 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +43/-23 (66 lines); hunks: -31,7 +31,7; -52,6 +52,11; symbols: fused, get_sdsa_config, get_indexer_cache_dtype, get_mtp_indexer_cache_dtype
- `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py` modified +17/-21 (38 lines); hunks: -8,7 +8,7; -21,53 +21,49; symbols: test_sdsa_config_comes_from_the_model_config, test_mtp_draft_token_inclusion_comes_from_text_config, test_sdsa_config_refuses_what_sdsa_does_not_have, compilation
- `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` modified +23/-14 (37 lines); hunks: -8,6 +8,7; -75,6 +76,9 @@ def sdsa_core_cache_dtypes(vllm_config: VllmConfig) -> tuple[s...; symbols: sdsa_core_cache_dtypes, packed_sdsa_block_size
- `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` modified +32/-2 (34 lines); hunks: -66,20 +66,26; -210,3 +216,27 @@ def test_block_outer_row():; symbols: vllm_config, test_block_outer_row, test_mtp_indexer_cache_follows_its_own_kv_cache
- `vllm/models/nemotron_shortcut/nvidia/model.py` modified +9/-2 (11 lines); hunks: -192,7 +192,9 @@ def __init__(; -680,7 +682,7 @@ def load_nemotron_shortcut_weights(; symbols: __init__, load_nemotron_shortcut_weights, check_supported
- `vllm/models/nemotron_shortcut/nvidia/mtp.py` modified +5/-2 (7 lines); hunks: -61,6 +61,7; -262,10 +263,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: NemotronShortcutMTPLayer, __init__

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py
@@ -31,7 +31,7 @@
-from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
+from vllm.model_executor.layers.linear import LinearBase
@@ -52,6 +52,11 @@
+KV_CACHE_TO_INDEXER_DTYPE: dict[str, Literal["nvfp4", "bf16"]] = {
+    "auto": "bf16",
+    "bfloat16": "bf16",
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py
@@ -8,7 +8,7 @@
-from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
+from vllm.model_executor.layers.linear import LinearBase
@@ -21,53 +21,49 @@
-# Stand-ins for the indexer's key projection: BF16, quantized or not.
-UNQUANTIZED = SimpleNamespace(
-    quant_method=UnquantizedLinearMethod(), params_dtype=torch.bfloat16
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py
@@ -8,6 +8,7 @@
```

### PR #74756 - [Model] Support auxiliary hidden states in Nemotron Shortcut

- Link: https://github.com/vllm-project/vllm/pull/74756
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/test_aux_hidden_states.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/resid_fast.py`, `vllm/models/nemotron_shortcut/nvidia/resid_quant.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `884f025346d5`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +119/-21, 230 patch lines available.

- `tests/models/nemotron_shortcut/test_aux_hidden_states.py` added +59/-0 (59 lines); hunks: -0,0 +1,59; symbols: test_aux_states_are_post_block_stream_means
- `vllm/models/nemotron_shortcut/nvidia/model.py` modified +39/-16 (55 lines); hunks: -46,7 +46,12; -716,7 +721,7 @@ def check_supported(vllm_config: VllmConfig) -> None:; symbols: check_supported, NemotronShortcutTextModel, __init__, forward
- `vllm/models/nemotron_shortcut/nvidia/resid_fast.py` modified +9/-2 (11 lines); hunks: -1502,13 +1502,20 @@ def model_supported(model, vllm_config) -> str | None:; symbols: model_supported, forward_backbone
- `vllm/models/nemotron_shortcut/nvidia/resid_quant.py` modified +9/-2 (11 lines); hunks: -1438,14 +1438,21 @@ def _layer_fast_q(layer, streams, pre, spec: _SpecQ, sto...; symbols: _layer_fast_q, forward_backbone
- `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-1 (4 lines); hunks: -33,6 +33,7; -1170,6 +1171,7 @@ class NemotronShortcutForConditionalGeneration(; symbols: NemotronShortcutForConditionalGeneration, forward

```diff
diff -- tests/models/nemotron_shortcut/test_aux_hidden_states.py
@@ -0,0 +1,59 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+import torch
+from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
+from vllm.model_executor.model_loader.utils import initialize_model
diff -- vllm/models/nemotron_shortcut/nvidia/model.py
@@ -46,7 +46,12 @@
-from vllm.model_executor.models.interfaces import IsHybrid, SupportsPP
+from vllm.model_executor.models.interfaces import (
+    EagleModelMixin,
+    IsHybrid,
+    SupportsEagle3,
+    SupportsPP,
diff -- vllm/models/nemotron_shortcut/nvidia/resid_fast.py
@@ -1502,13 +1502,20 @@ def model_supported(model, vllm_config) -> str | None:
```

### PR #74891 - [Model] Support FP8 indexer in Nemotron Shortcut

- Link: https://github.com/vllm-project/vllm/pull/74891
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` and 6 files; associated commits `2f419ebfa4be`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +145/-48, 402 patch lines available.

- `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +78/-16 (94 lines); hunks: -249,8 +249,9 @@ def write_cached_keys(self, cached: torch.Tensor) -> None:; -334,6 +335,17 @@ def check(self, inputs: list[torch.Tensor], output: torch.T...; symbols: write_cached_keys, check, selected_positions, test_sdsa_matches_reference
- `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +48/-19 (67 lines); hunks: -47,14 +47,18; -64,6 +68,9; symbols: SdsaConfig, fused, get_indexer_cache_dtype, get_mtp_indexer_cache_dtype
- `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` modified +5/-5 (10 lines); hunks: -224,8 +224,7 @@ def test_mtp_indexer_cache_follows_its_own_kv_cache():; -235,8 +234,9 @@ def test_mtp_indexer_cache_follows_its_own_kv_cache():; symbols: test_mtp_indexer_cache_follows_its_own_kv_cache
- `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py` modified +7/-3 (10 lines); hunks: -31,12 +31,15; -52,8 +55,9 @@ def test_mtp_draft_token_inclusion_comes_from_text_config(incl...; symbols: test_sdsa_config_comes_from_the_model_config, test_mtp_draft_token_inclusion_comes_from_text_config, test_sdsa_config_refuses_what_sdsa_does_not_have
- `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +6/-4 (10 lines); hunks: -297,7 +297,7 @@ def __init__(; -555,12 +555,14 @@ def select(self, query: torch.Tensor, key: torch.Tensor) -...; symbols: __init__, select
- `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +1/-1 (2 lines); hunks: -103,7 +103,7 @@ def _compact_nvfp4(kv, scales, *args, **kwargs) -> None:; symbols: _compact_nvfp4, SdsaIndexerBackend, get_name

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -249,8 +249,9 @@ def write_cached_keys(self, cached: torch.Tensor) -> None:
-        if scales is None:  # BF16 keys, as they are
-            keys[page, offset] = index_key
+        if scales is None:  # BF16 or FP8 keys (index_put_ lacks float8)
+            key_bytes = index_key.to(keys.dtype).view(torch.uint8)
+            keys.view(torch.uint8)[page, offset] = key_bytes
@@ -334,6 +335,17 @@ def check(self, inputs: list[torch.Tensor], output: torch.Tensor) -> None:
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py
@@ -47,14 +47,18 @@
-# 128 E2M1 values two to a byte, with an E4M3 scale per 16; BF16 has no scales.
+# 128 E2M1 values two to a byte, with an E4M3 scale per 16; BF16 and FP8 (E4M3)
+# have no scales.
+    "fp8": (torch.float8_e4m3fn, 128, 0),
-KV_CACHE_TO_INDEXER_DTYPE: dict[str, Literal["nvfp4", "bf16"]] = {
+KV_CACHE_TO_INDEXER_DTYPE: dict[str, Literal["nvfp4", "fp8", "bf16"]] = {
diff -- tests/models/nemotron_shortcut/sdsa/test_block_outer.py
@@ -224,8 +224,7 @@ def test_mtp_indexer_cache_follows_its_own_kv_cache():
```

### PR #73932 - [Perf][MoE] Group Nemotron Shortcut BF16 routes for both GEMMs

- Link: https://github.com/vllm-project/vllm/pull/73932
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py`; associated commits `d484b70eb93b`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +180/-16, 274 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py` modified +132/-16 (148 lines); hunks: -11,12 +11,24; -52,6 +64,7 @@ def _expert_mm(; symbols: _activate, mxfp8_quantize_block, _expert_mm
- `tests/models/nemotron_shortcut/moe/test_kernels.py` modified +33/-0 (33 lines); hunks: -188,3 +188,36 @@ def apply(x, ids, routing):; symbols: apply, test_bf16_experts_preserve_route_order_on_graph_replay

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/moe/kernels.py
@@ -11,12 +11,24 @@
+from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
+    moe_align_block_size,
+)
+from vllm.platforms import current_platform
+@triton.jit
+def _activate(value, clamp: tl.constexpr, dtype: tl.constexpr):
diff -- tests/models/nemotron_shortcut/moe/test_kernels.py
@@ -188,3 +188,36 @@ def apply(x, ids, routing):
+@pytest.mark.parametrize("tokens", [4, 5, 19])
+@torch.inference_mode()
+def test_bf16_experts_preserve_route_order_on_graph_replay(tokens):
+    """Replay changed routes on both sides of the Hopper threshold and across tiles."""
+    from vllm.models.nemotron_shortcut.nvidia.moe.kernels import routed_experts
+    torch.manual_seed(7)
```

### PR #75967 - [Perf][Model] Limit MoE workspace, keep fusion during offload and simplify GDP and SDSA setup

- Link: https://github.com/vllm-project/vllm/pull/75967
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_gdp_kernels.py`, `tests/models/nemotron_shortcut/test_gdp_prefill_paths.py`, `tests/models/nemotron_shortcut/test_weight_prefetch.py` and 14 files; associated commits `28202a5c8dc8`
- Generated inventory (not a manual audit): GitHub files API, 14 files, +674/-168, 1451 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +118/-61 (179 lines); hunks: -12,7 +12,9; -387,6 +389,9 @@ class GdpCheckpointSplit:; symbols: GdpCheckpointSplit, plan_gdp_checkpoint_split, _fresh_aligned
- `vllm/models/nemotron_shortcut/nvidia/gdp_front.py` modified +124/-44 (168 lines); hunks: -36,6 +36,7; -59,6 +60,7; symbols: _gdc, _front_gates, _front_conv
- `tests/models/nemotron_shortcut/test_gdp_prefill_paths.py` modified +74/-4 (78 lines); hunks: -16,6 +16,7; -40,9 +41,21 @@ def _rows(num_tokens: int, width: int, device, scale: float =...; symbols: _rows, test_front_matches_the_three_kernels
- `tests/models/nemotron_shortcut/moe/test_selection.py` modified +69/-0 (69 lines); hunks: -262,3 +262,72 @@ def test_experts_claim_only_the_non_gated_relu2():; symbols: test_experts_claim_only_the_non_gated_relu2, _flashinfer_experts, test_flashinfer_experts_split_batches_past_the_chunk_size
- `vllm/models/nemotron_shortcut/nvidia/resid_fast.py` modified +54/-9 (63 lines); hunks: -1456,18 +1456,51 @@ def _layer_fast(layer, streams, pre, spec: _Spec, store:...; -1491,6 +1524,8 @@ def model_supported(model, vllm_config) -> str | None:; symbols: _layer_fast, _configure_weight_offload, model_supported
- `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +60/-0 (60 lines); hunks: -46,6 +46,7; -102,6 +103,36 @@ def _compact_nvfp4(kv, scales, *args, **kwargs) -> None:; symbols: _compact_nvfp4, _uniform_slots_kernel, SdsaIndexerBackend, kernel_page_slots
- `tests/models/nemotron_shortcut/test_gdp_kernels.py` modified +29/-19 (48 lines); hunks: -547,26 +547,22 @@ def run(kernel, read=read, slots=slots, **kwargs):; -643,8 +639,21 @@ def run(token_ranges, init):; symbols: run, test_split_prefill_matches_two_passes
- `tests/models/nemotron_shortcut/test_weight_prefetch.py` modified +35/-10 (45 lines); hunks: -76,20 +76,12 @@ def _run(path, monkeypatch, **offload) -> tuple[list[float],...; -99,9 +91,17 @@ def test_weight_prefetch_runs_the_layer_loop(tmp_path, monkey...; symbols: _run, test_weight_prefetch_runs_the_layer_loop, _save_checkpoint

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/gdp.py
@@ -12,7 +12,9 @@
+from collections import deque
+from itertools import accumulate
@@ -387,6 +389,9 @@ class GdpCheckpointSplit:
+    # Inverse of tokens, with phase 2 starting at padded_n1(num_tokens_1).
+    phase_rows: torch.Tensor | None = None
+    num_phase_rows: int = 0
diff -- vllm/models/nemotron_shortcut/nvidia/gdp_front.py
@@ -36,6 +36,7 @@
+from collections import deque
@@ -59,6 +60,7 @@
+    from triton.experimental.gluon.language.nvidia.ampere import async_copy
@@ -92,16 +94,25 @@ def _front_gates(
+        rowmap_ptr,
+        ROWMAP: gl.constexpr,
diff -- tests/models/nemotron_shortcut/test_gdp_prefill_paths.py
@@ -16,6 +16,7 @@
```

### PR #76407 - [Bugfix][Nemotron Shortcut] Use the aligned block size for the SDSA MTP indexer

- Link: https://github.com/vllm-project/vllm/pull/76407
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`; associated commits `4afd8804c391`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +21/-2, 48 patch lines available.

- `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` modified +12/-1 (13 lines); hunks: -16,7 +16,8; -240,3 +241,13 @@ def test_mtp_indexer_cache_follows_its_own_kv_cache():; symbols: test_mtp_indexer_cache_follows_its_own_kv_cache, test_mtp_indexer_uses_aligned_block_size
- `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +9/-1 (10 lines); hunks: -72,7 +72,7; -127,6 +127,14 @@ def __init__(; symbols: __init__, get_kv_cache_config, get_attn_backend

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_block_outer.py
@@ -16,7 +16,8 @@
-from vllm.models.nemotron_shortcut.nvidia.sdsa import backend
+from vllm.models.nemotron_shortcut.nvidia.sdsa import SdsaConfig, backend
+from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaIndexerCache
@@ -240,3 +241,13 @@ def test_mtp_indexer_cache_follows_its_own_kv_cache():
+def test_mtp_indexer_uses_aligned_block_size(default_vllm_config):
+    draft = CacheConfig(block_size=64, cache_dtype="bfloat16")
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py
@@ -72,7 +72,7 @@
-from vllm.v1.kv_cache_interface import is_quantized_kv_cache
+from vllm.v1.kv_cache_interface import KVCacheLayerConfig, is_quantized_kv_cache
@@ -127,6 +127,14 @@ def __init__(
+    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
+        # The MTP cache config can predate the worker's hybrid block alignment.
+        layer_config = super().get_kv_cache_config(vllm_config)
```

### PR #76994 - [CI][Bugfix] Share the caller stream in SDSA DCP tests

- Link: https://github.com/vllm-project/vllm/pull/76994
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`; associated commits `05d151f055c0`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +6/-1, 21 patch lines available.

- `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` modified +6/-1 (7 lines); hunks: -85,14 +85,19 @@ def run(self, fn) -> list:; symbols: run, body

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py
@@ -85,14 +85,19 @@ def run(self, fn) -> list:
+        stream = torch.cuda.current_stream()
-                    with torch.inference_mode(), workspace.use_workspace_lane(rank):
+                    with (
+                        torch.cuda.stream(stream),
+                        torch.inference_mode(),
+                        workspace.use_workspace_lane(rank),
```

### PR #77095 - [2/3][Bugfix][Blackwell] Fix 256-col TMEM zero-base trap and missing tcgen05 wait_ld in CuTeDSL kernels

- Link: https://github.com/vllm-project/vllm/pull/77095
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py`; associated commits `0319509b0c8c`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +15/-15, 97 patch lines available.

- `vllm/models/nemotron_shortcut/nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py` modified +1/-0 (1 lines); hunks: -2044,6 +2044,7 @@ def kernel(; symbols: kernel

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py
@@ -2044,6 +2044,7 @@ def kernel(
+                    cute.arch.fence_view_async_tmem_load()
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
