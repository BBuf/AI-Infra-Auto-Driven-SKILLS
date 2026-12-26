# SGLang Unlimited-OCR / Unlimited-OCR v2 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47861](https://github.com/sgl-project/sglang/pull/47861), [#47921](https://github.com/sgl-project/sglang/pull/47921), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324), [#59225](https://github.com/sgl-project/sglang/pull/59225) |
| `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` | [#32123](https://github.com/sgl-project/sglang/pull/32123), [#35318](https://github.com/sgl-project/sglang/pull/35318), [#35920](https://github.com/sgl-project/sglang/pull/35920), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47861](https://github.com/sgl-project/sglang/pull/47861), [#47921](https://github.com/sgl-project/sglang/pull/47921), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/baidu/unlimited-ocr.jsx` | [#32123](https://github.com/sgl-project/sglang/pull/32123), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `python/sglang/cli/_commands/baidu--Unlimited-OCR-2.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/baidu--Unlimited-OCR.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/__init__.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47944](https://github.com/sgl-project/sglang/pull/47944), [#48366](https://github.com/sgl-project/sglang/pull/48366) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47944](https://github.com/sgl-project/sglang/pull/47944), [#48366](https://github.com/sgl-project/sglang/pull/48366) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/dash.metal` | [#47921](https://github.com/sgl-project/sglang/pull/47921) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/decode_meta.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/dispatch.py` | [#47921](https://github.com/sgl-project/sglang/pull/47921) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/metal.py` | [#47921](https://github.com/sgl-project/sglang/pull/47921) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/mps.py` | [#47921](https://github.com/sgl-project/sglang/pull/47921), [#54331](https://github.com/sgl-project/sglang/pull/54331) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/page2d_rope.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/kernels/ops/attention/unlimited_ocr_dash/route.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#48932](https://github.com/sgl-project/sglang/pull/48932), [#49300](https://github.com/sgl-project/sglang/pull/49300) |
| `python/sglang/srt/configs/unlimited_ocr.py` | [#29186](https://github.com/sgl-project/sglang/pull/29186), [#42725](https://github.com/sgl-project/sglang/pull/42725), [#47196](https://github.com/sgl-project/sglang/pull/47196), [#49189](https://github.com/sgl-project/sglang/pull/49189), [#53454](https://github.com/sgl-project/sglang/pull/53454), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/configs/unlimited_ocr_v2.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/srt/entrypoints/warmups/unlimited_ocr_v2.py` | [#48932](https://github.com/sgl-project/sglang/pull/48932) |
| `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47921](https://github.com/sgl-project/sglang/pull/47921), [#53249](https://github.com/sgl-project/sglang/pull/53249), [#55873](https://github.com/sgl-project/sglang/pull/55873) |
| `python/sglang/srt/models/unlimited_ocr.py` | [#29186](https://github.com/sgl-project/sglang/pull/29186), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#40357](https://github.com/sgl-project/sglang/pull/40357), [#44845](https://github.com/sgl-project/sglang/pull/44845), [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#48087](https://github.com/sgl-project/sglang/pull/48087), [#50804](https://github.com/sgl-project/sglang/pull/50804), [#57203](https://github.com/sgl-project/sglang/pull/57203), [#58844](https://github.com/sgl-project/sglang/pull/58844), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/models/unlimited_ocr_v2.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#47921](https://github.com/sgl-project/sglang/pull/47921), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#57203](https://github.com/sgl-project/sglang/pull/57203), [#58844](https://github.com/sgl-project/sglang/pull/58844) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/__init__.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` | [#47735](https://github.com/sgl-project/sglang/pull/47735), [#51667](https://github.com/sgl-project/sglang/pull/51667), [#57119](https://github.com/sgl-project/sglang/pull/57119), [#60049](https://github.com/sgl-project/sglang/pull/60049) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#48087](https://github.com/sgl-project/sglang/pull/48087), [#54331](https://github.com/sgl-project/sglang/pull/54331), [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#50576](https://github.com/sgl-project/sglang/pull/50576), [#53454](https://github.com/sgl-project/sglang/pull/53454), [#57401](https://github.com/sgl-project/sglang/pull/57401), [#58572](https://github.com/sgl-project/sglang/pull/58572), [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#47921](https://github.com/sgl-project/sglang/pull/47921), [#48087](https://github.com/sgl-project/sglang/pull/48087), [#54331](https://github.com/sgl-project/sglang/pull/54331), [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47735](https://github.com/sgl-project/sglang/pull/47735), [#51719](https://github.com/sgl-project/sglang/pull/51719), [#52035](https://github.com/sgl-project/sglang/pull/52035), [#52192](https://github.com/sgl-project/sglang/pull/52192), [#53649](https://github.com/sgl-project/sglang/pull/53649), [#53655](https://github.com/sgl-project/sglang/pull/53655), [#54508](https://github.com/sgl-project/sglang/pull/54508) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` | [#43901](https://github.com/sgl-project/sglang/pull/43901), [#43908](https://github.com/sgl-project/sglang/pull/43908), [#43910](https://github.com/sgl-project/sglang/pull/43910), [#44129](https://github.com/sgl-project/sglang/pull/44129), [#47120](https://github.com/sgl-project/sglang/pull/47120), [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#47921](https://github.com/sgl-project/sglang/pull/47921), [#49496](https://github.com/sgl-project/sglang/pull/49496), [#49623](https://github.com/sgl-project/sglang/pull/49623), [#49677](https://github.com/sgl-project/sglang/pull/49677), [#54065](https://github.com/sgl-project/sglang/pull/54065), ... (13 total) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#48010](https://github.com/sgl-project/sglang/pull/48010), [#48087](https://github.com/sgl-project/sglang/pull/48087), [#48491](https://github.com/sgl-project/sglang/pull/48491), [#51667](https://github.com/sgl-project/sglang/pull/51667), [#52035](https://github.com/sgl-project/sglang/pull/52035), [#54065](https://github.com/sgl-project/sglang/pull/54065), [#57119](https://github.com/sgl-project/sglang/pull/57119) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/document_split.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47735](https://github.com/sgl-project/sglang/pull/47735), [#50804](https://github.com/sgl-project/sglang/pull/50804), [#51719](https://github.com/sgl-project/sglang/pull/51719), [#52035](https://github.com/sgl-project/sglang/pull/52035), [#52185](https://github.com/sgl-project/sglang/pull/52185), [#52192](https://github.com/sgl-project/sglang/pull/52192), [#53649](https://github.com/sgl-project/sglang/pull/53649), [#53655](https://github.com/sgl-project/sglang/pull/53655) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/overlap_release.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/request_receiver.py` | [#47735](https://github.com/sgl-project/sglang/pull/47735) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/retained_window.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#54065](https://github.com/sgl-project/sglang/pull/54065) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` | [#43901](https://github.com/sgl-project/sglang/pull/43901), [#43907](https://github.com/sgl-project/sglang/pull/43907), [#43908](https://github.com/sgl-project/sglang/pull/43908), [#43910](https://github.com/sgl-project/sglang/pull/43910), [#47735](https://github.com/sgl-project/sglang/pull/47735), [#48491](https://github.com/sgl-project/sglang/pull/48491), [#49496](https://github.com/sgl-project/sglang/pull/49496), [#49623](https://github.com/sgl-project/sglang/pull/49623), [#52035](https://github.com/sgl-project/sglang/pull/52035), [#54065](https://github.com/sgl-project/sglang/pull/54065), [#54331](https://github.com/sgl-project/sglang/pull/54331), [#54508](https://github.com/sgl-project/sglang/pull/54508), ... (13 total) |
| `python/sglang/srt/models/unlimited_ocr_v2_support/window_params.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `python/sglang/srt/multimodal/processors/unlimited_ocr.py` | [#29186](https://github.com/sgl-project/sglang/pull/29186), [#35342](https://github.com/sgl-project/sglang/pull/35342), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#47120](https://github.com/sgl-project/sglang/pull/47120), [#47731](https://github.com/sgl-project/sglang/pull/47731) |
| `python/sglang/srt/multimodal/processors/unlimited_ocr_v2.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47731](https://github.com/sgl-project/sglang/pull/47731) |
| `python/sglang/test/kernels/unlimited_ocr_dash.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196) |
| `test/manual/kernels/attention/bench_unlimited_ocr_dash_mps.py` | [#47921](https://github.com/sgl-project/sglang/pull/47921) |
| `test/manual/models/test_unlimited_ocr_mixed_crops.py` | [#57203](https://github.com/sgl-project/sglang/pull/57203) |
| `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#48053](https://github.com/sgl-project/sglang/pull/48053), [#52132](https://github.com/sgl-project/sglang/pull/52132) |
| `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_attend.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#48053](https://github.com/sgl-project/sglang/pull/48053) |
| `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#48053](https://github.com/sgl-project/sglang/pull/48053), [#51524](https://github.com/sgl-project/sglang/pull/51524), [#53249](https://github.com/sgl-project/sglang/pull/53249) |
| `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py` | [#47921](https://github.com/sgl-project/sglang/pull/47921), [#50874](https://github.com/sgl-project/sglang/pull/50874) |
| `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#48053](https://github.com/sgl-project/sglang/pull/48053), [#51524](https://github.com/sgl-project/sglang/pull/51524), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` | [#47921](https://github.com/sgl-project/sglang/pull/47921), [#48932](https://github.com/sgl-project/sglang/pull/48932), [#50874](https://github.com/sgl-project/sglang/pull/50874) |
| `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#51523](https://github.com/sgl-project/sglang/pull/51523), [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py` | [#47921](https://github.com/sgl-project/sglang/pull/47921), [#50874](https://github.com/sgl-project/sglang/pull/50874), [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` | [#47120](https://github.com/sgl-project/sglang/pull/47120), [#47196](https://github.com/sgl-project/sglang/pull/47196), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#53957](https://github.com/sgl-project/sglang/pull/53957), [#53964](https://github.com/sgl-project/sglang/pull/53964), [#58844](https://github.com/sgl-project/sglang/pull/58844), [#60271](https://github.com/sgl-project/sglang/pull/60271), [#61346](https://github.com/sgl-project/sglang/pull/61346) |
| `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#48366](https://github.com/sgl-project/sglang/pull/48366), [#53957](https://github.com/sgl-project/sglang/pull/53957), [#53964](https://github.com/sgl-project/sglang/pull/53964), [#57401](https://github.com/sgl-project/sglang/pull/57401), [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `test/registered/vlm/test_unlimited_ocr_server.py` | [#29520](https://github.com/sgl-project/sglang/pull/29520), [#38238](https://github.com/sgl-project/sglang/pull/38238), [#44235](https://github.com/sgl-project/sglang/pull/44235), [#46481](https://github.com/sgl-project/sglang/pull/46481), [#48617](https://github.com/sgl-project/sglang/pull/48617), [#53957](https://github.com/sgl-project/sglang/pull/53957) |
| `test/registered/vlm/test_unlimited_ocr_v2_server.py` | [#47196](https://github.com/sgl-project/sglang/pull/47196), [#48053](https://github.com/sgl-project/sglang/pull/48053) |
| `test/registered/xpu/test_pure_swa_unlimited_ocr.py` | [#42725](https://github.com/sgl-project/sglang/pull/42725), [#50874](https://github.com/sgl-project/sglang/pull/50874) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 76
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 76
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-06-27 | [#29186](https://github.com/sgl-project/sglang/pull/29186) | merged | [New Model] Add Baidu Unlimited-OCR | `python/sglang/srt/configs/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr.py` |
| 2026-06-28 | [#29520](https://github.com/sgl-project/sglang/pull/29520) | merged | fix: fix prefill-aware SWA floor tracking | `test/registered/vlm/test_unlimited_ocr_server.py`, `python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/managers/schedule_batch.py` |
| 2026-08-03 | [#32123](https://github.com/sgl-project/sglang/pull/32123) | merged | [Docs] Rename docs_new/ to docs/ | `docs/src/snippets/configs/baidu/unlimited-ocr.jsx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`, `python/sglang/lang/api.py` |
| 2026-08-19 | [#35318](https://github.com/sgl-project/sglang/pull/35318) | merged | [Perf] PaddleOCR-VL: overlap page preprocessing, pack the ViT, enable prefill CUDA graph | `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`, `python/sglang/srt/models/paddleocr_vl.py`, `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` |
| 2026-08-21 | [#35920](https://github.com/sgl-project/sglang/pull/35920) | merged | [Docs] Add --prerelease=allow to cookbook uv install commands | `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` |
| 2026-08-27 | [#35342](https://github.com/sgl-project/sglang/pull/35342) | merged | [VLM] Route every multimodal processor through the worker pool's call site | `python/sglang/srt/multimodal/processors/unlimited_ocr.py` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr.py` |
| 2026-09-07 | [#38238](https://github.com/sgl-project/sglang/pull/38238) | merged | chore: update CI test est_time values | `test/registered/vlm/test_unlimited_ocr_server.py` |
| 2026-09-22 | [#40357](https://github.com/sgl-project/sglang/pull/40357) | merged | [MM] Keep scheduler padding in packed token arrays | `python/sglang/srt/models/unlimited_ocr.py` |
| 2026-10-14 | [#44235](https://github.com/sgl-project/sglang/pull/44235) | merged | [CI] vlm: Pin baidu/Unlimited-OCR revision in test_unlimited_ocr_server | `test/registered/vlm/test_unlimited_ocr_server.py` |
| 2026-10-17 | [#44845](https://github.com/sgl-project/sglang/pull/44845) | merged | [Refactor] multimodal: Replace padding strategies with helpers | `python/sglang/srt/models/unlimited_ocr.py` |
| 2026-10-26 | [#46481](https://github.com/sgl-project/sglang/pull/46481) | merged | [Chore] ci: Update test est_time values | `test/registered/vlm/test_unlimited_ocr_server.py` |
| 2026-10-30 | [#42725](https://github.com/sgl-project/sglang/pull/42725) | merged | [Fix] [Intel] attention: Allow page_size=1 on the Intel XPU backend | `python/sglang/srt/configs/unlimited_ocr.py`, `test/registered/xpu/test_pure_swa_unlimited_ocr.py` |
| 2026-11-01 | [#47196](https://github.com/sgl-project/sglang/pull/47196) | merged | [Feat] unlimited-ocr-v2: Add Unlimited-OCR v2 model support | `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` |
| 2026-11-02 | [#47735](https://github.com/sgl-project/sglang/pull/47735) | merged | [Refactor] unlimited-ocr: Reduce scheduler coupling | `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/request_receiver.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` |
| 2026-11-02 | [#43901](https://github.com/sgl-project/sglang/pull/43901) | merged | [Refactor] scheduler: List every request holder and check no request is in two | `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` |
| 2026-11-02 | [#47731](https://github.com/sgl-project/sglang/pull/47731) | merged | [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler | `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr_v2.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/nsa/__init__.py` |
| 2026-11-03 | [#43907](https://github.com/sgl-project/sglang/pull/43907) | merged | [Refactor] scheduler: Share one interface across request lists and abort through each list | `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` |
| 2026-11-03 | [#48087](https://github.com/sgl-project/sglang/pull/48087) | merged | [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch | `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` |
| 2026-11-03 | [#43908](https://github.com/sgl-project/sglang/pull/43908) | merged | [Refactor] scheduler: Hold wrapped requests in request lists and abort through each list | `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` |
| 2026-11-03 | [#43910](https://github.com/sgl-project/sglang/pull/43910) | merged | [Refactor] scheduler: Hold the waiting queue and the chunked slot in request lists | `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` |
| 2026-11-04 | [#47944](https://github.com/sgl-project/sglang/pull/47944) | merged | [Fix] attention: Migrate FLA Triton kernels off tl.make_block_ptr | `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` |
| 2026-11-04 | [#47120](https://github.com/sgl-project/sglang/pull/47120) | merged | [Fix] multimodal: Preserve strong identities across VLM caches | `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr.py`, `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` |
| 2026-11-04 | [#47861](https://github.com/sgl-project/sglang/pull/47861) | merged | [Doc] cookbook: add Unlimited-OCR-2 NVIDIA platform recipes | `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` |
| 2026-11-05 | [#48053](https://github.com/sgl-project/sglang/pull/48053) | merged | [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small | `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_attend.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` |
| 2026-11-05 | [#48491](https://github.com/sgl-project/sglang/pull/48491) | merged | [Refactor] scheduler: Release every PD disaggregation exit through RequestRetirer | `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` |
| 2026-11-05 | [#48617](https://github.com/sgl-project/sglang/pull/48617) | merged | [CI] runners: Move base-b H100 tests to 1-gpu-small, extra-a, or nightly | `test/registered/vlm/test_unlimited_ocr_server.py` |
| 2026-11-06 | [#48366](https://github.com/sgl-project/sglang/pull/48366) | merged | [Refactor] kernels/diffusion/tests: Prune new dead code and make silently skipped tests run | `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`, `python/sglang/kernels/ops/moe/gluon_moe_gfx950/common.py`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/unlimited_ocr_v2.py` |
| 2026-11-09 | [#48010](https://github.com/sgl-project/sglang/pull/48010) | merged | [Refactor] mem_cache: Give unified request rows one lifecycle state and one reset | `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` |
| 2026-11-10 | [#49300](https://github.com/sgl-project/sglang/pull/49300) | merged | [Refactor] mem_cache: Ask unified memory every capacity question as a demand | `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py` |
| 2026-11-10 | [#49496](https://github.com/sgl-project/sglang/pull/49496) | merged | [Refactor] scheduler: Move a request between owner lists in one call | `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` |
| 2026-11-10 | [#49623](https://github.com/sgl-project/sglang/pull/49623) | merged | [Refactor] scheduler: Each request records the list that holds it | `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` |
| 2026-11-11 | [#49677](https://github.com/sgl-project/sglang/pull/49677) | merged | [Refactor] scheduler: Edit request lists only through move and the retirer | `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` |
| 2026-11-11 | [#47921](https://github.com/sgl-project/sglang/pull/47921) | merged | [Feat] [Apple] mps: Serve Unlimited-OCR v2 BF16 on the Torch MPS runtime | `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py`, `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx`, `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` |
| 2026-11-13 | [#49189](https://github.com/sgl-project/sglang/pull/49189) | merged | [Refactor] cleanup: Prune dead code and env vars, fix silent failures found by the code-cleanup skill | `python/sglang/srt/configs/unlimited_ocr.py` |
| 2026-11-16 | [#50576](https://github.com/sgl-project/sglang/pull/50576) | merged | [Fix] usage: Report reasoning_tokens as 0 when the model does not think | `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`, `test/registered/unit/entrypoints/openai/test_serving_chat.py` |
| 2026-11-17 | [#50874](https://github.com/sgl-project/sglang/pull/50874) | merged | [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check | `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py`, `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/baidu--Unlimited-OCR-2.json`, `python/sglang/cli/_commands/baidu--Unlimited-OCR.json` |
| 2026-11-20 | [#51719](https://github.com/sgl-project/sglang/pull/51719) | merged | [Refactor] sampling: Add an algorithm-neutral watermark interface and move Gumbel behind it | `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` |
| 2026-11-21 | [#52035](https://github.com/sgl-project/sglang/pull/52035) | merged | [Feat] sampling: Count penalty history right after sampling in a per-request pool | `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` |
| 2026-11-22 | [#52185](https://github.com/sgl-project/sglang/pull/52185) | merged | [Refactor] sampling: Run sampling-stage adjustments through one ordered pipeline | `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` |
| 2026-11-22 | [#52192](https://github.com/sgl-project/sglang/pull/52192) | merged | [Refactor] sampling: Apply the grammar mask as a pipeline stage | `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` |
| 2026-11-23 | [#51523](https://github.com/sgl-project/sglang/pull/51523) | merged | [CI] [AMD] ci: Run 73 more CUDA per-PR tests on AMD in their CUDA tiers | `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py` |
| 2026-11-24 | [#52132](https://github.com/sgl-project/sglang/pull/52132) | merged | [CI] jit: Nightly JIT kernel benchmark baseline and per-PR regression report | `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py`, `python/sglang/kernels/jit/benchmark/marker/harness.py` |
| 2026-11-25 | [#50804](https://github.com/sgl-project/sglang/pull/50804) | merged | [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4) | `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` |
| 2026-11-26 | [#53249](https://github.com/sgl-project/sglang/pull/53249) | merged | [Refactor] mem_cache: Own the req_to_token row width on the pool as row_width | `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` |
| 2026-11-27 | [#51524](https://github.com/sgl-project/sglang/pull/51524) | merged | [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does | `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` |
| 2026-11-28 | [#53454](https://github.com/sgl-project/sglang/pull/53454) | merged | [Fix] scheduler: Apply one request length policy across the scheduler, the tokenizer manager, and the Rust frontend | `python/sglang/srt/configs/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` |
| 2026-11-28 | [#48932](https://github.com/sgl-project/sglang/pull/48932) | merged | [Feat] [Apple] mps: Size the Unlimited-OCR v2 KV pool in document windows and add an opt-in warmup | `python/sglang/srt/entrypoints/warmups/unlimited_ocr_v2.py`, `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py`, `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` |
| 2026-11-30 | [#53649](https://github.com/sgl-project/sglang/pull/53649) | merged | [Refactor] sampling: Store the sampler param facts once in `SamplingFacts` | `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` |
| 2026-11-30 | [#53655](https://github.com/sgl-project/sglang/pull/53655) | merged | [Refactor] sampling: Store the stage facts in `SamplingFacts` and delete `VerifyRoute` | `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` |
| 2026-11-30 | [#53964](https://github.com/sgl-project/sglang/pull/53964) | merged | [Test] unit: Trim the per-commit CPU unit suite to high-signal tests | `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`, `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` |
| 2026-11-30 | [#54065](https://github.com/sgl-project/sglang/pull/54065) | merged | [Refactor] scheduler: Move Req into managers/req.py | `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` |
| 2026-12-03 | [#54508](https://github.com/sgl-project/sglang/pull/54508) | merged | [Refactor] scheduler: Replace the enable_overlap switch with the facts its readers need | `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` |
| 2026-12-03 | [#54331](https://github.com/sgl-project/sglang/pull/54331) | merged | [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change | `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` |
| 2026-12-03 | [#54834](https://github.com/sgl-project/sglang/pull/54834) | merged | [Refactor] scheduler: Sample non-speculative overlap steps behind the sampling barrier | `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`, `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`, `test/registered/vlm/test_unlimited_ocr_server.py` |
| 2026-12-07 | [#55873](https://github.com/sgl-project/sglang/pull/55873) | merged | [Refactor] layers: Move code that layers import out of model modules | `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` |
| 2026-12-10 | [#51667](https://github.com/sgl-project/sglang/pull/51667) | merged | [Refactor] scheduler: Split SchedulePolicy into per-policy rankers and SchedulePlanner | `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py`, `python/sglang/srt/managers/scheduler_components/prefill_admission.py` |
| 2026-12-13 | [#57401](https://github.com/sgl-project/sglang/pull/57401) | merged | [Fix] deps: Replace orjson with meteorjson to avoid its unpatched RCE | `python/sglang/srt/entrypoints/openai/serving_chat.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`, `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` |
| 2026-12-13 | [#54831](https://github.com/sgl-project/sglang/pull/54831) | merged | [Doc] cookbook: Reorganize sidebar and add interactive model directory | `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` |
| 2026-12-16 | [#57119](https://github.com/sgl-project/sglang/pull/57119) | merged | [Feat] scheduler: Skip the unfinished chunked prefill for a pass while other requests are admitted | `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/managers/scheduler_components/prefill_admission.py` |
| 2026-12-18 | [#59225](https://github.com/sgl-project/sglang/pull/59225) | merged | [Doc] docs: Polish site-wide layout, accessibility, icons, and configs | `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx`, `docs/src/snippets/configs/baidu/unlimited-ocr.jsx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` |
| 2026-12-19 | [#44129](https://github.com/sgl-project/sglang/pull/44129) | merged | [Fix] mm: encode a multimodal item once per request in chunked prefill | `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/configs/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` |
| 2026-12-21 | [#57203](https://github.com/sgl-project/sglang/pull/57203) | merged | [Fix] unlimited_ocr: handle batched image requests with different crop counts | `test/manual/models/test_unlimited_ocr_mixed_crops.py`, `python/sglang/srt/models/unlimited_ocr_v2.py`, `python/sglang/srt/models/unlimited_ocr.py` |
| 2026-12-22 | [#60049](https://github.com/sgl-project/sglang/pull/60049) | merged | [Refactor] scheduler: Scope provisional prefix matches to prefill admission | `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py`, `python/sglang/srt/managers/scheduler_components/prefill_admission.py`, `test/registered/unit/managers/test_scheduler_held_row_admission.py` |
| 2026-12-24 | [#58572](https://github.com/sgl-project/sglang/pull/58572) | merged | [Feat] mm: Bound the /dev/shm bytes in-flight multimodal features hold | `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` |
| 2026-12-24 | [#60271](https://github.com/sgl-project/sglang/pull/60271) | merged | [Refactor] env: Remove redundant runtime switches and unused private arguments | `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` |
| 2026-12-25 | [#61346](https://github.com/sgl-project/sglang/pull/61346) | merged | [CI] test: Trim anti-pattern and niche-hardware CPU unit tests | `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` |
| 2026-12-25 | [#58844](https://github.com/sgl-project/sglang/pull/58844) | merged | [Refactor] multimodal: Share vision and weight loading across DeepSeek-OCR and Unlimited-OCR | `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2.py`, `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` |

## 逐 PR diff 审计卡

### PR #29186 - [New Model] Add Baidu Unlimited-OCR

- 链接: https://github.com/sgl-project/sglang/pull/29186
- 状态/时间: merged / 2026-06-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr.py`；关联提交 `158960311468`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+2238/-26，可读 patch 2655 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/unlimited_ocr.py` added +629/-0 (629 lines); hunks: -0,0 +1,629; symbols: dynamic_preprocess, UnlimitedOCRHFProcessor, __init__, format_messages_v2，涉及 `dynamic_preprocess, UnlimitedOCRHFProcessor, __init__`；`python/sglang/srt/models/unlimited_ocr.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: UnlimitedOCRForCausalLM, __init__, get_attention_sliding_window_size, is_prefill_aware_swa，涉及 `UnlimitedOCRForCausalLM, __init__, get_attention_sliding_window_size`；`python/sglang/srt/multimodal/processors/unlimited_ocr.py` added +119/-0 (119 lines); hunks: -0,0 +1,119; symbols: _resolve_mode, UnlimitedOCRProcessor, __init__, _mix_config_into_hash，涉及 `_resolve_mode, UnlimitedOCRProcessor, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/unlimited_ocr.py` added +629/-0 (629 lines); hunks: -0,0 +1,629; symbols: dynamic_preprocess, UnlimitedOCRHFProcessor, __init__, format_messages_v2
  - `python/sglang/srt/models/unlimited_ocr.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: UnlimitedOCRForCausalLM, __init__, get_attention_sliding_window_size, is_prefill_aware_swa
  - `python/sglang/srt/multimodal/processors/unlimited_ocr.py` added +119/-0 (119 lines); hunks: -0,0 +1,119; symbols: _resolve_mode, UnlimitedOCRProcessor, __init__, _mix_config_into_hash
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/unlimited_ocr.py
@@ -0,0 +1,629 @@
+"""Standalone UNLIMITED-OCR configuration and HF processor."""
+import math
+from typing import Any, Dict, List, Tuple
+import torch
+from PIL import Image, ImageOps
+from transformers import (
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -0,0 +1,438 @@
+"""Standalone UNLIMITED-OCR model (SAM + CLIP vision encoders, Deepseek backbone)."""
+import logging
+from typing import Iterable, List, Optional, Set, Tuple, TypeAlias, Union
+import torch
+from torch import Tensor, nn
+from sglang.srt.configs.unlimited_ocr import UnlimitedVLConfig
diff -- python/sglang/srt/multimodal/processors/unlimited_ocr.py
@@ -0,0 +1,119 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/unlimited_ocr.py` added +629/-0; `python/sglang/srt/models/unlimited_ocr.py` added +438/-0; `python/sglang/srt/multimodal/processors/unlimited_ocr.py` added +119/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29520 - fix: fix prefill-aware SWA floor tracking

- 链接: https://github.com/sgl-project/sglang/pull/29520
- 状态/时间: merged / 2026-06-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/vlm/test_unlimited_ocr_server.py`；关联提交 `643e1cc7790b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+96/-111，可读 patch 250 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/vlm/test_unlimited_ocr_server.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: TestUnlimitedOCRServer, _font, _make_ocr_image_url, test_single_image_chat_completion，涉及 `TestUnlimitedOCRServer, _font, _make_ocr_image_url`；`python/sglang/srt/managers/scheduler.py` modified +4/-3 (7 lines); hunks: -2626,8 +2626,9 @@ def get_next_batch_to_run(self) -> Optional[ScheduleBatch]:; -2974,7 +2975,7 @@ def _get_new_batch_prefill_raw(; symbols: get_next_batch_to_run, _get_new_batch_prefill_raw，涉及 `get_next_batch_to_run, _get_new_batch_prefill_raw`；`python/sglang/srt/managers/schedule_batch.py` modified +2/-2 (4 lines); hunks: -723,8 +723,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `test/registered/vlm/test_unlimited_ocr_server.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: TestUnlimitedOCRServer, _font, _make_ocr_image_url, test_single_image_chat_completion
  - `python/sglang/srt/managers/scheduler.py` modified +4/-3 (7 lines); hunks: -2626,8 +2626,9 @@ def get_next_batch_to_run(self) -> Optional[ScheduleBatch]:; -2974,7 +2975,7 @@ def _get_new_batch_prefill_raw(; symbols: get_next_batch_to_run, _get_new_batch_prefill_raw
  - `python/sglang/srt/managers/schedule_batch.py` modified +2/-2 (4 lines); hunks: -723,8 +723,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- test/registered/vlm/test_unlimited_ocr_server.py
@@ -0,0 +1,88 @@
+import base64
+import io
+import unittest
+import openai
+from PIL import Image, ImageDraw, ImageFont
+from sglang.test.ci.ci_register import register_cuda_ci
diff -- python/sglang/srt/managers/scheduler.py
@@ -2626,8 +2626,9 @@ def get_next_batch_to_run(self) -> Optional[ScheduleBatch]:
-            # hybrid-SWA early-return) leaves fill_len == len(prefix_indices),
-            # so there is nothing new to cache and stashing would be a no-op.
+            # hybrid-SWA early-return) leaves extend_range.end ==
+            # len(prefix_indices), so there is nothing new to cache and
+            # stashing would be a no-op.
@@ -2974,7 +2975,7 @@ def _get_new_batch_prefill_raw(
diff -- python/sglang/srt/managers/schedule_batch.py
@@ -723,8 +723,8 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/vlm/test_unlimited_ocr_server.py` added +88/-0
  - runtime: `python/sglang/srt/managers/scheduler.py` modified +4/-3; `python/sglang/srt/managers/schedule_batch.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/vlm/test_unlimited_ocr_server.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #32123 - [Docs] Rename docs_new/ to docs/

- 链接: https://github.com/sgl-project/sglang/pull/32123
- 状态/时间: merged / 2026-08-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`, `docs/src/snippets/configs/baidu/unlimited-ocr.jsx`；关联提交 `b819d2fb5bbd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 491 个文件，+122/-102，可读 patch 741 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/baidu/unlimited-ocr.jsx` renamed +0/-0 (0 lines)；`docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` renamed +0/-0 (0 lines)；`python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen，涉及 `gen`；`python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/baidu/unlimited-ocr.jsx` renamed +0/-0 (0 lines)
  - `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` renamed +0/-0 (0 lines)
  - `python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen
  - `python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1 (2 lines); hunks: -31,7 +31,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/lang/api.py
@@ -97,7 +97,7 @@ def gen(
-    """Call the model to generate. See the meaning of the arguments in docs_new/docs/basic_usage/sampling_params.mdx"""
+    """Call the model to generate. See the meaning of the arguments in docs/docs/basic_usage/sampling_params.mdx"""
diff -- python/sglang/lang/ir.py
@@ -473,7 +473,7 @@ def __init__(
-        """Call the model to generate. See the meaning of the arguments in docs_new/docs/basic_usage/sampling_params.mdx"""
+        """Call the model to generate. See the meaning of the arguments in docs/docs/basic_usage/sampling_params.mdx"""
diff -- python/sglang/srt/disaggregation/ascend/transfer_engine.py
@@ -31,7 +31,7 @@ def __init__(
-                "Please install memfabric_hybrid, for details, see docs_new/docs/advanced_features/pd_disaggregation.mdx"
+                "Please install memfabric_hybrid, for details, see docs/docs/advanced_features/pd_disaggregation.mdx"
diff -- python/sglang/srt/sampling/sampling_params.py
@@ -46,7 +46,7 @@ class SamplingParams(msgspec.Struct, kw_only=True, array_like=True):
-    See docs_new/docs/basic_usage/sampling_params.mdx
+    See docs/docs/basic_usage/sampling_params.mdx
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/baidu/unlimited-ocr.jsx` renamed +0/-0; `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` renamed +0/-0
  - runtime: `python/sglang/lang/api.py` modified +1/-1; `python/sglang/lang/ir.py` modified +1/-1; `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1; `python/sglang/srt/sampling/sampling_params.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/lang/api.py`, `python/sglang/lang/ir.py`, `python/sglang/srt/disaggregation/ascend/transfer_engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35318 - [Perf] PaddleOCR-VL: overlap page preprocessing, pack the ViT, enable prefill CUDA graph

- 链接: https://github.com/sgl-project/sglang/pull/35318
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`；关联提交 `77fc5c128e17`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+1280/-267，可读 patch 1781 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6；`python/sglang/srt/models/paddleocr_vl.py` modified +229/-265 (494 lines); hunks: -13,14 +13,22; -43,8 +51,80; symbols: build_packed_2d_position_ids, merge_patch_neighbourhoods, Projector, __init__，涉及 `build_packed_2d_position_ids, merge_patch_neighbourhoods, Projector`；`python/sglang/srt/multimodal/processors/paddleocr_vlm.py` modified +15/-0 (15 lines); hunks: -20,6 +20,21; symbols: PaddleOCRVLImageProcessor, __init__，涉及 `PaddleOCRVLImageProcessor, __init__`；`python/sglang/srt/models/ernie4.py` modified +3/-0 (3 lines); hunks: -267,6 +267,9 @@ def __init__(; symbols: __init__, get_input_embeddings, forward，涉及 `__init__, get_input_embeddings, forward`。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
  - `python/sglang/srt/models/paddleocr_vl.py` modified +229/-265 (494 lines); hunks: -13,14 +13,22; -43,8 +51,80; symbols: build_packed_2d_position_ids, merge_patch_neighbourhoods, Projector, __init__
  - `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` modified +15/-0 (15 lines); hunks: -20,6 +20,21; symbols: PaddleOCRVLImageProcessor, __init__
  - `python/sglang/srt/models/ernie4.py` modified +3/-0 (3 lines); hunks: -267,6 +267,9 @@ def __init__(; symbols: __init__, get_input_embeddings, forward
  - `python/sglang/srt/configs/model_config.py` modified +1/-0 (1 lines); hunks: -1920,6 +1920,7 @@ def is_generation_model(model_architectures: List[str], is...; symbols: is_generation_model
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx
@@ -1,7 +1,6 @@
-tag: NEW
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -13,14 +13,22 @@
+"""PaddleOCR-VL: a NaViT-style SigLIP vision encoder on an ERNIE-4.5 backbone.
+The vision tower runs on a *packed* layout: every image of a (possibly
+cross-request) batch is concatenated into one ``[total_patches, dim]`` tensor and
+the per-image boundaries live on the host as ``grid_thws`` plus ``cu_seqlens``.
+Keeping the boundaries host-side is what lets the whole ViT forward run without a
+single device-to-host synchronization, and it lets the shape-independent
diff -- python/sglang/srt/multimodal/processors/paddleocr_vlm.py
@@ -20,6 +20,21 @@
+    # A document page is a far heavier preprocessing unit than a chat image:
+    # resize + normalize + patchify of a full-resolution scan costs tens of
+    # milliseconds, so a single worker caps request throughput at
+    # 1 / preprocess_time regardless of how much GPU is left idle. Overlap it
+    # across workers; the work itself is unchanged.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +0/-1
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +229/-265; `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` modified +15/-0; `python/sglang/srt/models/ernie4.py` modified +3/-0; `python/sglang/srt/configs/model_config.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/paddleocr_vl.py`, `python/sglang/srt/multimodal/processors/paddleocr_vlm.py`, `python/sglang/srt/models/ernie4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35920 - [Docs] Add --prerelease=allow to cookbook uv install commands

- 链接: https://github.com/sgl-project/sglang/pull/35920
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`；关联提交 `fe8f9d7457c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+36/-32，可读 patch 276 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +1/-1 (2 lines); hunks: -22,7 +22,7 @@ uv venv --python 3.12 && source .venv/bin/activate。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +1/-1 (2 lines); hunks: -22,7 +22,7 @@ uv venv --python 3.12 && source .venv/bin/activate
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx
@@ -22,7 +22,7 @@ uv venv --python 3.12 && source .venv/bin/activate
-uv pip install -e python
+uv pip install --prerelease=allow -e python
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35342 - [VLM] Route every multimodal processor through the worker pool's call site

- 链接: https://github.com/sgl-project/sglang/pull/35342
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/unlimited_ocr.py`；关联提交 `07570202f0f4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+130/-33，可读 patch 395 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -100,7 +100,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async，涉及 `process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -100,7 +100,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/unlimited_ocr.py
@@ -100,7 +100,7 @@ async def process_mm_data_async(
-        mm_items, input_ids, _ = self.process_and_combine_mm_data(
+        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- 链接: https://github.com/sgl-project/sglang/pull/37210
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr.py`；关联提交 `28262c20df6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1411 个文件，+7767/-8177，可读 patch 38144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -181,7 +181,7 @@ def _parse_and_validate_image_input(self, **kwargs: object):; -190,7 +190,7 @@ def _parse_and_validate_image_input(self, **kwargs: object):; symbols: _parse_and_validate_image_input，涉及 `_parse_and_validate_image_input`；`python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +1/-2 (3 lines); hunks: -37,8 +37,7 @@ def _resolve_mode(images_config, num_images: int = 1) -> dict:; symbols: _resolve_mode，涉及 `_resolve_mode`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -181,7 +181,7 @@ def _parse_and_validate_image_input(self, **kwargs: object):; -190,7 +190,7 @@ def _parse_and_validate_image_input(self, **kwargs: object):; symbols: _parse_and_validate_image_input
  - `python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +1/-2 (3 lines); hunks: -37,8 +37,7 @@ def _resolve_mode(images_config, num_images: int = 1) -> dict:; symbols: _resolve_mode
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -181,7 +181,7 @@ def _parse_and_validate_image_input(self, **kwargs: object):
-                    "Incorrect type of pixel values. " f"Got type: {type(pixel_values)}"
+                    f"Incorrect type of pixel values. Got type: {type(pixel_values)}"
@@ -190,7 +190,7 @@ def _parse_and_validate_image_input(self, **kwargs: object):
-                    "Incorrect type of image crop. " f"Got type: {type(images_crop)}"
+                    f"Incorrect type of image crop. Got type: {type(images_crop)}"
diff -- python/sglang/srt/multimodal/processors/unlimited_ocr.py
@@ -37,8 +37,7 @@ def _resolve_mode(images_config, num_images: int = 1) -> dict:
-            f"Unknown image_mode '{mode}'. "
-            f"Supported: {', '.join(_IMAGE_MODE_PRESETS)}"
+            f"Unknown image_mode '{mode}'. Supported: {', '.join(_IMAGE_MODE_PRESETS)}"
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr.py` modified +2/-2; `python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38238 - chore: update CI test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/38238
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/vlm/test_unlimited_ocr_server.py`；关联提交 `6252993afe07`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1016 个文件，+1051/-1051，可读 patch 9214 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: TestUnlimitedOCRServer，涉及 `TestUnlimitedOCRServer`。
- 代码 diff 细节:
  - `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: TestUnlimitedOCRServer
- 关键代码摘录:

```diff
diff -- test/registered/vlm/test_unlimited_ocr_server.py
@@ -8,7 +8,7 @@
-register_cuda_ci(est_time=240, stage="base-b", runner_config="1-gpu-large")
+register_cuda_ci(est_time=63, stage="base-b", runner_config="1-gpu-large")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/vlm/test_unlimited_ocr_server.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40357 - [MM] Keep scheduler padding in packed token arrays

- 链接: https://github.com/sgl-project/sglang/pull/40357
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr.py`；关联提交 `b77833c50462`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 64 个文件，+376/-110，可读 patch 1458 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr.py` modified +2/-1 (3 lines); hunks: -1,6 +1,7; -311,7 +312,7 @@ def get_input_embeddings(; symbols: get_input_embeddings, pad_input_ids，涉及 `get_input_embeddings, pad_input_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr.py` modified +2/-1 (3 lines); hunks: -1,6 +1,7; -311,7 +312,7 @@ def get_input_embeddings(; symbols: get_input_embeddings, pad_input_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -1,6 +1,7 @@
+from array import array
@@ -311,7 +312,7 @@ def get_input_embeddings(
-    def pad_input_ids(self, input_ids: List[int], mm_inputs: MultimodalInputs):
+    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44235 - [CI] vlm: Pin baidu/Unlimited-OCR revision in test_unlimited_ocr_server

- 链接: https://github.com/sgl-project/sglang/pull/44235
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/vlm/test_unlimited_ocr_server.py`；关联提交 `3b72b70ef4af`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/vlm/test_unlimited_ocr_server.py` modified +2/-0 (2 lines); hunks: -15,6 +15,8 @@ class TestUnlimitedOCRServer(TestOpenAIMLLMServerBase):; symbols: TestUnlimitedOCRServer，涉及 `TestUnlimitedOCRServer`。
- 代码 diff 细节:
  - `test/registered/vlm/test_unlimited_ocr_server.py` modified +2/-0 (2 lines); hunks: -15,6 +15,8 @@ class TestUnlimitedOCRServer(TestOpenAIMLLMServerBase):; symbols: TestUnlimitedOCRServer
- 关键代码摘录:

```diff
diff -- test/registered/vlm/test_unlimited_ocr_server.py
@@ -15,6 +15,8 @@ class TestUnlimitedOCRServer(TestOpenAIMLLMServerBase):
+        # Pin the revision before the 2026-10-14 HF update renamed model_type.
+        "--revision=07dea832e22aefee32ad281d4b80551282e1c168",
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/vlm/test_unlimited_ocr_server.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/vlm/test_unlimited_ocr_server.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44845 - [Refactor] multimodal: Replace padding strategies with helpers

- 链接: https://github.com/sgl-project/sglang/pull/44845
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr.py`；关联提交 `e01dfd3cbc53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 60 个文件，+424/-280，可读 patch 1714 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr.py` modified +2/-3 (5 lines); hunks: -10,8 +10,8; -314,8 +314,7 @@ def get_input_embeddings(; symbols: get_input_embeddings, pad_input_ids, get_image_feature，涉及 `get_input_embeddings, pad_input_ids, get_image_feature`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr.py` modified +2/-3 (5 lines); hunks: -10,8 +10,8; -314,8 +314,7 @@ def get_input_embeddings(; symbols: get_input_embeddings, pad_input_ids, get_image_feature
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -10,8 +10,8 @@
-    MultiModalityDataPaddingPatternMultimodalTokens,
+    pad_mm_tokens,
@@ -314,8 +314,7 @@ def get_input_embeddings(
-        pattern = MultiModalityDataPaddingPatternMultimodalTokens()
-        return pattern.pad_input_tokens(input_ids, mm_inputs)
+        return pad_mm_tokens(input_ids, mm_inputs)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46481 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/46481
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/vlm/test_unlimited_ocr_server.py`；关联提交 `fb40bdcff3b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1142 个文件，+1170/-1170，可读 patch 10330 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: TestUnlimitedOCRServer，涉及 `TestUnlimitedOCRServer`。
- 代码 diff 细节:
  - `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: TestUnlimitedOCRServer
- 关键代码摘录:

```diff
diff -- test/registered/vlm/test_unlimited_ocr_server.py
@@ -8,7 +8,7 @@
-register_cuda_ci(est_time=63, stage="base-b", runner_config="1-gpu-large")
+register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/vlm/test_unlimited_ocr_server.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42725 - [Fix] [Intel] attention: Allow page_size=1 on the Intel XPU backend

- 链接: https://github.com/sgl-project/sglang/pull/42725
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/unlimited_ocr.py`, `test/registered/xpu/test_pure_swa_unlimited_ocr.py`；关联提交 `6162b071994f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+278/-13，可读 patch 394 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/unlimited_ocr.py` modified +20/-7 (27 lines); hunks: -1,7 +1,7; -593,7 +593,6 @@ class UnlimitedVLConfig(PretrainedConfig):; symbols: UnlimitedVLConfig, __init__, UnlimitedOCRConfig，涉及 `UnlimitedVLConfig, __init__, UnlimitedOCRConfig`；`test/registered/xpu/test_pure_swa_unlimited_ocr.py` added +149/-0 (149 lines); hunks: -0,0 +1,149; symbols: _font, _dense_page_url, TestUnlimitedOCRPageSize1, setUpClass，涉及 `_font, _dense_page_url, TestUnlimitedOCRPageSize1`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/unlimited_ocr.py` modified +20/-7 (27 lines); hunks: -1,7 +1,7; -593,7 +593,6 @@ class UnlimitedVLConfig(PretrainedConfig):; symbols: UnlimitedVLConfig, __init__, UnlimitedOCRConfig
  - `test/registered/xpu/test_pure_swa_unlimited_ocr.py` added +149/-0 (149 lines); hunks: -0,0 +1,149; symbols: _font, _dense_page_url, TestUnlimitedOCRPageSize1, setUpClass
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/unlimited_ocr.py
@@ -1,7 +1,7 @@
-from typing import Any, Dict, List, Tuple
+from typing import Dict, List, Tuple
@@ -593,7 +593,6 @@ class UnlimitedVLConfig(PretrainedConfig):
-    customized_processor_type: type[Any] = UnlimitedOCRHFProcessor
@@ -621,9 +620,23 @@ def __init__(
-AutoProcessor.register(UnlimitedVLConfig, UnlimitedOCRHFProcessor)
diff -- test/registered/xpu/test_pure_swa_unlimited_ocr.py
@@ -0,0 +1,149 @@
+"""
+python3 -m unittest test_unlimited_ocr.py
+"""
+import base64
+import io
+import unittest
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/unlimited_ocr.py` modified +20/-7
  - tests: `test/registered/xpu/test_pure_swa_unlimited_ocr.py` added +149/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/xpu/test_pure_swa_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47196 - [Feat] unlimited-ocr-v2: Add Unlimited-OCR v2 model support

- 链接: https://github.com/sgl-project/sglang/pull/47196
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/__init__.py`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` 等 36 个文件；关联提交 `1457851e7ed5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 122 个文件，+20929/-200，可读 patch 22966 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` added +1687/-0 (1687 lines); hunks: -0,0 +1,1687; symbols: _uses_static_width, UnlimitedOCRV2Metadata, __init__, UnlimitedOCRV2AttnBackend，涉及 `_uses_static_width, UnlimitedOCRV2Metadata, __init__`；`python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` added +1531/-0 (1531 lines); hunks: -0,0 +1,1531; symbols: window_reused, is_image_token, PromptPages, parse_prompt，涉及 `window_reused, is_image_token, PromptPages`；`python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` added +1221/-0 (1221 lines); hunks: -0,0 +1,1221; symbols: _is_context_error_message, _is_doc_split_context_error, _PrefetchedStream, __init__，涉及 `_is_context_error_message, _is_doc_split_context_error, _PrefetchedStream`；`test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` added +1082/-0 (1082 lines); hunks: -0,0 +1,1082; symbols: _plan_batches, TestDocSplit, test_batches_overlap_by_one_page, test_batches_overlap_is_configurable，涉及 `_plan_batches, TestDocSplit, test_batches_overlap_by_one_page`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` added +1687/-0 (1687 lines); hunks: -0,0 +1,1687; symbols: _uses_static_width, UnlimitedOCRV2Metadata, __init__, UnlimitedOCRV2AttnBackend
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` added +1531/-0 (1531 lines); hunks: -0,0 +1,1531; symbols: window_reused, is_image_token, PromptPages, parse_prompt
  - `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` added +1221/-0 (1221 lines); hunks: -0,0 +1,1221; symbols: _is_context_error_message, _is_doc_split_context_error, _PrefetchedStream, __init__
  - `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` added +1082/-0 (1082 lines); hunks: -0,0 +1,1082; symbols: _plan_batches, TestDocSplit, test_batches_overlap_by_one_page, test_batches_overlap_is_configurable
  - `python/sglang/srt/models/unlimited_ocr_v2.py` added +651/-0 (651 lines); hunks: -0,0 +1,651; symbols: UnlimitedOCRV2Attention, __init__, forward, UnlimitedOCRV2DecoderLayer
- 关键代码摘录:

```diff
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
+"""
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/chat.py
@@ -0,0 +1,1221 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` added +1687/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` added +1531/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` added +1221/-0; `python/sglang/srt/models/unlimited_ocr_v2.py` added +651/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` added +565/-0; `python/sglang/srt/layers/attention/unlimited_dash_ops/page2d_rope.py` added +374/-0
  - tests: `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` added +1082/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47735 - [Refactor] unlimited-ocr: Reduce scheduler coupling

- 链接: https://github.com/sgl-project/sglang/pull/47735
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/request_receiver.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `d644cfbe3589`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+457/-316，可读 patch 1605 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` renamed +59/-45 (104 lines); hunks: -1,14 +1,14; -18,14 +18,19; symbols: _v2_backend, UocrDocHooks, UocrSchedulerRuntime, __init__，涉及 `_v2_backend, UocrDocHooks, UocrSchedulerRuntime`；`python/sglang/srt/models/unlimited_ocr_v2_support/request_receiver.py` added +80/-0 (80 lines); hunks: -0,0 +1,80; symbols: UocrRequestReceiver, recv_limit_reached, _recv_requests, has_pending，涉及 `UocrRequestReceiver, recv_limit_reached, _recv_requests`；`python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` added +24/-0 (24 lines); hunks: -0,0 +1,24; symbols: UocrPrefillAdder, release_request_slot, should_defer, batch_is_full_after_rejection，涉及 `UocrPrefillAdder, release_request_slot, should_defer`；`python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1 (2 lines); hunks: -86,7 +86,7 @@ def materialize_eager(self, forward_batch: ForwardBatch) -> None:; symbols: materialize_eager, graph_published，涉及 `materialize_eager, graph_published`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` renamed +59/-45 (104 lines); hunks: -1,14 +1,14; -18,14 +18,19; symbols: _v2_backend, UocrDocHooks, UocrSchedulerRuntime, __init__
  - `python/sglang/srt/models/unlimited_ocr_v2_support/request_receiver.py` added +80/-0 (80 lines); hunks: -0,0 +1,80; symbols: UocrRequestReceiver, recv_limit_reached, _recv_requests, has_pending
  - `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` added +24/-0 (24 lines); hunks: -0,0 +1,24; symbols: UocrPrefillAdder, release_request_slot, should_defer, batch_is_full_after_rejection
  - `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1 (2 lines); hunks: -86,7 +86,7 @@ def materialize_eager(self, forward_batch: ForwardBatch) -> None:; symbols: materialize_eager, graph_published
  - `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1 (2 lines); hunks: -70,7 +70,7 @@ def before_forward(; symbols: before_forward, recorded_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -1,14 +1,14 @@
-"""Scheduler hooks for Unlimited-OCR v2 split-document windows and decode graph I/O.
-The scheduler builds ``UocrDocHooks`` only for Unlimited-OCR v2 and guards every
-call site with a ``None`` check, so other models never enter the document modules.
-"""
+"""Unlimited-OCR v2 scheduler resources and document-window lifecycle"""
+from sglang.srt.managers.overlap_utils import resolve_forward_inputs
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/request_receiver.py
@@ -0,0 +1,80 @@
+"""bounded host preparation for Unlimited-OCR v2 requests"""
+from __future__ import annotations
+from dataclasses import dataclass
+from typing import Callable, List, Optional
+from sglang.srt.managers.io_struct import AbortReq
+from sglang.srt.managers.mm_utils import has_shm_features
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/admission.py
@@ -0,0 +1,24 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` renamed +59/-45; `python/sglang/srt/models/unlimited_ocr_v2_support/request_receiver.py` added +80/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` added +24/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1; `python/sglang/srt/managers/scheduler_components/request_receiver.py` modified +12/-52
  - tests: `test/registered/unit/managers/test_scheduler_held_row_admission.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/managers/test_scheduler_held_row_admission.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43901 - [Refactor] scheduler: List every request holder and check no request is in two

- 链接: https://github.com/sgl-project/sglang/pull/43901
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `960e30769e8a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+131/-23，可读 patch 341 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-1 (5 lines); hunks: -3,7 +3,7; -102,6 +102,9 @@ def take_released(self) -> List[Req]:; symbols: take_released, request_lists, on_req_dropped，涉及 `take_released, request_lists, on_req_dropped`；`python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +4/-0 (4 lines); hunks: -266,6 +266,10 @@ def held_count(self) -> int:; symbols: held_count, held_reqs, release_early，涉及 `held_count, held_reqs, release_early`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-1 (5 lines); hunks: -3,7 +3,7; -102,6 +102,9 @@ def take_released(self) -> List[Req]:; symbols: take_released, request_lists, on_req_dropped
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +4/-0 (4 lines); hunks: -266,6 +266,10 @@ def held_count(self) -> int:; symbols: held_count, held_reqs, release_early
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -3,7 +3,7 @@
-from typing import TYPE_CHECKING, Callable, List, Optional
+from typing import TYPE_CHECKING, Callable, Dict, List, Optional
@@ -102,6 +102,9 @@ def take_released(self) -> List[Req]:
+    def request_lists(self) -> Dict[str, List[Req]]:
+        return {"uocr_parked": self._prefetch.held_reqs()}
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -266,6 +266,10 @@ def held_count(self) -> int:
+    def held_reqs(self) -> List[Req]:
+        """Follow-up windows held off the waiting queue, parked then released."""
+        return [*self._parked.values(), *self._released]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- 链接: https://github.com/sgl-project/sglang/pull/47731
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` 等 8 个文件；关联提交 `efdcb420c75e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 597 个文件，+1964/-2096，可读 patch 9318 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +2/-4 (6 lines); hunks: -17,10 +17,8；`python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +2/-4 (6 lines); hunks: -117,10 +117,8 @@ def iter_crop_sources(requests) -> list[torch.Tensor]:; symbols: iter_crop_sources，涉及 `iter_crop_sources`；`python/sglang/srt/multimodal/processors/unlimited_ocr_v2.py` modified +1/-4 (5 lines); hunks: -6,10 +6,7；`python/sglang/srt/models/unlimited_ocr.py` modified +2/-1 (3 lines); hunks: -13,7 +13,8。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +2/-4 (6 lines); hunks: -17,10 +17,8
  - `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +2/-4 (6 lines); hunks: -117,10 +117,8 @@ def iter_crop_sources(requests) -> list[torch.Tensor]:; symbols: iter_crop_sources
  - `python/sglang/srt/multimodal/processors/unlimited_ocr_v2.py` modified +1/-4 (5 lines); hunks: -6,10 +6,7
  - `python/sglang/srt/models/unlimited_ocr.py` modified +2/-1 (3 lines); hunks: -13,7 +13,8
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +2/-1 (3 lines); hunks: -29,7 +29,8
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py
@@ -17,10 +17,8 @@
-from sglang.srt.managers.schedule_batch import (
-    MultimodalInputs,
-    MultimodalProcessorOutput,
-)
+from sglang.srt.managers.req_types import MultimodalProcessorOutput
+from sglang.srt.managers.schedule_batch import MultimodalInputs
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py
@@ -117,10 +117,8 @@ def iter_crop_sources(requests) -> list[torch.Tensor]:
-    from sglang.srt.managers.schedule_batch import (
-        MultimodalInputs,
-        MultimodalProcessorOutput,
-    )
+    from sglang.srt.managers.req_types import MultimodalProcessorOutput
+    from sglang.srt.managers.schedule_batch import MultimodalInputs
diff -- python/sglang/srt/multimodal/processors/unlimited_ocr_v2.py
@@ -6,10 +6,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +2/-4; `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +2/-4; `python/sglang/srt/multimodal/processors/unlimited_ocr_v2.py` modified +1/-4; `python/sglang/srt/models/unlimited_ocr.py` modified +2/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +2/-1; `python/sglang/srt/models/unlimited_ocr_v2.py` modified +1/-1
  - tests: `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- 链接: https://github.com/sgl-project/sglang/pull/47990
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`；关联提交 `5bffd7427425`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 648 个文件，+1559/-3192，可读 patch 13111 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-1 (2 lines); hunks: -4,13 +4,13；`python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19；`python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0；`python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0。
- 代码 diff 细节:
  - `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-1 (2 lines); hunks: -4,13 +4,13
  - `python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19
  - `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0
  - `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0
  - `python/sglang/srt/layers/attention/nsa/nsa_backend_mtp_precompute.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py
@@ -4,13 +4,13 @@
+from transformers.models.vitdet.modeling_vitdet import get_rel_pos
-    get_rel_pos,
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -91,7 +91,11 @@
-from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
+from sglang.srt.layers.linear import (
+    ColumnParallelLinear,
+    ReplicatedLinear,
+    RowParallelLinear,
+)
diff -- python/sglang/srt/layers/attention/nsa/__init__.py
@@ -1,11 +0,0 @@
-# [Deprecated] attention/nsa/ is a thin re-export shim for backward compatibility.
-# Use attention/dsa/ instead. This directory will be removed in a future release.
-import warnings
-warnings.warn(
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-1
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +14/-11; `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11; `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_backend_mtp_precompute.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/transform_index.py` removed +0/-10
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43907 - [Refactor] scheduler: Share one interface across request lists and abort through each list

- 链接: https://github.com/sgl-project/sglang/pull/43907
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `ed8d232c1a1b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 45 个文件，+822/-507，可读 patch 3284 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +3/-2 (5 lines); hunks: -6,6 +6,7; -102,8 +103,8 @@ def take_released(self) -> List[Req]:; symbols: take_released, request_lists, on_req_dropped，涉及 `take_released, request_lists, on_req_dropped`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +3/-2 (5 lines); hunks: -6,6 +6,7; -102,8 +103,8 @@ def take_released(self) -> List[Req]:; symbols: take_released, request_lists, on_req_dropped
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -6,6 +6,7 @@
+from sglang.srt.managers.scheduler_components.request_list import ListKind
@@ -102,8 +103,8 @@ def take_released(self) -> List[Req]:
-    def request_lists(self) -> Dict[str, List[Req]]:
-        return {"uocr_parked": self._prefetch.held_reqs()}
+    def request_lists(self) -> Dict[ListKind, List[Req]]:
+        return {ListKind.UOCR_PARKED: self._prefetch.held_reqs()}
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- 链接: https://github.com/sgl-project/sglang/pull/48087
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`；关联提交 `751fa99d7e9e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 134 个文件，+646/-672，可读 patch 2382 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +4/-2 (6 lines); hunks: -117,8 +117,10 @@ def iter_crop_sources(requests) -> list[torch.Tensor]:; symbols: iter_crop_sources，涉及 `iter_crop_sources`；`python/sglang/srt/models/unlimited_ocr.py` modified +1/-2 (3 lines); hunks: -13,8 +13,7；`python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +1/-2 (3 lines); hunks: -17,8 +17,7；`python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +1/-1 (2 lines); hunks: -1073,7 +1073,7 @@ def on_cache_finished_req(self, req: Req) -> bool:; symbols: on_cache_finished_req, _retain_finished，涉及 `on_cache_finished_req, _retain_finished`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +4/-2 (6 lines); hunks: -117,8 +117,10 @@ def iter_crop_sources(requests) -> list[torch.Tensor]:; symbols: iter_crop_sources
  - `python/sglang/srt/models/unlimited_ocr.py` modified +1/-2 (3 lines); hunks: -13,8 +13,7
  - `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +1/-2 (3 lines); hunks: -17,8 +17,7
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +1/-1 (2 lines); hunks: -1073,7 +1073,7 @@ def on_cache_finished_req(self, req: Req) -> bool:; symbols: on_cache_finished_req, _retain_finished
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py
@@ -117,8 +117,10 @@ def iter_crop_sources(requests) -> list[torch.Tensor]:
-    from sglang.srt.managers.req_types import MultimodalProcessorOutput
-    from sglang.srt.managers.schedule_batch import MultimodalInputs
+    from sglang.srt.managers.req_types import (
+        MultimodalInputs,
+        MultimodalProcessorOutput,
+    )
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -13,8 +13,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py
@@ -17,8 +17,7 @@
-from sglang.srt.managers.req_types import MultimodalProcessorOutput
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalInputs, MultimodalProcessorOutput
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +4/-2; `python/sglang/srt/models/unlimited_ocr.py` modified +1/-2; `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +1/-2; `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43908 - [Refactor] scheduler: Hold wrapped requests in request lists and abort through each list

- 链接: https://github.com/sgl-project/sglang/pull/43908
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `94aaad8e6596`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 32 个文件，+480/-313，可读 patch 2170 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +37/-28 (65 lines); hunks: -22,13 +22,20; -179,19 +186,25 @@ def __init__(; symbols: __init__, park, on_window_finished，涉及 `__init__, park, on_window_finished`；`python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +8/-7 (15 lines); hunks: -6,7 +6,10; -75,6 +78,7 @@ def __init__(; symbols: __init__, take_released, request_lists，涉及 `__init__, take_released, request_lists`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +37/-28 (65 lines); hunks: -22,13 +22,20; -179,19 +186,25 @@ def __init__(; symbols: __init__, park, on_window_finished
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +8/-7 (15 lines); hunks: -6,7 +6,10; -75,6 +78,7 @@ def __init__(; symbols: __init__, take_released, request_lists
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -22,13 +22,20 @@
+from sglang.srt.managers.scheduler_components.request_list import (
+    ListKind,
+    RequestList,
+    _RequestList,
+    move,
+)
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -6,7 +6,10 @@
-from sglang.srt.managers.scheduler_components.request_list import ListKind
+from sglang.srt.managers.scheduler_components.request_list import (
+    ListKind,
+    RequestList,
+)
@@ -75,6 +78,7 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +37/-28; `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +8/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43910 - [Refactor] scheduler: Hold the waiting queue and the chunked slot in request lists

- 链接: https://github.com/sgl-project/sglang/pull/43910
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `a4bef204c51e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 45 个文件，+408/-334，可读 patch 2201 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +6/-6 (12 lines); hunks: -23,9 +23,9; -196,13 +196,13 @@ def __init__(; symbols: __init__, take_released, request_lists, _abort，涉及 `__init__, take_released, request_lists`；`python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +6/-5 (11 lines); hunks: -7,8 +7,9; -108,7 +109,7 @@ def take_released(self) -> List[Req]:; symbols: take_released, request_lists, on_req_dropped, held_req_count，涉及 `take_released, request_lists, on_req_dropped`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +6/-6 (12 lines); hunks: -23,9 +23,9; -196,13 +196,13 @@ def __init__(; symbols: __init__, take_released, request_lists, _abort
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +6/-5 (11 lines); hunks: -7,8 +7,9; -108,7 +109,7 @@ def take_released(self) -> List[Req]:; symbols: take_released, request_lists, on_req_dropped, held_req_count
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -23,9 +23,9 @@
+    IndexedReqList,
-    RequestList,
-    _RequestList,
+    ReqList,
@@ -196,13 +196,13 @@ def __init__(
-        self._parked = _RequestList(
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -7,8 +7,9 @@
+    IndexedReqList,
-    RequestList,
+    ReqList,
@@ -108,7 +109,7 @@ def take_released(self) -> List[Req]:
-    def request_lists(self) -> Dict[ListKind, RequestList]:
+    def request_lists(self) -> Dict[ListKind, ReqList]:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +6/-6; `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +6/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47944 - [Fix] attention: Migrate FLA Triton kernels off tl.make_block_ptr

- 链接: https://github.com/sgl-project/sglang/pull/47944
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py`；关联提交 `548cbede6646`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+914/-1119，可读 patch 2949 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py` modified +60/-40 (100 lines); hunks: -11,6 +11,11; -170,15 +175,20 @@ def _dash_sparse_fwd_kernel(; symbols: _dash_sparse_fwd_kernel, _dash_sparse_decode_kernel，涉及 `_dash_sparse_fwd_kernel, _dash_sparse_decode_kernel`；`python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` modified +13/-8 (21 lines); hunks: -6,6 +6,8; -68,16 +70,19 @@ def _merge_topk_attn_out_kernel(; symbols: _merge_topk_attn_out_kernel，涉及 `_merge_topk_attn_out_kernel`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py` modified +60/-40 (100 lines); hunks: -11,6 +11,11; -170,15 +175,20 @@ def _dash_sparse_fwd_kernel(; symbols: _dash_sparse_fwd_kernel, _dash_sparse_decode_kernel
  - `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` modified +13/-8 (21 lines); hunks: -6,6 +6,8; -68,16 +70,19 @@ def _merge_topk_attn_out_kernel(; symbols: _merge_topk_attn_out_kernel
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py
@@ -11,6 +11,11 @@
+from sglang.kernels.ops.attention.minimax_sparse.common.tile_ptr import (
+    tile_ptrs_1d,
+    tile_ptrs_2d,
+    tile_ptrs_3d,
+)
@@ -170,15 +175,20 @@ def _dash_sparse_fwd_kernel(
diff -- python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py
@@ -6,6 +6,8 @@
+from sglang.kernels.ops.attention.minimax_sparse.common.tile_ptr import tile_ptrs_2d
@@ -68,16 +70,19 @@ def _merge_topk_attn_out_kernel(
-    o_ptrs = tl.make_block_ptr(
-        base=o_ptr + pid_b * stride_o_b + pid_h * stride_o_h,
-        shape=(NUM_TOPK_CHUNKS, head_dim),
-        strides=(stride_o_c, stride_o_d),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py` modified +60/-40; `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` modified +13/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47120 - [Fix] multimodal: Preserve strong identities across VLM caches

- 链接: https://github.com/sgl-project/sglang/pull/47120
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/multimodal/processors/unlimited_ocr.py`, `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`；关联提交 `7828f5670110`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 58 个文件，+1666/-465，可读 patch 3449 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +13/-11 (24 lines); hunks: -82,27 +82,27 @@ def _token_count(item) -> int:; -122,7 +122,9 @@ def encode_ahead(; symbols: _token_count, EarlyEmbeddings, __init__, __call__，涉及 `_token_count, EarlyEmbeddings, __init__`；`python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +5/-16 (21 lines); hunks: -1,6 +1,5; -10,6 +9,7; symbols: __init__, _mix_config_into_hash, process_mm_data_async，涉及 `__init__, _mix_config_into_hash, process_mm_data_async`；`test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-0 (1 lines); hunks: -189,6 +189,7 @@ def test_split_pages_pickle_only_their_own_crops(self):; symbols: test_split_pages_pickle_only_their_own_crops，涉及 `test_split_pages_pickle_only_their_own_crops`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +13/-11 (24 lines); hunks: -82,27 +82,27 @@ def _token_count(item) -> int:; -122,7 +122,9 @@ def encode_ahead(; symbols: _token_count, EarlyEmbeddings, __init__, __call__
  - `python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +5/-16 (21 lines); hunks: -1,6 +1,5; -10,6 +9,7; symbols: __init__, _mix_config_into_hash, process_mm_data_async
  - `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-0 (1 lines); hunks: -189,6 +189,7 @@ def test_split_pages_pickle_only_their_own_crops(self):; symbols: test_split_pages_pickle_only_their_own_crops
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -82,27 +82,27 @@ def _token_count(item) -> int:
-    Embeddings are keyed by item hash and kept until their window finishes:
+    Embeddings are keyed by the full item identity and kept until their window finishes:
-        self._by_hash: Dict[int, torch.Tensor] = {}
-        self._owned: Dict[str, List[int]] = {}
+        self._by_key: Dict[bytes, torch.Tensor] = {}
+        self._owned: Dict[str, List[bytes]] = {}
diff -- python/sglang/srt/multimodal/processors/unlimited_ocr.py
@@ -1,6 +1,5 @@
-import hashlib
@@ -10,6 +9,7 @@
+from sglang.srt.multimodal.cache.digest import structured_digest
@@ -65,22 +65,11 @@ def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
-        """Mix images_config into mm_item hashes so that different configs
-        produce different pad_values, avoiding radix/embedding cache collisions."""
diff -- test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py
@@ -189,6 +189,7 @@ def test_split_pages_pickle_only_their_own_crops(self):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +13/-11; `python/sglang/srt/multimodal/processors/unlimited_ocr.py` modified +5/-16
  - tests: `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47861 - [Doc] cookbook: add Unlimited-OCR-2 NVIDIA platform recipes

- 链接: https://github.com/sgl-project/sglang/pull/47861
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx`；关联提交 `c07df5a0557e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+150/-2，可读 patch 193 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx` modified +141/-1 (142 lines); hunks: -3,7 +3,7; -50,6 +50,12 @@ export const config = {；`docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +9/-1 (10 lines); hunks: -45,14 +45,20 @@ For how to launch the image, see [Install → Method 3: Using...; -70,6 +76,8 @@ The checkpoint has about 3.3B parameters in BF16 (a DeepSeek-s...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx` modified +141/-1 (142 lines); hunks: -3,7 +3,7; -50,6 +50,12 @@ export const config = {
  - `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +9/-1 (10 lines); hunks: -45,14 +45,20 @@ For how to launch the image, see [Install → Method 3: Using...; -70,6 +76,8 @@ The checkpoint has about 3.3B parameters in BF16 (a DeepSeek-s...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx
@@ -3,7 +3,7 @@
-  supportedHardware: ["l20"],
+  supportedHardware: ["l20", "h100", "h200", "b200", "b300", "gb200", "gb300"],
@@ -50,6 +50,12 @@ export const config = {
+    h100: "lmsysorg/sglang:dev",
+    h200: "lmsysorg/sglang:dev",
+    b200: "lmsysorg/sglang:dev",
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx
@@ -45,14 +45,20 @@ For how to launch the image, see [Install → Method 3: Using Docker](/docs/get-
+The command panel provides Python and Docker recipes for **L20, H100, H200, B200, B300, GB200 and GB300**. These recipes target **Linux with NVIDIA GPUs and CUDA 13**; Docker also
+<Note>
+The additional platforms are starting recipes marked **Not Verified**. H200 TP1 and B200 TP1/TP2 have passed service checks with a smaller per-page output budget and bounded concu
+</Note>
-Use the Playground to adjust tensor parallelism on top of the selected deployment cell.
+Use the Playground to adjust tensor parallelism on top of the selected deployment cell. TP2 requires two visible GPUs on the same node; it does not enable multi-node serving. The
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx` modified +141/-1; `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +9/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48053 - [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small

- 链接: https://github.com/sgl-project/sglang/pull/48053
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_attend.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py`, `test/registered/vlm/test_unlimited_ocr_v2_server.py`；关联提交 `29e9bbfa856f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 368 个文件，+387/-379，可读 patch 3363 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7；`test/registered/kernels/ops/attention/test_unlimited_ocr_dash_attend.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7；`test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +1/-1 (2 lines); hunks: -40,7 +40,7；`test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7。
- 代码 diff 细节:
  - `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7
  - `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_attend.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7
  - `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +1/-1 (2 lines); hunks: -40,7 +40,7
  - `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7
  - `test/registered/vlm/test_unlimited_ocr_v2_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7
- 关键代码摘录:

```diff
diff -- test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py
@@ -22,7 +22,7 @@
-    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
+    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
diff -- test/registered/kernels/ops/attention/test_unlimited_ocr_dash_attend.py
@@ -13,7 +13,7 @@
-register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")
diff -- test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py
@@ -40,7 +40,7 @@
-register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
diff -- test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py
@@ -27,7 +27,7 @@
-register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
diff -- test/registered/vlm/test_unlimited_ocr_v2_server.py
@@ -8,7 +8,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py` modified +1/-1; `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_attend.py` modified +1/-1; `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +1/-1; `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` modified +1/-1; `test/registered/vlm/test_unlimited_ocr_v2_server.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_attend.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48491 - [Refactor] scheduler: Release every PD disaggregation exit through RequestRetirer

- 链接: https://github.com/sgl-project/sglang/pull/48491
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `8898429e9b8d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+377/-315，可读 patch 1726 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +3/-1 (4 lines); hunks: -866,7 +866,9 @@ def _free_pending(self, req) -> None:; symbols: _free_pending, on_req_dropped，涉及 `_free_pending, on_req_dropped`；`python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +1/-1 (2 lines); hunks: -113,7 +113,7 @@ def request_lists(self) -> Dict[ListKind, ReqList]:; symbols: request_lists, on_req_dropped，涉及 `request_lists, on_req_dropped`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +3/-1 (4 lines); hunks: -866,7 +866,9 @@ def _free_pending(self, req) -> None:; symbols: _free_pending, on_req_dropped
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +1/-1 (2 lines); hunks: -113,7 +113,7 @@ def request_lists(self) -> Dict[ListKind, ReqList]:; symbols: request_lists, on_req_dropped
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py
@@ -866,7 +866,9 @@ def _free_pending(self, req) -> None:
-        """Release reuse state for a request dropped before it ever ran a batch."""
+        """Release reuse state of a dropped or aborted request, before its row is
+        freed. For one that ran a batch, `_free_pending` finds its slots in that
+        row, and the source and pins go as on the finished-window path."""
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -113,7 +113,7 @@ def request_lists(self) -> Dict[ListKind, ReqList]:
-        """Release reuse and prefetch state of a request aborted before running."""
+        """Release reuse and prefetch state of a dropped or aborted request."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +3/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48617 - [CI] runners: Move base-b H100 tests to 1-gpu-small, extra-a, or nightly

- 链接: https://github.com/sgl-project/sglang/pull/48617
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/vlm/test_unlimited_ocr_server.py`；关联提交 `50322ac7ba85`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 49 个文件，+54/-51，可读 patch 463 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: TestUnlimitedOCRServer，涉及 `TestUnlimitedOCRServer`。
- 代码 diff 细节:
  - `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: TestUnlimitedOCRServer
- 关键代码摘录:

```diff
diff -- test/registered/vlm/test_unlimited_ocr_server.py
@@ -8,7 +8,7 @@
-register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")
+register_cuda_ci(est_time=60, stage="extra-a", runner_config="1-gpu-large")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/vlm/test_unlimited_ocr_server.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48366 - [Refactor] kernels/diffusion/tests: Prune new dead code and make silently skipped tests run

- 链接: https://github.com/sgl-project/sglang/pull/48366
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py`, `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`；关联提交 `944549cb539f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 431 个文件，+5583/-13056，可读 patch 26749 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +0/-32 (32 lines); hunks: -468,18 +468,6 @@ def test_a_one_page_window_splits_every_page(self):; -1033,33 +1021,13 @@ def test_request_page_limit_reaches_the_guard_and_window...; symbols: test_a_one_page_window_splits_every_page, test_overlap_still_needs_a_page_of_its_own, TestWindowLookahead, test_request_page_limit_reaches_the_guard_and_window_budget，涉及 `test_a_one_page_window_splits_every_page, test_overlap_still_needs_a_page_of_its_own, TestWindowLookahead`；`python/sglang/kernels/ops/moe/gluon_moe_gfx950/common.py` added +73/-0 (73 lines); hunks: -0,0 +1,73; symbols: _add, _encode_groups, _quantize_input, _unpack_words，涉及 `_add, _encode_groups, _quantize_input`；`python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` modified +0/-19 (19 lines); hunks: -20,25 +20,6; symbols: _compute_pdl_support, _arch_supports_pdl，涉及 `_compute_pdl_support, _arch_supports_pdl`；`python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py` modified +2/-2 (4 lines); hunks: -11,6 +11,7; -19,7 +20,6; symbols: dash_sparse_attn_decode，涉及 `dash_sparse_attn_decode`。
- 代码 diff 细节:
  - `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +0/-32 (32 lines); hunks: -468,18 +468,6 @@ def test_a_one_page_window_splits_every_page(self):; -1033,33 +1021,13 @@ def test_request_page_limit_reaches_the_guard_and_window...; symbols: test_a_one_page_window_splits_every_page, test_overlap_still_needs_a_page_of_its_own, TestWindowLookahead, test_request_page_limit_reaches_the_guard_and_window_budget
  - `python/sglang/kernels/ops/moe/gluon_moe_gfx950/common.py` added +73/-0 (73 lines); hunks: -0,0 +1,73; symbols: _add, _encode_groups, _quantize_input, _unpack_words
  - `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` modified +0/-19 (19 lines); hunks: -20,25 +20,6; symbols: _compute_pdl_support, _arch_supports_pdl
  - `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py` modified +2/-2 (4 lines); hunks: -11,6 +11,7; -19,7 +20,6; symbols: dash_sparse_attn_decode
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/unlimited_ocr_v2/test_document_split.py
@@ -468,18 +468,6 @@ def test_a_one_page_window_splits_every_page(self):
-    def test_overlap_still_needs_a_page_of_its_own(self):
-        self.assertIsNone(
-            doc_split.plan_batches(
-                n_pages=3,
-                image_mode="base",
-                context_length=10**6,
diff -- python/sglang/kernels/ops/moe/gluon_moe_gfx950/common.py
@@ -0,0 +1,73 @@
+# Created by OpenAI
+# fmt: off
+"""Gluon helpers shared verbatim by several gfx950 fused-MoE families."""
+from triton.experimental import gluon
+from triton.experimental.gluon import language as gl
+@gluon.jit
diff -- python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py
@@ -20,25 +20,6 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +0/-32
  - runtime: `python/sglang/kernels/ops/moe/gluon_moe_gfx950/common.py` added +73/-0; `python/sglang/kernels/ops/attention/unlimited_ocr_dash/common.py` modified +0/-19; `python/sglang/kernels/ops/attention/unlimited_ocr_dash/attend.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2.py` modified +1/-1 (2 lines); hunks: -22,6 +22,7; -40,7 +41,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2.py` modified +1/-1 (2 lines); hunks: -22,6 +22,7; -40,7 +41,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2.py
@@ -22,6 +22,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -40,7 +41,6 @@
-from sglang.srt.utils import add_prefix
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48010 - [Refactor] mem_cache: Give unified request rows one lifecycle state and one reset

- 链接: https://github.com/sgl-project/sglang/pull/48010
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`；关联提交 `7455745a5a8d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+461/-40，可读 patch 733 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +10/-1 (11 lines); hunks: -835,7 +835,14 @@ def _free_entry(self, entry: DocEntry) -> None:; -1127,6 +1134,8 @@ def _retain_finished(self, req) -> bool:; symbols: _free_entry, _storage, _release_source, _retain_finished，涉及 `_free_entry, _storage, _release_source`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +10/-1 (11 lines); hunks: -835,7 +835,14 @@ def _free_entry(self, entry: DocEntry) -> None:; -1127,6 +1134,8 @@ def _retain_finished(self, req) -> bool:; symbols: _free_entry, _storage, _release_source, _retain_finished
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py
@@ -835,7 +835,14 @@ def _free_entry(self, entry: DocEntry) -> None:
-        self._cache.req_to_token_pool.free(holder)
+        self._storage().release_row(holder)
+    def _storage(self):
+        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
+        return kv_storage_of(
+            self._cache.req_to_token_pool, self._cache.token_to_kv_pool_allocator
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +10/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49300 - [Refactor] mem_cache: Ask unified memory every capacity question as a demand

- 链接: https://github.com/sgl-project/sglang/pull/49300
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py`；关联提交 `2a7c267efaa9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 55 个文件，+1618/-739，可读 patch 4135 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py` modified +6/-0 (6 lines); hunks: -29,6 +29,12 @@ def _reject_unsupported_serving_modes(cfg: Any) -> None:; symbols: _reject_unsupported_serving_modes，涉及 `_reject_unsupported_serving_modes`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py` modified +6/-0 (6 lines); hunks: -29,6 +29,12 @@ def _reject_unsupported_serving_modes(cfg: Any) -> None:; symbols: _reject_unsupported_serving_modes
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py
@@ -29,6 +29,12 @@ def _reject_unsupported_serving_modes(cfg: Any) -> None:
+    if cfg.enable_unified_memory:
+        raise ValueError(
+            "Unlimited-OCR v2 does not support --enable-unified-memory: the "
+            "unified pool serves hybrid-Mamba and hybrid sliding-window models "
+            "only."
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py` modified +6/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49496 - [Refactor] scheduler: Move a request between owner lists in one call

- 链接: https://github.com/sgl-project/sglang/pull/49496
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `789db63fdadf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 47 个文件，+735/-424，可读 patch 3185 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +19/-10 (29 lines); hunks: -10,6 +10,7; -105,9 +106,10 @@ def __init__(; symbols: __init__, take_released, released, request_lists，涉及 `__init__, take_released, released`；`python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +9/-7 (16 lines); hunks: -208,8 +208,9 @@ def __init__(; -222,7 +223,7 @@ def park(self, req: Req) -> bool:; symbols: __init__, park, on_window_finished，涉及 `__init__, park, on_window_finished`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +19/-10 (29 lines); hunks: -10,6 +10,7; -105,9 +106,10 @@ def __init__(; symbols: __init__, take_released, released, request_lists
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +9/-7 (16 lines); hunks: -208,8 +208,9 @@ def __init__(; -222,7 +223,7 @@ def park(self, req: Req) -> bool:; symbols: __init__, park, on_window_finished
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -10,6 +10,7 @@
+    move,
@@ -105,9 +106,10 @@ def __init__(
-    def take_released(self) -> List[Req]:
+    @property
+    def released(self) -> IndexedReqList:
-        return self._prefetch.take_released()
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -208,8 +208,9 @@ def __init__(
-    def park(self, req: Req) -> bool:
-        """Hold a follow-up until its predecessor finishes; True if it was parked."""
+    def park(self, req: Req, *, src: Optional[ReqList] = None) -> bool:
+        """Hold a follow-up until its predecessor finishes, moving it out of `src`
+        if given; True if it was parked."""
@@ -222,7 +223,7 @@ def park(self, req: Req) -> bool:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +19/-10; `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +9/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49623 - [Refactor] scheduler: Each request records the list that holds it

- 链接: https://github.com/sgl-project/sglang/pull/49623
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `76589d6fde51`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+318/-264，可读 patch 1667 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +4/-5 (9 lines); hunks: -208,9 +208,8 @@ def __init__(; -223,7 +222,7 @@ def park(self, req: Req, *, src: Optional[ReqList] = None) -...; symbols: __init__, park, on_window_finished，涉及 `__init__, park, on_window_finished`；`python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-5 (7 lines); hunks: -235,17 +235,14 @@ def enqueue(; symbols: enqueue，涉及 `enqueue`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +4/-5 (9 lines); hunks: -208,9 +208,8 @@ def __init__(; -223,7 +222,7 @@ def park(self, req: Req, *, src: Optional[ReqList] = None) -...; symbols: __init__, park, on_window_finished
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-5 (7 lines); hunks: -235,17 +235,14 @@ def enqueue(; symbols: enqueue
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -208,9 +208,8 @@ def __init__(
-    def park(self, req: Req, *, src: Optional[ReqList] = None) -> bool:
-        """Hold a follow-up until its predecessor finishes, moving it out of `src`
-        if given; True if it was parked."""
+    def park(self, req: Req) -> bool:
+        """Hold a follow-up until its predecessor finishes; True if it was parked."""
@@ -223,7 +222,7 @@ def park(self, req: Req, *, src: Optional[ReqList] = None) -> bool:
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -235,17 +235,14 @@ def enqueue(
-        src: Optional[ReqList] = None,
-        """queue a follow-up in reuse order, or keep it parked until its source
-        finishes; one `src` holds moves out of it"""
+        """queue a follow-up in reuse order, or keep it parked until its source finishes"""
-        if not is_retracted and self._prefetch.park(req, src=src):
+        if not is_retracted and self._prefetch.park(req):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +4/-5; `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49677 - [Refactor] scheduler: Edit request lists only through move and the retirer

- 链接: https://github.com/sgl-project/sglang/pull/49677
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`；关联提交 `eef6d87111ca`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 52 个文件，+629/-454，可读 patch 3128 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +3/-4 (7 lines); hunks: -269,7 +269,7 @@ def request_lists(self) -> Dict[ListKind, ReqList]:; -289,10 +289,9 @@ def release_early(self, rid: str) -> None:; symbols: request_lists, _abort, release_early, reset，涉及 `request_lists, _abort, release_early`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +3/-4 (7 lines); hunks: -269,7 +269,7 @@ def request_lists(self) -> Dict[ListKind, ReqList]:; -289,10 +289,9 @@ def release_early(self, rid: str) -> None:; symbols: request_lists, _abort, release_early, reset
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -269,7 +269,7 @@ def request_lists(self) -> Dict[ListKind, ReqList]:
-        aborted = windows.take(lambda r: recv_req.matches(r.rid))
+        aborted = [r for r in windows if recv_req.matches(r.rid)]
@@ -289,10 +289,9 @@ def release_early(self, rid: str) -> None:
-        """Forget everything; returns the held follow-ups for the caller to abort."""
+        """Forget everything; returns the held follow-ups for the caller to
+        abort, which takes them out of their lists."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +3/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47921 - [Feat] [Apple] mps: Serve Unlimited-OCR v2 BF16 on the Torch MPS runtime

- 链接: https://github.com/sgl-project/sglang/pull/47921
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/dash.metal`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/dispatch.py`, `python/sglang/kernels/ops/attention/unlimited_ocr_dash/metal.py` 等 14 个文件；关联提交 `94a4c4481372`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+3520/-35，可读 patch 3831 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: TestUocrCropTransferMps, test_prefetch_stages_host_crops_beside_mps_work, test_stack_without_prefetch_returns_usable_mps_tensor，涉及 `TestUocrCropTransferMps, test_prefetch_stages_host_crops_beside_mps_work, test_stack_without_prefetch_returns_usable_mps_tensor`；`docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx` modified +36/-3 (39 lines); hunks: -3,13 +3,16; -67,7 +70,15 @@ export const config = {；`python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` modified +22/-13 (35 lines); hunks: -13,22 +13,22; -55,6 +55,7; symbols: __init__, _no_alloc_while_capturing, _route_decode, _route_prefill，涉及 `__init__, _no_alloc_while_capturing, _route_decode`；`python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +16/-5 (21 lines); hunks: -10,6 +10,7; -98,11 +99,18 @@ def _stage(; symbols: _stage, _native_stack，涉及 `_stage, _native_stack`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: TestUocrCropTransferMps, test_prefetch_stages_host_crops_beside_mps_work, test_stack_without_prefetch_returns_usable_mps_tensor
  - `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx` modified +36/-3 (39 lines); hunks: -3,13 +3,16; -67,7 +70,15 @@ export const config = {
  - `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` modified +22/-13 (35 lines); hunks: -13,22 +13,22; -55,6 +55,7; symbols: __init__, _no_alloc_while_capturing, _route_decode, _route_prefill
  - `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +16/-5 (21 lines); hunks: -10,6 +10,7; -98,11 +99,18 @@ def _stage(; symbols: _stage, _native_stack
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +4/-1 (5 lines); hunks: -196,7 +196,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py
@@ -0,0 +1,56 @@
+"""Crop transfer on MPS: no pinned buffers, which torch 2.13 returns as broken mps tensors."""
+import time
+import unittest
+import torch
+from sglang.srt.environ import envs
+from sglang.srt.models.unlimited_ocr_v2_support.crop_transfer import (
diff -- docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx
@@ -3,13 +3,16 @@
-  supportedHardware: ["l20", "h100", "h200", "b200", "b300", "gb200", "gb300"],
+  supportedHardware: ["l20", "h100", "h200", "b200", "b300", "gb200", "gb300", "mac"],
-  // L20 is not in the shared HARDWARE_CATALOG.
+  // model-specific hardware outside the shared catalog
+    { id: "mac", label: "Apple Silicon", vram: "M5 · 16GB unified", vendor: "apple" },
+  runModes: (s) => s.hw === "mac" ? ["python"] : ["python", "docker"],
diff -- python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py
@@ -13,22 +13,22 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py` added +56/-0; `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py` added +594/-0
  - docs: `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx` modified +36/-3
  - runtime: `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` modified +22/-13; `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +16/-5; `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +4/-1; `python/sglang/srt/models/unlimited_ocr_v2.py` modified +1/-1; `python/sglang/kernels/ops/attention/unlimited_ocr_dash/mps.py` added +693/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49189 - [Refactor] cleanup: Prune dead code and env vars, fix silent failures found by the code-cleanup skill

- 链接: https://github.com/sgl-project/sglang/pull/49189
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/unlimited_ocr.py`；关联提交 `f9b90d33e2c6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 259 个文件，+1062/-5140，可读 patch 9456 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/unlimited_ocr.py` modified +0/-9 (9 lines); hunks: -201,7 +201,6 @@ def format_messages_v2(; -378,14 +377,6 @@ def __call__(; symbols: format_messages_v2, __call__, find_all_indices, _preprocess_page，涉及 `format_messages_v2, __call__, find_all_indices`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/unlimited_ocr.py` modified +0/-9 (9 lines); hunks: -201,7 +201,6 @@ def format_messages_v2(; -378,14 +377,6 @@ def __call__(; symbols: format_messages_v2, __call__, find_all_indices, _preprocess_page
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/unlimited_ocr.py
@@ -201,7 +201,6 @@ def format_messages_v2(
-        tokenized_data = []
@@ -378,14 +377,6 @@ def __call__(
-    def find_all_indices(self, messages, target_value):
-        """Return all indices where target_value appears in messages."""
-        indices = []
-        for index, item in enumerate(messages):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/unlimited_ocr.py` modified +0/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50576 - [Fix] usage: Report reasoning_tokens as 0 when the model does not think

- 链接: https://github.com/sgl-project/sglang/pull/50576
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`；关联提交 `e73b15087011`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+199/-170，可读 patch 1102 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +6/-1 (7 lines); hunks: -28,6 +28,7; -442,14 +443,18 @@ def _merged_usage(batches) -> UsageInfo:; symbols: _merged_usage，涉及 `_merged_usage`；`test/registered/unit/entrypoints/openai/test_serving_chat.py` modified +1/-1 (2 lines); hunks: -6258,7 +6258,7 @@ def test_reasoning_tokens_use_the_openai_field(self):; symbols: test_reasoning_tokens_use_the_openai_field, TestShouldIncludeUsage，涉及 `test_reasoning_tokens_use_the_openai_field, TestShouldIncludeUsage`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +6/-1 (7 lines); hunks: -28,6 +28,7; -442,14 +443,18 @@ def _merged_usage(batches) -> UsageInfo:; symbols: _merged_usage
  - `test/registered/unit/entrypoints/openai/test_serving_chat.py` modified +1/-1 (2 lines); hunks: -6258,7 +6258,7 @@ def test_reasoning_tokens_use_the_openai_field(self):; symbols: test_reasoning_tokens_use_the_openai_field, TestShouldIncludeUsage
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/chat.py
@@ -28,6 +28,7 @@
+    CompletionTokensDetails,
@@ -442,14 +443,18 @@ def _merged_usage(batches) -> UsageInfo:
+    reasoning_tokens = sum(batch.get("reasoning_tokens", 0) for batch in batches)
-        reasoning_tokens=sum(batch.get("reasoning_tokens", 0) for batch in batches),
+        reasoning_tokens=reasoning_tokens,
+        completion_tokens_details=CompletionTokensDetails(
diff -- test/registered/unit/entrypoints/openai/test_serving_chat.py
@@ -6258,7 +6258,7 @@ def test_reasoning_tokens_use_the_openai_field(self):
-        self.assertIsNone(no_reasoning.completion_tokens_details)
+        self.assertEqual(no_reasoning.completion_tokens_details.reasoning_tokens, 0)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +6/-1
  - tests: `test/registered/unit/entrypoints/openai/test_serving_chat.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/entrypoints/openai/test_serving_chat.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50874 - [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check

- 链接: https://github.com/sgl-project/sglang/pull/50874
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py`, `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py`, `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py`, `test/registered/xpu/test_pure_swa_unlimited_ocr.py`；关联提交 `31e55a512052`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 972 个文件，+2408/-5845，可读 patch 18337 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py` modified +1/-1 (2 lines); hunks: -12,7 +12,7；`test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py` modified +1/-1 (2 lines); hunks: -47,7 +47,7；`test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7；`test/registered/xpu/test_pure_swa_unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -19,7 +19,7。
- 代码 diff 细节:
  - `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py` modified +1/-1 (2 lines); hunks: -12,7 +12,7
  - `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py` modified +1/-1 (2 lines); hunks: -47,7 +47,7
  - `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7
  - `test/registered/xpu/test_pure_swa_unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -19,7 +19,7
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py
@@ -12,7 +12,7 @@
-register_mps_ci(est_time=10, suite="stage-a-unit-test-mps")
+register_mps_ci(est_time=10, suite="extra-unit-test-mps")
diff -- test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py
@@ -47,7 +47,7 @@
-register_mps_ci(est_time=60, suite="stage-a-unit-test-mps")
+register_mps_ci(est_time=60, suite="extra-unit-test-mps")
diff -- test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py
@@ -23,7 +23,7 @@
-register_mps_ci(est_time=180, suite="stage-b-e2e-mps")
+register_mps_ci(est_time=180, suite="extra-e2e-test-mps")
diff -- test/registered/xpu/test_pure_swa_unlimited_ocr.py
@@ -19,7 +19,7 @@
-register_xpu_ci(est_time=180, suite="stage-b-test-1-gpu-xpu")
+register_xpu_ci(est_time=180, suite="extra-test-1-gpu-xpu")
diff -- .github/workflows/pr-test-multimodal-gen.yml
@@ -77,7 +77,8 @@ jobs:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py` modified +1/-1; `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py` modified +1/-1; `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` modified +1/-1; `test/registered/xpu/test_pure_swa_unlimited_ocr.py` modified +1/-1
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_mps.py`, `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py`, `test/registered/xpu/test_pure_swa_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- 链接: https://github.com/sgl-project/sglang/pull/50106
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/baidu--Unlimited-OCR-2.json`, `python/sglang/cli/_commands/baidu--Unlimited-OCR.json`；关联提交 `b1970bc473cf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+1357/-137，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/baidu--Unlimited-OCR-2.json` added +9/-0 (9 lines); hunks: -0,0 +1,9；`python/sglang/cli/_commands/baidu--Unlimited-OCR.json` added +3/-0 (3 lines); hunks: -0,0 +1,3。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/baidu--Unlimited-OCR-2.json` added +9/-0 (9 lines); hunks: -0,0 +1,9
  - `python/sglang/cli/_commands/baidu--Unlimited-OCR.json` added +3/-0 (3 lines); hunks: -0,0 +1,3
- 关键代码摘录:

```diff
diff -- python/sglang/cli/_commands/baidu--Unlimited-OCR-2.json
@@ -0,0 +1,9 @@
+[
+  {"hw":"l20","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/Unlimited-OCR-2#hw=l20&variant=default&quant=bf
+  {"hw":"h100","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/Unlimited-OCR-2#hw=h100&variant=default&quan
+  {"hw":"h200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/Unlimited-OCR-2#hw=h200&variant=default&quan
+  {"hw":"b200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/Unlimited-OCR-2#hw=b200&variant=default&quan
+  {"hw":"b300","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/Unlimited-OCR-2#hw=b300&variant=default&quan
diff -- python/sglang/cli/_commands/baidu--Unlimited-OCR.json
@@ -0,0 +1,3 @@
+[
+  {"hw":"h100","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/Unlimited-OCR#hw=h100&variant=default&quant=de
+]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/baidu--Unlimited-OCR-2.json` added +9/-0; `python/sglang/cli/_commands/baidu--Unlimited-OCR.json` added +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/baidu--Unlimited-OCR-2.json`, `python/sglang/cli/_commands/baidu--Unlimited-OCR.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51719 - [Refactor] sampling: Add an algorithm-neutral watermark interface and move Gumbel behind it

- 链接: https://github.com/sgl-project/sglang/pull/51719
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；关联提交 `9866f0a0c798`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 52 个文件，+1665/-1076，可读 patch 3869 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-4 (5 lines); hunks: -16,7 +16,6; -77,14 +76,12 @@ def recorded_ids(; symbols: UocrGreedyGraph, recorded_ids，涉及 `UocrGreedyGraph, recorded_ids`；`python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1 (2 lines); hunks: -60,7 +60,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: can_defer，涉及 `can_defer`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-4 (5 lines); hunks: -16,7 +16,6; -77,14 +76,12 @@ def recorded_ids(; symbols: UocrGreedyGraph, recorded_ids
  - `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1 (2 lines); hunks: -60,7 +60,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: can_defer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py
@@ -16,7 +16,6 @@
-    from sglang.srt.sampling.watermarking.core import WatermarkState
@@ -77,14 +76,12 @@ def recorded_ids(
-        *,
-        watermark_state: Optional[WatermarkState],
-        if watermark_state is not None and sampling_info.has_watermark_candidates:
+        if sampling_info.watermark is not None:
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py
@@ -60,7 +60,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:
-            and not sampling.has_watermark_candidates
+            and sampling.watermark is None
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-4; `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52035 - [Feat] sampling: Count penalty history right after sampling in a per-request pool

- 链接: https://github.com/sgl-project/sglang/pull/52035
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `d643847f0097`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 52 个文件，+941/-1413，可读 patch 3413 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +16/-0 (16 lines); hunks: -35,6 +35,7; -535,6 +536,21 @@ def _doc_params(req) -> Optional[dict]:; symbols: _doc_params, validate_reuse_request, _stop_ids，涉及 `_doc_params, validate_reuse_request, _stop_ids`；`python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-4 (5 lines); hunks: -95,10 +95,7 @@ def recorded_ids(; symbols: recorded_ids，涉及 `recorded_ids`；`python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-0 (4 lines); hunks: -23,6 +23,7; -114,6 +115,9 @@ def released(self) -> IndexedReqList:; symbols: released, request_lists, validate_request, on_req_dropped，涉及 `released, request_lists, validate_request`；`python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-2 (3 lines); hunks: -48,7 +48,6 @@ def maybe_create(; -61,7 +60,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: maybe_create, can_defer, seed，涉及 `maybe_create, can_defer, seed`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +16/-0 (16 lines); hunks: -35,6 +35,7; -535,6 +536,21 @@ def _doc_params(req) -> Optional[dict]:; symbols: _doc_params, validate_reuse_request, _stop_ids
  - `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-4 (5 lines); hunks: -95,10 +95,7 @@ def recorded_ids(; symbols: recorded_ids
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-0 (4 lines); hunks: -23,6 +23,7; -114,6 +115,9 @@ def released(self) -> IndexedReqList:; symbols: released, request_lists, validate_request, on_req_dropped
  - `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-2 (3 lines); hunks: -48,7 +48,6 @@ def maybe_create(; -61,7 +60,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: maybe_create, can_defer, seed
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py
@@ -35,6 +35,7 @@
+from sglang.srt.sampling.penalties import uses_penalty
@@ -535,6 +536,21 @@ def _doc_params(req) -> Optional[dict]:
+def validate_reuse_request(req: Req) -> Optional[str]:
+    cp = _doc_params(req)
+    if cp is None or not cp.get(KEY_REUSE):
+        return None
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py
@@ -95,10 +95,7 @@ def recorded_ids(
-            or (
-                sampling_info.penalizer_orchestrator is not None
-                and sampling_info.penalizer_orchestrator.is_required
-            )
+            or sampling_info.step_penalties is not None
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -23,6 +23,7 @@
+    validate_reuse_request,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +16/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-4; `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52185 - [Refactor] sampling: Run sampling-stage adjustments through one ordered pipeline

- 链接: https://github.com/sgl-project/sglang/pull/52185
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；关联提交 `1bad592d4c02`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+683/-1063，可读 patch 2473 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +2/-2 (4 lines); hunks: -89,8 +89,8 @@ def recorded_ids(; symbols: recorded_ids，涉及 `recorded_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +2/-2 (4 lines); hunks: -89,8 +89,8 @@ def recorded_ids(; symbols: recorded_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py
@@ -89,8 +89,8 @@ def recorded_ids(
-        # The argmax ran inside the graph, before _preprocess_logits and watermark
-        # forcing, so any transform of the logits invalidates it.
+        # The argmax ran inside the graph, before the sampling pipeline's
+        # adjustments, so any transform of the logits invalidates it.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52192 - [Refactor] sampling: Apply the grammar mask as a pipeline stage

- 链接: https://github.com/sgl-project/sglang/pull/52192
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；关联提交 `55299713c246`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+190/-189，可读 patch 715 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: can_defer，涉及 `can_defer`；`python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1 (2 lines); hunks: -93,7 +93,7 @@ def recorded_ids(; symbols: recorded_ids，涉及 `recorded_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: can_defer
  - `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1 (2 lines); hunks: -93,7 +93,7 @@ def recorded_ids(; symbols: recorded_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py
@@ -57,7 +57,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:
-            and sampling.grammar_mask is None
+            and sampling.grammars is None
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py
@@ -93,7 +93,7 @@ def recorded_ids(
-            or sampling_info.grammar_mask is not None
+            or sampling_info.grammars is not None
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51523 - [CI] [AMD] ci: Run 73 more CUDA per-PR tests on AMD in their CUDA tiers

- 链接: https://github.com/sgl-project/sglang/pull/51523
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py`；关联提交 `38ae340221b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 73 个文件，+198/-70，可读 patch 1084 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py` modified +2/-1 (3 lines); hunks: -8,10 +8,11; symbols: UnlimitedOcrCropTransferCudaTest，涉及 `UnlimitedOcrCropTransferCudaTest`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py` modified +2/-1 (3 lines); hunks: -8,10 +8,11; symbols: UnlimitedOcrCropTransferCudaTest
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py
@@ -8,10 +8,11 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
+register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52132 - [CI] jit: Nightly JIT kernel benchmark baseline and per-PR regression report

- 链接: https://github.com/sgl-project/sglang/pull/52132
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py`；关联提交 `c9c404734f52`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 63 个文件，+670/-95，可读 patch 1435 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7；`python/sglang/kernels/jit/benchmark/marker/harness.py` modified +16/-14 (30 lines); hunks: -1,6 +1,7; -10,6 +11,7; symbols: __init__, benchmark, decorator，涉及 `__init__, benchmark, decorator`。
- 代码 diff 细节:
  - `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7
  - `python/sglang/kernels/jit/benchmark/marker/harness.py` modified +16/-14 (30 lines); hunks: -1,6 +1,7; -10,6 +11,7; symbols: __init__, benchmark, decorator
- 关键代码摘录:

```diff
diff -- test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py
@@ -22,7 +22,7 @@
-    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
+    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
diff -- python/sglang/kernels/jit/benchmark/marker/harness.py
@@ -1,6 +1,7 @@
+from types import EllipsisType
@@ -10,6 +11,7 @@
+    Sequence,
@@ -50,7 +52,7 @@ def __init__(
-        gate: Optional[List[Any]],
+        gate: Sequence[Any] | EllipsisType,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py` modified +1/-1
  - runtime: `python/sglang/kernels/jit/benchmark/marker/harness.py` modified +16/-14
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/benchmark/attention/bench_unlimited_ocr_dash_decode.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- 链接: https://github.com/sgl-project/sglang/pull/50804
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；关联提交 `b1ef3a60797a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 311 个文件，+3324/-5988，可读 patch 15825 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr.py` modified +3/-68 (71 lines); hunks: -5,10 +5,11; -22,9 +23,7; symbols: __init__, _build_language_model, get_attention_sliding_window_size, _collect_mm_flag，涉及 `__init__, _build_language_model, get_attention_sliding_window_size`；`python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1 (2 lines); hunks: -1,6 +1,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr.py` modified +3/-68 (71 lines); hunks: -5,10 +5,11; -22,9 +23,7; symbols: __init__, _build_language_model, get_attention_sliding_window_size, _collect_mm_flag
  - `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1 (2 lines); hunks: -1,6 +1,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -5,10 +5,11 @@
-from torch import Tensor, nn
+from torch import nn
+from sglang.srt.layers.utils.common import add_prefix
@@ -22,9 +23,7 @@
-    merge_multimodal_embeddings,
-from sglang.srt.models.transformers import maybe_prefix
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py
@@ -1,6 +1,6 @@
-The decode graph I/O (``runner/uocr_decode_graph_io.py``) relays these ids to the
+The decode graph I/O (``decode_graph_io.py`` in this package) relays these ids to the
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr.py` modified +3/-68; `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53249 - [Refactor] mem_cache: Own the req_to_token row width on the pool as row_width

- 链接: https://github.com/sgl-project/sglang/pull/53249
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py`；关联提交 `62891face2ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 193 个文件，+687/-615，可读 patch 5356 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` modified +7/-7 (14 lines); hunks: -151,7 +151,7 @@ def __init__(self, model_runner: ModelRunner):; -200,7 +200,7 @@ def __init__(self, model_runner: ModelRunner):; symbols: __init__, _init_page_state, _block_table, _bind_kv_geometry，涉及 `__init__, _init_page_state, _block_table`；`test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +1/-1 (2 lines); hunks: -236,7 +236,7 @@ def _decode_backend(prompts, page_state, coord_state, bt, *,...; symbols: _decode_backend，涉及 `_decode_backend`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` modified +7/-7 (14 lines); hunks: -151,7 +151,7 @@ def __init__(self, model_runner: ModelRunner):; -200,7 +200,7 @@ def __init__(self, model_runner: ModelRunner):; symbols: __init__, _init_page_state, _block_table, _bind_kv_geometry
  - `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +1/-1 (2 lines); hunks: -236,7 +236,7 @@ def _decode_backend(prompts, page_state, coord_state, bt, *,...; symbols: _decode_backend
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py
@@ -151,7 +151,7 @@ def __init__(self, model_runner: ModelRunner):
-        self.max_context_len = int(model_runner.model_config.context_len)
+        self.model_config = model_runner.model_config
@@ -200,7 +200,7 @@ def __init__(self, model_runner: ModelRunner):
-            1, triton.cdiv(self.max_context_len, self.block_size)
+            1, triton.cdiv(self.model_config.context_len, self.block_size)
@@ -395,7 +395,7 @@ def _init_page_state(self, sparse_cfg: dict) -> None:
diff -- test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py
@@ -236,7 +236,7 @@ def _decode_backend(prompts, page_state, coord_state, bt, *, graph: bool):
-    b.max_context_len = WIDTH * BS
+    b.model_config = SimpleNamespace(context_len=WIDTH * BS)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` modified +7/-7
  - tests: `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51524 - [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does

- 链接: https://github.com/sgl-project/sglang/pull/51524
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py`；关联提交 `db8c562023fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 126 个文件，+268/-128，可读 patch 1615 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +2/-1 (3 lines); hunks: -32,7 +32,7; -41,6 +41,7；`test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` modified +2/-1 (3 lines); hunks: -19,7 +19,7; -28,6 +28,7。
- 代码 diff 细节:
  - `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +2/-1 (3 lines); hunks: -32,7 +32,7; -41,6 +41,7
  - `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` modified +2/-1 (3 lines); hunks: -19,7 +19,7; -28,6 +28,7
- 关键代码摘录:

```diff
diff -- test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py
@@ -32,7 +32,7 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
@@ -41,6 +41,7 @@
+register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")
diff -- test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py
@@ -19,7 +19,7 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
@@ -28,6 +28,7 @@
+register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py` modified +2/-1; `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_decode_meta.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53454 - [Fix] scheduler: Apply one request length policy across the scheduler, the tokenizer manager, and the Rust frontend

- 链接: https://github.com/sgl-project/sglang/pull/53454
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`；关联提交 `29e67c3294f8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 49 个文件，+504/-377，可读 patch 2060 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/unlimited_ocr.py` modified +0/-5 (5 lines); hunks: -190,7 +190,6 @@ def format_messages_v2(; -277,7 +276,6 @@ def process_one(; symbols: format_messages_v2, process_one, __call__，涉及 `format_messages_v2, process_one, __call__`；`python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +0/-1 (1 lines); hunks: -54,7 +54,6 @@ def _is_context_error_message(message: str) -> bool:; symbols: _is_context_error_message，涉及 `_is_context_error_message`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/unlimited_ocr.py` modified +0/-5 (5 lines); hunks: -190,7 +190,6 @@ def format_messages_v2(; -277,7 +276,6 @@ def process_one(; symbols: format_messages_v2, process_one, __call__
  - `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +0/-1 (1 lines); hunks: -54,7 +54,6 @@ def _is_context_error_message(message: str) -> bool:; symbols: _is_context_error_message
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/unlimited_ocr.py
@@ -190,7 +190,6 @@ def format_messages_v2(
-        max_req_input_len=-1,
@@ -277,7 +276,6 @@ def process_one(
-        max_req_input_len: int = -1,
@@ -300,7 +298,6 @@ def process_one(
-            max_req_input_len,
@@ -349,7 +346,6 @@ def __call__(
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/chat.py
@@ -54,7 +54,6 @@ def _is_context_error_message(message: str) -> bool:
-            "longer than the model's context length",
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/unlimited_ocr.py` modified +0/-5; `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48932 - [Feat] [Apple] mps: Size the Unlimited-OCR v2 KV pool in document windows and add an opt-in warmup

- 链接: https://github.com/sgl-project/sglang/pull/48932
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py`, `python/sglang/srt/entrypoints/warmups/unlimited_ocr_v2.py`, `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py`；关联提交 `c8bade97b03a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+254/-10，可读 patch 353 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/entrypoints/warmups/unlimited_ocr_v2.py` added +50/-0 (50 lines); hunks: -0,0 +1,50; symbols: _drawn_page, unlimited_ocr_v2_warmup，涉及 `_drawn_page, unlimited_ocr_v2_warmup`；`python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py` modified +55/-1 (56 lines); hunks: -4,10 +4,14; -92,3 +96,53 @@ def _unlimited_ocr_v2_overrides(server_args: Any, hf_config:...; symbols: _unlimited_ocr_v2_overrides, _mps_window_budget, mps_window_tokens, apply_unlimited_ocr_v2_mps_kv_pool_default，涉及 `_unlimited_ocr_v2_overrides, _mps_window_budget, mps_window_tokens`；`test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` modified +25/-3 (28 lines); hunks: -1,7 +1,8; -13,6 +14,8; symbols: setUpClass, tearDownClass, test_mps_default_sizes_the_kv_pool_in_windows, _ocr，涉及 `setUpClass, tearDownClass, test_mps_default_sizes_the_kv_pool_in_windows`。
- 代码 diff 细节:
  - `python/sglang/srt/entrypoints/warmups/unlimited_ocr_v2.py` added +50/-0 (50 lines); hunks: -0,0 +1,50; symbols: _drawn_page, unlimited_ocr_v2_warmup
  - `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py` modified +55/-1 (56 lines); hunks: -4,10 +4,14; -92,3 +96,53 @@ def _unlimited_ocr_v2_overrides(server_args: Any, hf_config:...; symbols: _unlimited_ocr_v2_overrides, _mps_window_budget, mps_window_tokens, apply_unlimited_ocr_v2_mps_kv_pool_default
  - `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` modified +25/-3 (28 lines); hunks: -1,7 +1,8; -13,6 +14,8; symbols: setUpClass, tearDownClass, test_mps_default_sizes_the_kv_pool_in_windows, _ocr
- 关键代码摘录:

```diff
diff -- python/sglang/srt/entrypoints/warmups/unlimited_ocr_v2.py
@@ -0,0 +1,50 @@
+"""Unlimited-OCR v2 startup warmup."""
+import base64
+import io
+import logging
+from typing import TYPE_CHECKING
+from PIL import Image, ImageDraw
diff -- python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py
@@ -4,10 +4,14 @@
-from typing import Any, Dict
+from typing import Any, Dict, Optional
+from sglang.srt.arg_groups.overrides import declare_resolution
+from sglang.srt.configs.unlimited_ocr_v2 import UocrDocumentConfig
+from sglang.srt.hardware_backend.mlx.runtime import use_mlx
+from sglang.srt.utils.device import get_device_memory_capacity
diff -- test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py
@@ -1,7 +1,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/entrypoints/warmups/unlimited_ocr_v2.py` added +50/-0; `python/sglang/srt/arg_groups/model_overrides/unlimited_ocr_v2.py` modified +55/-1
  - tests: `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py` modified +25/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/mps/models_e2e/test_unlimited_ocr_v2_torch_mps.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53649 - [Refactor] sampling: Store the sampler param facts once in `SamplingFacts`

- 链接: https://github.com/sgl-project/sglang/pull/53649
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；关联提交 `16539bf4e558`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 57 个文件，+295/-326，可读 patch 1819 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1 (2 lines); hunks: -55,7 +55,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: can_defer，涉及 `can_defer`；`python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1 (2 lines); hunks: -85,7 +85,7 @@ def recorded_ids(; symbols: recorded_ids，涉及 `recorded_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1 (2 lines); hunks: -55,7 +55,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: can_defer
  - `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1 (2 lines); hunks: -85,7 +85,7 @@ def recorded_ids(; symbols: recorded_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py
@@ -55,7 +55,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:
-            and sampling.is_all_greedy
+            and sampling.facts.all_greedy
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py
@@ -85,7 +85,7 @@ def recorded_ids(
-            or not sampling_info.is_all_greedy
+            or not sampling_info.facts.all_greedy
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53655 - [Refactor] sampling: Store the stage facts in `SamplingFacts` and delete `VerifyRoute`

- 链接: https://github.com/sgl-project/sglang/pull/53655
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`；关联提交 `3fc10a64a61f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 48 个文件，+225/-351，可读 patch 1707 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-8 (9 lines); hunks: -81,8 +81,6 @@ def recorded_ids(; -91,12 +89,7 @@ def recorded_ids(; symbols: recorded_ids，涉及 `recorded_ids`；`python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-5 (6 lines); hunks: -56,11 +56,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: can_defer, seed，涉及 `can_defer, seed`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-8 (9 lines); hunks: -81,8 +81,6 @@ def recorded_ids(; -91,12 +89,7 @@ def recorded_ids(; symbols: recorded_ids
  - `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-5 (6 lines); hunks: -56,11 +56,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:; symbols: can_defer, seed
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py
@@ -81,8 +81,6 @@ def recorded_ids(
-        if sampling_info.watermark is not None:
-            return None
@@ -91,12 +89,7 @@ def recorded_ids(
-        if (
-            sampling_info.logit_bias is not None
-            or sampling_info.grammars is not None
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py
@@ -56,11 +56,7 @@ def can_defer(self, batch: ScheduleBatch) -> bool:
-            and sampling.logit_bias is None
-            and sampling.grammars is None
-            and not sampling.has_custom_logit_processor
-            and sampling.watermark is None
-            and sampling.step_penalties is None
+            and not sampling.facts.edits_logits
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py` modified +1/-8; `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +1/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/greedy_graph.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- 链接: https://github.com/sgl-project/sglang/pull/53964
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`, `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`；关联提交 `356e47594239`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 982 个文件，+475/-152267，可读 patch 165295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +0/-475 (475 lines); hunks: -14,15 +14,13; -55,111 +53,6 @@ def test_batches_overlap_by_one_page(self):; symbols: test_batches_overlap_by_one_page, test_batches_overlap_is_configurable, test_zero_overlap_is_contiguous, test_overlap_must_leave_progress，涉及 `test_batches_overlap_by_one_page, test_batches_overlap_is_configurable, test_zero_overlap_is_contiguous`；`test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +0/-153 (153 lines); hunks: -1,132 +1,24; -199,40 +91,6 @@ def test_split_pages_pickle_only_their_own_crops(self):; symbols: TestSAMRelPosReload, test_checkpoint_reload_invalidates_sampled_tables_for_each_ocr_family, TestUnlimitedOCRRouterTP, test_each_rank_loads_and_projects_the_full_router_head，涉及 `TestSAMRelPosReload, test_checkpoint_reload_invalidates_sampled_tables_for_each_ocr_family, TestUnlimitedOCRRouterTP`。
- 代码 diff 细节:
  - `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +0/-475 (475 lines); hunks: -14,15 +14,13; -55,111 +53,6 @@ def test_batches_overlap_by_one_page(self):; symbols: test_batches_overlap_by_one_page, test_batches_overlap_is_configurable, test_zero_overlap_is_contiguous, test_overlap_must_leave_progress
  - `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +0/-153 (153 lines); hunks: -1,132 +1,24; -199,40 +91,6 @@ def test_split_pages_pickle_only_their_own_crops(self):; symbols: TestSAMRelPosReload, test_checkpoint_reload_invalidates_sampled_tables_for_each_ocr_family, TestUnlimitedOCRRouterTP, test_each_rank_loads_and_projects_the_full_router_head
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/unlimited_ocr_v2/test_document_split.py
@@ -14,15 +14,13 @@
-    DocSplitOptions,
-from sglang.srt.parser.conversation import generate_chat_conv
@@ -55,111 +53,6 @@ def test_batches_overlap_by_one_page(self):
-    def test_batches_overlap_is_configurable(self):
-        batches = _plan_batches(
-            n_pages=8,
diff -- test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py
@@ -1,132 +1,24 @@
-from types import SimpleNamespace
-from transformers.models.vitdet.modeling_vitdet import get_rel_pos
-from sglang.srt.models.deepseek_ocr import (
-    _REL_POS_CACHE,
-    DeepseekOCRForCausalLM,
-    _cached_rel_pos,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +0/-475; `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +0/-153
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`, `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54065 - [Refactor] scheduler: Move Req into managers/req.py

- 链接: https://github.com/sgl-project/sglang/pull/54065
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/retained_window.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `57d58964020f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 216 个文件，+1914/-1871，可读 patch 5536 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +2/-1 (3 lines); hunks: -41,7 +41,8；`python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-1 (3 lines); hunks: -37,7 +37,8；`python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +1/-1 (2 lines); hunks: -36,8 +36,8；`python/sglang/srt/models/unlimited_ocr_v2_support/retained_window.py` modified +1/-1 (2 lines); hunks: -4,7 +4,7; symbols: RetainedWindow，涉及 `RetainedWindow`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +2/-1 (3 lines); hunks: -41,7 +41,8
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-1 (3 lines); hunks: -37,7 +37,8
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +1/-1 (2 lines); hunks: -36,8 +36,8
  - `python/sglang/srt/models/unlimited_ocr_v2_support/retained_window.py` modified +1/-1 (2 lines); hunks: -4,7 +4,7; symbols: RetainedWindow
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py
@@ -41,7 +41,8 @@
-    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
+    from sglang.srt.managers.req import Req
+    from sglang.srt.managers.schedule_batch import ScheduleBatch
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -37,7 +37,8 @@
-    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
+    from sglang.srt.managers.req import Req
+    from sglang.srt.managers.schedule_batch import ScheduleBatch
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -36,8 +36,8 @@
+    from sglang.srt.managers.req import Req
-    from sglang.srt.managers.schedule_batch import Req
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/retained_window.py
@@ -4,7 +4,7 @@
-from sglang.srt.managers.schedule_batch import ReqKvInfo
+from sglang.srt.managers.req import ReqKvInfo
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +2/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +1/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/retained_window.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7；`docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
  - `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +1/-0; `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54508 - [Refactor] scheduler: Replace the enable_overlap switch with the facts its readers need

- 链接: https://github.com/sgl-project/sglang/pull/54508
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `abffdc41f40e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 74 个文件，+291/-212，可读 patch 1934 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-2 (6 lines); hunks: -31,6 +31,7; -81,11 +82,12 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +3/-1 (4 lines); hunks: -7,6 +7,7; -48,8 +49,9 @@ def maybe_create(; symbols: maybe_create, can_defer，涉及 `maybe_create, can_defer`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-2 (6 lines); hunks: -31,6 +31,7; -81,11 +82,12 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +3/-1 (4 lines); hunks: -7,6 +7,7; -48,8 +49,9 @@ def maybe_create(; symbols: maybe_create, can_defer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -31,6 +31,7 @@
+from sglang.srt.runtime_context import get_schedule
@@ -81,11 +82,12 @@ def __init__(
-        enable_overlap: bool,
-        self.overlap_release = DeferredOverlapRelease() if enable_overlap else None
+        self.overlap_release = (
+            DeferredOverlapRelease() if get_schedule().launches_before_result else None
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py
@@ -7,6 +7,7 @@
+from sglang.srt.runtime_context import get_schedule
@@ -48,8 +49,9 @@ def maybe_create(
+        # Only the overlap launch passes input_ids_from_graph to the forward.
-            batch.enable_overlap
+            get_schedule().launches_before_result
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +4/-2; `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/decode_graph_io.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54331 - [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change

- 链接: https://github.com/sgl-project/sglang/pull/54331
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/unlimited_ocr_dash/mps.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `918b20cc1a62`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 129 个文件，+31/-1605，可读 patch 2940 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +0/-7 (7 lines); hunks: -215,13 +215,6 @@ def submit(self, source: object, dtype: torch.dtype) -> bool:; symbols: submit, prefetch_items, prefetch_requests，涉及 `submit, prefetch_items, prefetch_requests`；`python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +0/-5 (5 lines); hunks: -111,11 +111,6 @@ def reserve_receive(self, *, extra_items: int = 0) -> bool:; symbols: reserve_receive, receive_reserved, has_pending，涉及 `reserve_receive, receive_reserved, has_pending`；`python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +0/-4 (4 lines); hunks: -230,10 +230,6 @@ def with_forced_tokens(self, customized_info: dict, forced:...; symbols: with_forced_tokens, held_req_count, enqueue，涉及 `with_forced_tokens, held_req_count, enqueue`；`python/sglang/kernels/ops/attention/unlimited_ocr_dash/mps.py` modified +0/-1 (1 lines); hunks: -216,7 +216,6 @@ def route_decode(; symbols: route_decode，涉及 `route_decode`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +0/-7 (7 lines); hunks: -215,13 +215,6 @@ def submit(self, source: object, dtype: torch.dtype) -> bool:; symbols: submit, prefetch_items, prefetch_requests
  - `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +0/-5 (5 lines); hunks: -111,11 +111,6 @@ def reserve_receive(self, *, extra_items: int = 0) -> bool:; symbols: reserve_receive, receive_reserved, has_pending
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +0/-4 (4 lines); hunks: -230,10 +230,6 @@ def with_forced_tokens(self, customized_info: dict, forced:...; symbols: with_forced_tokens, held_req_count, enqueue
  - `python/sglang/kernels/ops/attention/unlimited_ocr_dash/mps.py` modified +0/-1 (1 lines); hunks: -216,7 +216,6 @@ def route_decode(; symbols: route_decode
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py
@@ -215,13 +215,6 @@ def submit(self, source: object, dtype: torch.dtype) -> bool:
-    def prefetch_items(self, items: list[object], dtype: torch.dtype) -> None:
-        """Prepare crops from multimodal items before model execution."""
-        self.prefetch_sources(
-            sources=[item.model_specific_data.get("images_crop") for item in items],
-            dtype=dtype,
-        )
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py
@@ -111,11 +111,6 @@ def reserve_receive(self, *, extra_items: int = 0) -> bool:
-    def receive_reserved(self) -> bool:
-        """Return whether a receive reservation is active."""
-        with self.lock:
-            return self.receive_reservation > 0
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -230,10 +230,6 @@ def with_forced_tokens(self, customized_info: dict, forced: List[int]) -> dict:
-    def held_req_count(self) -> int:
-        """Request rows retained windows hold."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +0/-7; `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +0/-5; `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +0/-4; `python/sglang/kernels/ops/attention/unlimited_ocr_dash/mps.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54834 - [Refactor] scheduler: Sample non-speculative overlap steps behind the sampling barrier

- 链接: https://github.com/sgl-project/sglang/pull/54834
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；关联提交 `e9fe51cf4be8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+194/-120，可读 patch 869 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +7/-3 (10 lines); hunks: -211,12 +211,16 @@ def after_forward(; symbols: after_forward, splices_prefill, consume_spliced_prefill, forced_tokens，涉及 `after_forward, splices_prefill, consume_spliced_prefill`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +7/-3 (10 lines); hunks: -211,12 +211,16 @@ def after_forward(; symbols: after_forward, splices_prefill, consume_spliced_prefill, forced_tokens
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -211,12 +211,16 @@ def after_forward(
+    def splices_prefill(self, req: Req) -> bool:
+        """Whether the window's first outputs were spliced in, not sampled."""
+        st = req.uocr_doc
+        return st is not None and st.skip_prefill_append
-        st = req.uocr_doc
-        if st is None or not st.skip_prefill_append:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +7/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`, `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`, `test/registered/vlm/test_unlimited_ocr_server.py`；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7; symbols: TestUnlimitedOCRSpatialMetadata，涉及 `TestUnlimitedOCRSpatialMetadata`；`test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7; symbols: _plan_batches，涉及 `_plan_batches`；`test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: TestUnlimitedOCRServer，涉及 `TestUnlimitedOCRServer`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7; symbols: TestUnlimitedOCRSpatialMetadata
  - `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7; symbols: _plan_batches
  - `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: TestUnlimitedOCRServer
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py
@@ -15,7 +15,7 @@
-register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_cpu_ci(est_time=13, suite="base-a-test-cpu")
diff -- test/registered/unit/models/unlimited_ocr_v2/test_document_split.py
@@ -25,7 +25,7 @@
-register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_cpu_ci(est_time=3, suite="base-a-test-cpu")
diff -- test/registered/vlm/test_unlimited_ocr_server.py
@@ -8,7 +8,7 @@
-register_cuda_ci(est_time=60, stage="extra-a", runner_config="1-gpu-large")
+register_cuda_ci(est_time=89, stage="extra-a", runner_config="1-gpu-large")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +1/-1; `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +1/-1; `test/registered/vlm/test_unlimited_ocr_server.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`, `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`, `test/registered/vlm/test_unlimited_ocr_server.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55873 - [Refactor] layers: Move code that layers import out of model modules

- 状态/时间: merged / 2026-12-07T20:22:48Z

通用注意力组件对模型模块的反向导入造成耦合。重构后根据当前 forward 模式递归解析组合后端，ShortConv 共享实现也移入内核层。更改导入后应对照完整与混合包装器的实际后端，并运行 QSA 与 ShortConv 的基准测试用例。

`return self.full_attn_backend.resolve(forward_mode)` · [改动源码: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`](https://github.com/sgl-project/sglang/blob/7623e374c41fda7de826adc57b8f5ae558e262c4/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py) · [完整补丁 775 行，31 个文件，+110/−165](https://github.com/sgl-project/sglang/pull/55873/files)

### PR #51667 - [Refactor] scheduler: Split SchedulePolicy into per-policy rankers and SchedulePlanner

- 链接: https://github.com/sgl-project/sglang/pull/51667
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`；关联提交 `6be859d32c14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 47 个文件，+1956/-2158，可读 patch 5127 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +4/-2 (6 lines); hunks: -43,7 +43,7; -1015,7 +1015,9 @@ def free_for_admission(self, waiting: List[Req]) -> bool:; symbols: free_for_admission, _admission_need，涉及 `free_for_admission, _admission_need`；`python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` modified +1/-1 (2 lines); hunks: -1,6 +1,6; symbols: UocrPrefillAdder，涉及 `UocrPrefillAdder`；`python/sglang/srt/managers/scheduler_components/prefill_admission.py` renamed +5/-863 (868 lines); hunks: -1,7 +1,6; -11,17 +10,15; symbols: _use_exact_chunk_fill, _ceil_div, estimate_prefill_extend_tile_metrics, CacheAwarePolicy，涉及 `_use_exact_chunk_fill, _ceil_div, estimate_prefill_extend_tile_metrics`；`test/registered/unit/managers/test_scheduler_held_row_admission.py` modified +7/-4 (11 lines); hunks: -13,8 +13,11; -109,12 +112,12 @@ def _scheduler(self, running, final_chunk, waiting, adder_...; symbols: _scheduler，涉及 `_scheduler`。
- 代码 diff 细节:
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +4/-2 (6 lines); hunks: -43,7 +43,7; -1015,7 +1015,9 @@ def free_for_admission(self, waiting: List[Req]) -> bool:; symbols: free_for_admission, _admission_need
  - `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` modified +1/-1 (2 lines); hunks: -1,6 +1,6; symbols: UocrPrefillAdder
  - `python/sglang/srt/managers/scheduler_components/prefill_admission.py` renamed +5/-863 (868 lines); hunks: -1,7 +1,6; -11,17 +10,15; symbols: _use_exact_chunk_fill, _ceil_div, estimate_prefill_extend_tile_metrics, CacheAwarePolicy
  - `test/registered/unit/managers/test_scheduler_held_row_admission.py` modified +7/-4 (11 lines); hunks: -13,8 +13,11; -109,12 +112,12 @@ def _scheduler(self, running, final_chunk, waiting, adder_...; symbols: _scheduler
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py
@@ -43,7 +43,7 @@
-    from sglang.srt.managers.schedule_policy import PrefillAdder
+    from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
@@ -1015,7 +1015,9 @@ def free_for_admission(self, waiting: List[Req]) -> bool:
-        from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS
+        from sglang.srt.managers.scheduler_components.prefill_admission import (
+            CLIP_MAX_NEW_TOKENS,
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/admission.py
@@ -1,6 +1,6 @@
-from sglang.srt.managers.schedule_policy import PrefillAdder
+from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
diff -- python/sglang/srt/managers/scheduler_components/prefill_admission.py
@@ -1,7 +1,6 @@
-import math
@@ -11,17 +10,15 @@
-    get_disagg,
-from sglang.srt.utils import get_bool_env_var, is_gfx95_supported, is_hip
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +4/-2; `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` modified +1/-1; `python/sglang/srt/managers/scheduler_components/prefill_admission.py` renamed +5/-863
  - tests: `test/registered/unit/managers/test_scheduler_held_row_admission.py` modified +7/-4
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/managers/test_scheduler_held_row_admission.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57401 - [Fix] deps: Replace orjson with meteorjson to avoid its unpatched RCE

- 链接: https://github.com/sgl-project/sglang/pull/57401
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`, `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py`；关联提交 `40bb7c23fda8`
- 自动提取（不是人工审计）: GitHub files API，53 个文件，+268/-136，可读补丁 1382 行。

- `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +7/-7 (14 lines); hunks: -30,7 +30,7 @@ class ThinkingMode(str, Enum):; -44,7 +44,7 @@ class ThinkingMode(str, Enum):; symbols: ThinkingMode, normalize_tool_content, parse_tool_call_arguments
- `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +5/-4 (9 lines); hunks: -15,9 +15,9; -42,6 +42,7; symbols: _is_doc_split_context_error
- `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +1/-2 (3 lines); hunks: -6,8 +6,6; -22,6 +20,7

```diff
diff -- python/sglang/srt/entrypoints/openai/serving_chat.py
@@ -30,7 +30,7 @@ class ThinkingMode(str, Enum):
-import orjson
+import meteorjson
@@ -44,7 +44,7 @@ class ThinkingMode(str, Enum):
-from fastapi.responses import ORJSONResponse, Response, StreamingResponse
+from fastapi.responses import Response, StreamingResponse
@@ -161,7 +161,7 @@ class ThinkingMode(str, Enum):
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/chat.py
@@ -15,9 +15,9 @@
+import meteorjson
-import orjson
-from fastapi.responses import ORJSONResponse, StreamingResponse
+from fastapi.responses import StreamingResponse
@@ -42,6 +42,7 @@
+from sglang.srt.utils.json_response import ORJSONResponse
diff -- test/registered/unit/models/unlimited_ocr_v2/test_document_split.py
@@ -6,8 +6,6 @@
```

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- 链接: https://github.com/sgl-project/sglang/pull/54831
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`；关联提交 `4629df29925d`
- 自动提取（不是人工审计）: GitHub files API，128 个文件，+1671/-381，可读补丁 2898 行。

- `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +2/-0 (2 lines); hunks: -3,6 +3,8 @@ title: Unlimited-OCR-2
- `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +2/-0 (2 lines); hunks: -2,6 +2,8

```diff
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx
@@ -3,6 +3,8 @@ title: Unlimited-OCR-2
+use_cases: [ocr]
+capabilities: [vlm, mllm, text-recognition, document-parsing]
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx
@@ -2,6 +2,8 @@
+use_cases: [ocr]
+capabilities: [vlm, mllm, text-recognition, document-parsing]
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +3/-1 (4 lines); hunks: -4,9 +4,11 @@ description: "Deploy Baidu Unlimited-OCR-2 with SGLang for mult...
- `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +3/-1 (4 lines); hunks: -3,9 +3,11 @@ title: Unlimited-OCR

```diff
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx
@@ -4,9 +4,11 @@ description: "Deploy Baidu Unlimited-OCR-2 with SGLang for multi-page and book-l
-capabilities: [vlm, mllm, text-recognition, document-parsing]
+capabilities: [vlm, mllm, text-recognition, document-parsing, moe]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx
@@ -3,9 +3,11 @@ title: Unlimited-OCR
-capabilities: [vlm, mllm, text-recognition, document-parsing]
+capabilities: [vlm, mllm, text-recognition, document-parsing, moe]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
```

### PR #57119 - [Feat] scheduler: Skip the unfinished chunked prefill for a pass while other requests are admitted

- 链接: https://github.com/sgl-project/sglang/pull/57119
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`；关联提交 `2f0861ab7f28`
- 自动提取（不是人工审计）: GitHub files API，18 个文件，+362/-186，可读补丁 1217 行。

- `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` modified +1/-1 (2 lines); hunks: -12,7 +12,7 @@ def should_defer(self, req) -> bool:; symbols: should_defer, batch_is_full_after_rejection
- `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +1/-1 (2 lines); hunks: -1083,7 +1083,7 @@ def on_no_token(; symbols: on_no_token
- `python/sglang/srt/managers/scheduler_components/prefill_admission.py` modified +112/-79 (191 lines); hunks: -49,6 +49,7; -273,7 +274,6 @@ def __init__(; symbols: __init__, _admitted_decode_tokens, _admit, rem_total_tokens
- `test/registered/unit/managers/test_scheduler_held_row_admission.py` modified +6/-4 (10 lines); hunks: -72,19 +72,21 @@ class _Adder(PrefillAdder):; -109,7 +111,7 @@ def _scheduler(self, running, final_chunk, waiting, adder_cl...; symbols: _Adder, __init__, add_chunked_req, budget_state

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/admission.py
@@ -12,7 +12,7 @@ def should_defer(self, req) -> bool:
-            nothing_running=self.running_batch.is_empty() and not self.can_run_list,
+            nothing_running=self.running_batch.is_empty() and not self.counted_reqs,
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py
@@ -1083,7 +1083,7 @@ def on_no_token(
-        if has_reuse and nothing_running and not adder.can_run_list:
+        if has_reuse and nothing_running and not adder.counted_reqs:
diff -- python/sglang/srt/managers/scheduler_components/prefill_admission.py
@@ -49,6 +49,7 @@
+    Tuple,
@@ -273,7 +274,6 @@ def __init__(
-        self.chunked_req_limit: Optional[int] = None
@@ -290,22 +290,26 @@ def __init__(
-        if self.rem_chunk_tokens is not None:
+        if self.has_chunk_budget:
diff -- test/registered/unit/managers/test_scheduler_held_row_admission.py
@@ -72,19 +72,21 @@ class _Adder(PrefillAdder):
```

### PR #59225 - [Doc] docs: Polish site-wide layout, accessibility, icons, and configs

- 链接: https://github.com/sgl-project/sglang/pull/59225
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`；关联提交 `5c9fe937312f`
- 自动提取（不是人工审计）: GitHub files API，129 个文件，+2562/-1586，可读补丁 8848 行。

- `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +4/-4 (8 lines); hunks: -183,22 +183,22 @@ Pass `images_config.image_mode` per request; when it is om...

```diff
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx
@@ -183,22 +183,22 @@ Pass `images_config.image_mode` per request; when it is omitted SGLang uses `gun
-      <td style={{padding: "9px 12px"}}><code>--uocr-doc-page-window</code></td>
+      <td style={{padding: "9px 12px"}}><code>{"--uocr-doc-page-window"}</code></td>
-      <td style={{padding: "9px 12px"}}><code>--uocr-doc-page-window</code></td>
+      <td style={{padding: "9px 12px"}}><code>{"--uocr-doc-page-window"}</code></td>
-      <td style={{padding: "9px 12px"}}><code>--uocr-doc-page-window</code></td>
+      <td style={{padding: "9px 12px"}}><code>{"--uocr-doc-page-window"}</code></td>
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- 链接: https://github.com/sgl-project/sglang/pull/58324
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx`, `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx`, `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx`, `docs/src/snippets/configs/baidu/unlimited-ocr.jsx`；关联提交 `7ee124b5277c`
- 自动提取（不是人工审计）: GitHub files API，57 个文件，+158/-136，可读补丁 846 行。

- `docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx` modified +7/-7 (14 lines); hunks: -52,13 +52,13 @@ export const config = {
- `docs/src/snippets/configs/baidu/unlimited-ocr.jsx` modified +1/-1 (2 lines); hunks: -43,7 +43,7 @@ export const config = {
- `docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx` modified +1/-1 (2 lines); hunks: -37,7 +37,7 @@ Then run the **Python** output of the command panel below in t...
- `docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx` modified +1/-1 (2 lines); hunks: -37,7 +37,7 @@ Then run the **Python** output of the command panel below in t...
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/src/snippets/configs/baidu/unlimited-ocr-2.jsx
@@ -52,13 +52,13 @@ export const config = {
-    l20: "lmsysorg/sglang:dev",
-    h100: "lmsysorg/sglang:dev",
-    h200: "lmsysorg/sglang:dev",
-    b200: "lmsysorg/sglang:dev",
-    b300: "lmsysorg/sglang:dev",
-    gb200: "lmsysorg/sglang:dev",
diff -- docs/src/snippets/configs/baidu/unlimited-ocr.jsx
@@ -43,7 +43,7 @@ export const config = {
-    h100: "lmsysorg/sglang:dev",
+    h100: "lmsysorg/sglang-nightly:dev",
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx
@@ -37,7 +37,7 @@ Then run the **Python** output of the command panel below in that environment.
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
diff -- docs/cookbook/autoregressive/Baidu/Unlimited-OCR.mdx
@@ -37,7 +37,7 @@ Then run the **Python** output of the command panel below in that environment.
```

### PR #44129 - [Fix] mm: encode a multimodal item once per request in chunked prefill

- 链接: https://github.com/sgl-project/sglang/pull/44129
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`；关联提交 `dcabb66b5c61`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+630/-62，可读补丁 1143 行。

- `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +7/-4 (11 lines); hunks: -13,7 +13,7; -89,7 +89,7 @@ class EarlyEmbeddings(PrefetchedEmbeddingFunc):; symbols: EarlyEmbeddings, __init__, prefetched, holds_for

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py
@@ -13,7 +13,7 @@
-from typing import TYPE_CHECKING, Callable, Dict, List, Optional
+from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Set
@@ -89,7 +89,7 @@ class EarlyEmbeddings(PrefetchedEmbeddingFunc):
-        self._owned: Dict[str, List[bytes]] = {}
+        self._owned: Dict[str, Set[bytes]] = {}
@@ -107,6 +107,9 @@ def prefetched(
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- 链接: https://github.com/sgl-project/sglang/pull/59086
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr.py`, `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py`；关联提交 `38aa6c343b0e`
- 自动提取（不是人工审计）: GitHub files API，331 个文件，+7634/-15000，可读补丁 36306 行。

- `python/sglang/srt/configs/unlimited_ocr.py` modified +4/-38 (42 lines); hunks: -20,8 +20,9; -52,42 +53,7 @@ def dynamic_preprocess(; symbols: dynamic_preprocess
- `python/sglang/srt/models/unlimited_ocr.py` modified +2/-26 (28 lines); hunks: -20,6 +20,7; -364,32 +365,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: load_weights, post_load_weights
- `test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py` modified +14/-21 (35 lines); hunks: -51,10 +51,9 @@ def _decode_inputs(width, seq_lens, dql, density, gen):; -75,6 +74,15 @@ def _decode_reference(idx_q, k_bar, bt, seq, allow, width, dq...; symbols: _decode_inputs, _decode_reference, _route_reference

```diff
diff -- python/sglang/srt/configs/unlimited_ocr.py
@@ -20,8 +20,9 @@
-    crop_image,
-    find_closest_aspect_ratio,
+)
+from sglang.srt.configs.deepseek_ocr import dynamic_preprocess as _dynamic_preprocess
+from sglang.srt.configs.deepseek_ocr import (
@@ -52,42 +53,7 @@ def dynamic_preprocess(
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -20,6 +20,7 @@
+    _process_ocr_amx_weights,
@@ -364,32 +365,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
-            from sglang.srt.layers.amx_utils import _amx_process_weight_after_loading
-            layer_ids = int(self.config.num_hidden_layers)
-            first_k_dense_replace_id = (
-                self.config.first_k_dense_replace
diff -- test/registered/kernels/ops/attention/test_unlimited_ocr_dash_route.py
@@ -51,10 +51,9 @@ def _decode_inputs(width, seq_lens, dql, density, gen):
```

### PR #57203 - [Fix] unlimited_ocr: handle batched image requests with different crop counts

- 链接: https://github.com/sgl-project/sglang/pull/57203
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2.py`, `test/manual/models/test_unlimited_ocr_mixed_crops.py`；关联提交 `7b8c4a1629ff`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+103/-11，可读补丁 129 行。

- `test/manual/models/test_unlimited_ocr_mixed_crops.py` added +96/-0 (96 lines); hunks: -0,0 +1,96; symbols: _make_item, _make_model, encode, TestUnlimitedOCRMixedCrops
- `python/sglang/srt/models/unlimited_ocr_v2.py` modified +0/-11 (11 lines); hunks: -398,17 +398,6 @@ def _encode_ocr1_features(self, images: torch.Tensor) -> to...; symbols: _encode_ocr1_features, _process_image_input
- `python/sglang/srt/models/unlimited_ocr.py` modified +7/-0 (7 lines); hunks: -232,6 +232,13 @@ def _stack_crop_inputs(; symbols: _stack_crop_inputs, _process_image_input

```diff
diff -- test/manual/models/test_unlimited_ocr_mixed_crops.py
@@ -0,0 +1,96 @@
+"""Regression test for the Unlimited-OCR mixed-crop batch crash.
+Two image requests with different numbers of local crops scheduled into the same
+prefill batch reached ``torch.stack`` in ``_stack_crop_inputs`` with tensors of
+different sizes ("stack expects each tensor to be equal size, but got
+[1, 20, 3, 640, 640] at entry 0 and [1, 12, 3, 640, 640] at entry 1"), which
+killed the scheduler. ``_process_image_input`` must encode such items
diff -- python/sglang/srt/models/unlimited_ocr_v2.py
@@ -398,17 +398,6 @@ def _encode_ocr1_features(self, images: torch.Tensor) -> torch.Tensor:
-    def _process_image_input(self, mm_items: List[MultimodalDataItem]) -> torch.Tensor:
-        """Batch matching crop geometries; encode mixed geometries separately."""
-        if (
-            len(mm_items) == 1
-            or len({tuple(item.images_crop.shape) for item in mm_items}) == 1
-        ):
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -232,6 +232,13 @@ def _stack_crop_inputs(
```

### PR #60049 - [Refactor] scheduler: Scope provisional prefix matches to prefill admission

- 链接: https://github.com/sgl-project/sglang/pull/60049
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py`；关联提交 `bbe2dfa26391`
- 自动提取（不是人工审计）: GitHub files API，27 个文件，+858/-443，可读补丁 2210 行。

- `python/sglang/srt/models/unlimited_ocr_v2_support/admission.py` modified +2/-2 (4 lines); hunks: -15,8 +15,8 @@ def should_defer(self, req) -> bool:; symbols: should_defer, batch_is_full_after_rejection, batch_is_full_after_no_token
- `python/sglang/srt/managers/scheduler_components/prefill_admission.py` modified +39/-15 (54 lines); hunks: -3,6 +3,8; -153,6 +155,29 @@ class AddReqResult(Enum):; symbols: AddReqResult, PrefillOutcome, __post_init__, _PrefillAdmission
- `test/registered/unit/managers/test_scheduler_held_row_admission.py` modified +5/-4 (9 lines); hunks: -14,13 +14,15; -86,7 +88,7 @@ def budget_state(self):; symbols: budget_state, add_one_req, _BatchBuilt, _scheduler

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/admission.py
@@ -15,8 +15,8 @@ def should_defer(self, req) -> bool:
-    def batch_is_full_after_rejection(self, req) -> bool:
-        full = super().batch_is_full_after_rejection(req)
+    def batch_is_full_after_no_token(self, req) -> bool:
+        full = super().batch_is_full_after_no_token(req)
diff -- python/sglang/srt/managers/scheduler_components/prefill_admission.py
@@ -3,6 +3,8 @@
+import msgspec
@@ -153,6 +155,29 @@ class AddReqResult(Enum):
+class PrefillOutcome(msgspec.Struct, frozen=True, kw_only=True):
+    """A request can be admitted even when its verdict stops the scan."""
+    admitted: bool
+    scan_verdict: AddReqResult
diff -- test/registered/unit/managers/test_scheduler_held_row_admission.py
@@ -14,13 +14,15 @@
+    PrefillOutcome,
+from sglang.srt.mem_cache.radix_cache import RadixCache
```

### PR #58572 - [Feat] mm: Bound the /dev/shm bytes in-flight multimodal features hold

- 链接: https://github.com/sgl-project/sglang/pull/58572
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`；关联提交 `bc93f205a0b3`
- 自动提取（不是人工审计）: GitHub files API，15 个文件，+2517/-89，可读补丁 3115 行。

- `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +12/-1 (13 lines); hunks: -36,6 +36,7; -916,7 +917,11 @@ async def _handle_split_document(self, request, raw_request...; symbols: _handle_split_document

```diff
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/chat.py
@@ -36,6 +36,7 @@
+from sglang.srt.managers.tokenizer_manager import TokenizerManager
@@ -916,7 +917,11 @@ async def _handle_split_document(self, request, raw_request, plan, *, doc_reuse_
+                expected_predecessor = None
+                    if isinstance(self._tokenizer_manager, TokenizerManager):
+                        self._tokenizer_manager.expect_predecessor_dispatch(sub_rid)
+                        expected_predecessor = sub_rid
```

### PR #60271 - [Refactor] env: Remove redundant runtime switches and unused private arguments

- 链接: https://github.com/sgl-project/sglang/pull/60271
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py`, `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py` 等 8 个文件；关联提交 `2bc4165345a5`
- 自动提取（不是人工审计）: GitHub files API，321 个文件，+1749/-2781，可读补丁 11192 行。

- `test/registered/unit/models/unlimited_ocr_v2/test_document_split.py` modified +30/-36 (66 lines); hunks: -458,26 +458,23 @@ async def generate_request(adapted, raw_request):; -513,24 +510,21 @@ async def handle_window(sub, raw_request):; symbols: generate_request, handle_window
- `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` modified +10/-21 (31 lines); hunks: -23,13 +23,6; -67,14 +60,11 @@ class PinnedSlot(msgspec.Struct):; symbols: CropTransferConfig, CropSignature, PinnedSlot, _read_config
- `python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py` modified +8/-10 (18 lines); hunks: -63,6 +63,7 @@ def __init__(; -71,14 +72,7 @@ def __init__(; symbols: __init__, create_async_shm_materializer
- `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +13/-1 (14 lines); hunks: -93,11 +93,23 @@ def test_split_pages_pickle_only_their_own_crops(self):; symbols: test_split_pages_pickle_only_their_own_crops, TestUnlimitedOCRCropTransfer, _transfer, test_zero_budget_skips_the_worker
- `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` modified +2/-9 (11 lines); hunks: -35,7 +35,6; -885,9 +884,6 @@ async def _handle_split_document(self, request, raw_request,...; symbols: _handle_split_document, _split_document_stream
- `test/registered/unit/models/test_unlimited_ocr_crop_transfer_mps.py` modified +2/-2 (4 lines); hunks: -20,7 +20,7 @@ class TestUocrCropTransferMps(CustomTestCase):; -40,7 +40,7 @@ def test_prefetch_stages_host_crops_beside_mps_work(self):; symbols: TestUocrCropTransferMps, test_prefetch_stages_host_crops_beside_mps_work, test_stack_without_prefetch_returns_usable_mps_tensor
- `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +0/-2 (2 lines); hunks: -226,8 +226,6 @@ def park(self, req: Req) -> bool:; symbols: park
- `test/registered/unit/models/test_unlimited_ocr_crop_transfer_cuda.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: UnlimitedOcrCropTransferCudaTest, test_repeated_pinned_reuse_preserves_bytes

```diff
diff -- test/registered/unit/models/unlimited_ocr_v2/test_document_split.py
@@ -458,26 +458,23 @@ async def generate_request(adapted, raw_request):
-            with serving_chat_doc_split.envs.SGLANG_ENABLE_UOCR_DOC_PREFETCH.override(
-                True
-            ):
-                stream = splitter._split_document_stream(
-                    _document_request(2, stream=True),
-                    None,
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py
@@ -23,13 +23,6 @@
-class CropTransferConfig(msgspec.Struct, frozen=True):
-    """Store resolved crop-transfer switches and resource limits."""
-    enabled: bool
-    max_bytes: int
@@ -67,14 +60,11 @@ class PinnedSlot(msgspec.Struct):
-def _read_config() -> CropTransferConfig:
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/async_shm.py
@@ -63,6 +63,7 @@ def __init__(
```

### PR #61346 - [CI] test: Trim anti-pattern and niche-hardware CPU unit tests

- 链接: https://github.com/sgl-project/sglang/pull/61346
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`；关联提交 `27f76d59c592`
- 自动提取（不是人工审计）: GitHub files API，211 个文件，+319/-16945，可读补丁 20857 行。

- `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +0/-77 (77 lines); hunks: -1,13 +1,9; -18,79 +14,6; symbols: TestUnlimitedOCRSpatialMetadata, test_mixed_crop_pages_keep_their_own_tiles_and_ignore_padding, encode, TestUnlimitedOCRPageSlices

```diff
diff -- test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py
@@ -1,13 +1,9 @@
-import pickle
-from sglang.srt.models.unlimited_ocr_v2 import (
-    UnlimitedOCRV2ForCausalLM,
-)
@@ -18,79 +14,6 @@
-class TestUnlimitedOCRSpatialMetadata(CustomTestCase):
```

### PR #58844 - [Refactor] multimodal: Share vision and weight loading across DeepSeek-OCR and Unlimited-OCR

- 链接: https://github.com/sgl-project/sglang/pull/58844
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/unlimited_ocr.py`, `python/sglang/srt/models/unlimited_ocr_v2.py`, `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py`；关联提交 `fea781baba50`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+263/-549，可读补丁 968 行。

- `python/sglang/srt/models/unlimited_ocr.py` modified +8/-262 (270 lines); hunks: -1,89 +1,27; -101,53 +39,6 @@ def is_prefill_aware_swa(self) -> bool:; symbols: UnlimitedOCRForCausalLM, __init__, _build_language_model, is_prefill_aware_swa
- `python/sglang/srt/models/unlimited_ocr_v2.py` modified +10/-40 (50 lines); hunks: -31,7 +31,6; -504,14 +503,15 @@ def forward(; symbols: forward, load_weights, _rewrite_v2_names, _lm_prefix
- `test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py` modified +49/-0 (49 lines); hunks: -3,7 +3,10; -14,6 +17,52; symbols: TestUnlimitedOCRSpatialMetadata, test_crop_limits_and_reading_order, TestUnlimitedOCRWeights, test_only_v1_fuses_qkv

```diff
diff -- python/sglang/srt/models/unlimited_ocr.py
@@ -1,89 +1,27 @@
-"""Standalone UNLIMITED-OCR model (SAM + CLIP vision encoders, Deepseek backbone)."""
+"""Unlimited-OCR with SAM + CLIP vision encoders and prefill-aware SWA."""
-import logging
-from array import array
-from typing import Iterable, List, Optional, Set, Tuple, TypeAlias, Union
+from typing import List, Optional, Tuple
diff -- python/sglang/srt/models/unlimited_ocr_v2.py
@@ -31,7 +31,6 @@
-from sglang.srt.model_loader.weight_utils import default_weight_loader
@@ -504,14 +503,15 @@ def forward(
+    # DASH attention keeps separate Q/K/V; only the MLP is fused.
+    _stacked_params_mapping = (
+        (".gate_up_proj", ".gate_proj", 0),
+        (".gate_up_proj", ".up_proj", 1),
diff -- test/registered/unit/models/test_unlimited_ocr_spatial_metadata.py
@@ -3,7 +3,10 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
