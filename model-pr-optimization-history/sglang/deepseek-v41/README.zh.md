# SGLang DeepSeek V4.1 模型 PR 优化历史

## 2026-12-12 · mHC 层间引用为什么会让下一次权重更新找不到参数

[PR #55930](https://github.com/sgl-project/sglang/pull/55930) 于 2026-12-11 10:46:28 UTC 合入。
完整阅读了 `377d9dd8a0b892da24b8db79ee8c4b3ad761a90f` 的 73 行 diff，2 个文件，+41/−3。
这个问题发生在非 CUDA 的解码器路径。首次加载成功，下一次更新权重时仍可能失败。

[加载逻辑](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/srt/models/deepseek_v4.py#L5594-L5599)刷新 mHC 归一化权重缓存后，按顺序连接相邻的平台层。前一层在边界处需要读取后一层的归一化和注意力状态。直接赋值会触发 `nn.Module` 的子模块注册。随后 PyTorch 先经第 0 层访问第 1 层，参数去重后，原来的 `1.weight` 就从名称字典中消失了。

- [deepseek_v4_platform_stage.py](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/srt/models/deepseek_v4_platform_stage.py#L117-L127)（+8/−3）用 `object.__setattr__(self, "_next_layer", next_layer)` 保存普通引用。关闭跨子层处理时仍提前返回。后继类型不匹配或启用 Engram 时会清空引用。
- [test_deepseek_v4_platform_dispatch.py](https://github.com/sgl-project/sglang/blob/377d9dd8a0b892da24b8db79ee8c4b3ad761a90f/test/registered/unit/models/test_deepseek_v4_platform_dispatch.py)（+33）连续绑定三层两次，同时核对名称和参数对象，并验证断开链接。

**本地 CPU 复现。** 在 PyTorch 2.15.0 中提取两版 `bind_next`，分别连接三个各含一个参数的模块。
[32e022c79f](https://github.com/sgl-project/sglang/commit/32e022c79f5d6bb8e0267781dd52f13e18b65dd4) 的第二个键为 `0._next_layer.weight`。
`c062b3f132ff` 两轮均得到 `0.weight`、`1.weight`、`2.weight`，对应参数对象保持不变。验证范围是模块注册机制，未执行完整模型的重载或设备推理。

## 12 月 6 日 dispatch 核对

本次审阅的 [PR #48456](https://github.com/sgl-project/sglang/pull/48456) 详见下方对应的 PR 卡片。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` | [#38802](https://github.com/sgl-project/sglang/pull/38802), [#42726](https://github.com/sgl-project/sglang/pull/42726), [#45729](https://github.com/sgl-project/sglang/pull/45729), [#51074](https://github.com/sgl-project/sglang/pull/51074), [#56186](https://github.com/sgl-project/sglang/pull/56186) |
| `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` | [#38802](https://github.com/sgl-project/sglang/pull/38802), [#38839](https://github.com/sgl-project/sglang/pull/38839), [#38844](https://github.com/sgl-project/sglang/pull/38844), [#39929](https://github.com/sgl-project/sglang/pull/39929), [#41308](https://github.com/sgl-project/sglang/pull/41308), [#42726](https://github.com/sgl-project/sglang/pull/42726), [#42847](https://github.com/sgl-project/sglang/pull/42847), [#44368](https://github.com/sgl-project/sglang/pull/44368), [#44403](https://github.com/sgl-project/sglang/pull/44403), [#44848](https://github.com/sgl-project/sglang/pull/44848), [#44850](https://github.com/sgl-project/sglang/pull/44850), [#44903](https://github.com/sgl-project/sglang/pull/44903), ... (29 total) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash.mdx` | [#51074](https://github.com/sgl-project/sglang/pull/51074) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_pro.mdx` | 未匹配到收录的 PR |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx` | [#45554](https://github.com/sgl-project/sglang/pull/45554), [#54661](https://github.com/sgl-project/sglang/pull/54661) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx` | [#45554](https://github.com/sgl-project/sglang/pull/45554), [#51074](https://github.com/sgl-project/sglang/pull/51074) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_pro.mdx` | 未匹配到收录的 PR |
| `docs/scripts/tests/deepseek-v4_1-playground.test.mjs` | [#56062](https://github.com/sgl-project/sglang/pull/56062), [#56186](https://github.com/sgl-project/sglang/pull/56186), [#58774](https://github.com/sgl-project/sglang/pull/58774) |
| `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` | [#42726](https://github.com/sgl-project/sglang/pull/42726), [#43083](https://github.com/sgl-project/sglang/pull/43083), [#43799](https://github.com/sgl-project/sglang/pull/43799), [#43983](https://github.com/sgl-project/sglang/pull/43983), [#44654](https://github.com/sgl-project/sglang/pull/44654), [#44712](https://github.com/sgl-project/sglang/pull/44712) |
| `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx` | [#56967](https://github.com/sgl-project/sglang/pull/56967), [#60833](https://github.com/sgl-project/sglang/pull/60833) |
| `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` | [#42726](https://github.com/sgl-project/sglang/pull/42726), [#43083](https://github.com/sgl-project/sglang/pull/43083), [#43799](https://github.com/sgl-project/sglang/pull/43799), [#43983](https://github.com/sgl-project/sglang/pull/43983), [#44654](https://github.com/sgl-project/sglang/pull/44654), [#44712](https://github.com/sgl-project/sglang/pull/44712), [#45495](https://github.com/sgl-project/sglang/pull/45495), [#55336](https://github.com/sgl-project/sglang/pull/55336), [#58241](https://github.com/sgl-project/sglang/pull/58241) |
| `docs/src/snippets/configs/deepseek-ai/deepseek-v4-benchmarks.jsx` | 未匹配到收录的 PR |
| `docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx` | [#51074](https://github.com/sgl-project/sglang/pull/51074), [#56186](https://github.com/sgl-project/sglang/pull/56186) |
| `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` | [#38798](https://github.com/sgl-project/sglang/pull/38798), [#38802](https://github.com/sgl-project/sglang/pull/38802), [#38839](https://github.com/sgl-project/sglang/pull/38839), [#38844](https://github.com/sgl-project/sglang/pull/38844), [#38861](https://github.com/sgl-project/sglang/pull/38861), [#41308](https://github.com/sgl-project/sglang/pull/41308), [#42847](https://github.com/sgl-project/sglang/pull/42847), [#44368](https://github.com/sgl-project/sglang/pull/44368), [#44403](https://github.com/sgl-project/sglang/pull/44403), [#44848](https://github.com/sgl-project/sglang/pull/44848), [#44903](https://github.com/sgl-project/sglang/pull/44903), [#44937](https://github.com/sgl-project/sglang/pull/44937), ... (21 total) |
| `examples/runtime/deepseek_v4/benchmark_deepseek_5090.py` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4-Flash-0731.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4-Flash-Vision-Exp.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4-Flash.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4-Pro-0813.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4-Pro.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4.1-Flash-1017.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4.1-Flash-1214.json` | [#58108](https://github.com/sgl-project/sglang/pull/58108) |
| `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4.1-Flash.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/nvidia--DeepSeek-V4-Flash-0731-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/nvidia--DeepSeek-V4-Flash-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/nvidia--DeepSeek-V4-Pro-0813-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/nvidia--DeepSeek-V4-Pro-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/sgl-project--DeepSeek-V4-Flash-FP8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/sgl-project--DeepSeek-V4-Pro-FP8.json` | 未匹配到收录的 PR |
| `python/sglang/kernels/aot/csrc/elementwise/deepseek_v4_topk.cu` | [#41020](https://github.com/sgl-project/sglang/pull/41020) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh` | [#39648](https://github.com/sgl-project/sglang/pull/39648), [#44051](https://github.com/sgl-project/sglang/pull/44051) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh` | [#39652](https://github.com/sgl-project/sglang/pull/39652), [#41019](https://github.com/sgl-project/sglang/pull/41019), [#41603](https://github.com/sgl-project/sglang/pull/41603), [#45893](https://github.com/sgl-project/sglang/pull/45893) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/c128_online_v2.cuh` | [#44690](https://github.com/sgl-project/sglang/pull/44690) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/c128_v2.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh` | [#39652](https://github.com/sgl-project/sglang/pull/39652), [#41603](https://github.com/sgl-project/sglang/pull/41603), [#41660](https://github.com/sgl-project/sglang/pull/41660), [#45893](https://github.com/sgl-project/sglang/pull/45893) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/c4_v2.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/c_plan.cuh` | [#39652](https://github.com/sgl-project/sglang/pull/39652) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/candidate_block_table.cuh` | [#39648](https://github.com/sgl-project/sglang/pull/39648), [#44403](https://github.com/sgl-project/sglang/pull/44403) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh` | [#39646](https://github.com/sgl-project/sglang/pull/39646), [#45893](https://github.com/sgl-project/sglang/pull/45893) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` | [#39656](https://github.com/sgl-project/sglang/pull/39656), [#41019](https://github.com/sgl-project/sglang/pull/41019), [#48733](https://github.com/sgl-project/sglang/pull/48733) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope_hip.cuh` | [#41019](https://github.com/sgl-project/sglang/pull/41019) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/fp8_cvt.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/fp8_wo_a_group_major_quant.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/fused_norm_rope.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/fused_norm_rope_v2.cuh` | [#39652](https://github.com/sgl-project/sglang/pull/39652) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/hash_topk.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` | [#39652](https://github.com/sgl-project/sglang/pull/39652), [#41019](https://github.com/sgl-project/sglang/pull/41019), [#41657](https://github.com/sgl-project/sglang/pull/41657), [#45934](https://github.com/sgl-project/sglang/pull/45934), [#46236](https://github.com/sgl-project/sglang/pull/46236) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh` | [#43262](https://github.com/sgl-project/sglang/pull/43262), [#44690](https://github.com/sgl-project/sglang/pull/44690) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_boundary_gfx95.cuh` | [#41021](https://github.com/sgl-project/sglang/pull/41021) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_mix_sinkhorn_sm103.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` | [#46088](https://github.com/sgl-project/sglang/pull/46088), [#47949](https://github.com/sgl-project/sglang/pull/47949), [#49262](https://github.com/sgl-project/sglang/pull/49262) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh` | [#39704](https://github.com/sgl-project/sglang/pull/39704) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_sm103.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/mxfp8_gemv_gfx95.cuh` | [#41018](https://github.com/sgl-project/sglang/pull/41018) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/online_c128_mtp.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/paged_mqa_metadata.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/rope.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/silu_and_mul_masked_post_quant.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/deepseek_v4/store.cuh` | [#39652](https://github.com/sgl-project/sglang/pull/39652), [#41019](https://github.com/sgl-project/sglang/pull/41019), [#45893](https://github.com/sgl-project/sglang/pull/45893) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh` | [#39648](https://github.com/sgl-project/sglang/pull/39648) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh` | [#39648](https://github.com/sgl-project/sglang/pull/39648) |
| `python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh` | [#39957](https://github.com/sgl-project/sglang/pull/39957), [#43838](https://github.com/sgl-project/sglang/pull/43838) |
| `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/compress_v2.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/fp4_utils.cuh` | [#39652](https://github.com/sgl-project/sglang/pull/39652), [#41019](https://github.com/sgl-project/sglang/pull/41019), [#45112](https://github.com/sgl-project/sglang/pull/45112) |
| `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/fp8_utils.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` | [#39652](https://github.com/sgl-project/sglang/pull/39652), [#41019](https://github.com/sgl-project/sglang/pull/41019), [#41603](https://github.com/sgl-project/sglang/pull/41603), [#44690](https://github.com/sgl-project/sglang/pull/44690), [#45893](https://github.com/sgl-project/sglang/pull/45893), [#55624](https://github.com/sgl-project/sglang/pull/55624) |
| `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kvcacheio.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh` | [#39648](https://github.com/sgl-project/sglang/pull/39648) |
| `python/sglang/kernels/ops/kvcache/dsv41_window_layout.py` | [#45726](https://github.com/sgl-project/sglang/pull/45726) |
| `python/sglang/kernels/plugin_kernels/nvidia/deepseek_v41/__init__.py` | [#54707](https://github.com/sgl-project/sglang/pull/54707) |
| `python/sglang/kernels/plugin_kernels/nvidia/deepseek_v41/mxfp8.py` | [#54707](https://github.com/sgl-project/sglang/pull/54707) |
| `python/sglang/srt/arg_groups/deepseek_v4_hook.py` | [#38798](https://github.com/sgl-project/sglang/pull/38798), [#40177](https://github.com/sgl-project/sglang/pull/40177), [#40323](https://github.com/sgl-project/sglang/pull/40323), [#41308](https://github.com/sgl-project/sglang/pull/41308), [#41603](https://github.com/sgl-project/sglang/pull/41603), [#42457](https://github.com/sgl-project/sglang/pull/42457), [#43077](https://github.com/sgl-project/sglang/pull/43077), [#43733](https://github.com/sgl-project/sglang/pull/43733), [#43734](https://github.com/sgl-project/sglang/pull/43734), [#43736](https://github.com/sgl-project/sglang/pull/43736), [#43812](https://github.com/sgl-project/sglang/pull/43812), [#43813](https://github.com/sgl-project/sglang/pull/43813), ... (41 total) |
| `python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py` | [#38798](https://github.com/sgl-project/sglang/pull/38798), [#52593](https://github.com/sgl-project/sglang/pull/52593) |
| `python/sglang/srt/configs/deepseek_v4.py` | [#38798](https://github.com/sgl-project/sglang/pull/38798) |
| `python/sglang/srt/configs/deepseek_v41.py` | [#38798](https://github.com/sgl-project/sglang/pull/38798) |
| `python/sglang/srt/function_call/deepseekv41_detector.py` | [#39026](https://github.com/sgl-project/sglang/pull/39026), [#39665](https://github.com/sgl-project/sglang/pull/39665), [#46219](https://github.com/sgl-project/sglang/pull/46219) |
| `python/sglang/srt/layers/attention/deepseek_v4_backend.py` | [#38798](https://github.com/sgl-project/sglang/pull/38798), [#38947](https://github.com/sgl-project/sglang/pull/38947), [#39704](https://github.com/sgl-project/sglang/pull/39704), [#40217](https://github.com/sgl-project/sglang/pull/40217), [#40323](https://github.com/sgl-project/sglang/pull/40323), [#40333](https://github.com/sgl-project/sglang/pull/40333), [#40352](https://github.com/sgl-project/sglang/pull/40352), [#40421](https://github.com/sgl-project/sglang/pull/40421), [#40637](https://github.com/sgl-project/sglang/pull/40637), [#41125](https://github.com/sgl-project/sglang/pull/41125), [#41291](https://github.com/sgl-project/sglang/pull/41291), [#41303](https://github.com/sgl-project/sglang/pull/41303), ... (68 total) |
| `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` | [#38947](https://github.com/sgl-project/sglang/pull/38947), [#41303](https://github.com/sgl-project/sglang/pull/41303), [#41308](https://github.com/sgl-project/sglang/pull/41308), [#42014](https://github.com/sgl-project/sglang/pull/42014), [#42017](https://github.com/sgl-project/sglang/pull/42017), [#42570](https://github.com/sgl-project/sglang/pull/42570), [#42901](https://github.com/sgl-project/sglang/pull/42901), [#43733](https://github.com/sgl-project/sglang/pull/43733), [#43921](https://github.com/sgl-project/sglang/pull/43921), [#44850](https://github.com/sgl-project/sglang/pull/44850), [#44948](https://github.com/sgl-project/sglang/pull/44948), [#45112](https://github.com/sgl-project/sglang/pull/45112), ... (27 total) |
| `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` | [#43922](https://github.com/sgl-project/sglang/pull/43922), [#45893](https://github.com/sgl-project/sglang/pull/45893), [#46062](https://github.com/sgl-project/sglang/pull/46062) |
| `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` | [#41603](https://github.com/sgl-project/sglang/pull/41603), [#43922](https://github.com/sgl-project/sglang/pull/43922), [#44326](https://github.com/sgl-project/sglang/pull/44326) |
| ... | 122 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 267
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 267
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-09-10 | [#38802](https://github.com/sgl-project/sglang/pull/38802) | merged | Add DeepSeek-V4.1 Flash cookbook | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` |
| 2026-09-10 | [#38839](https://github.com/sgl-project/sglang/pull/38839) | merged | Fix the DeepSeek-V4.1 reasoning example and make every NVIDIA cell start | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-09-10 | [#38844](https://github.com/sgl-project/sglang/pull/38844) | merged | [Cookbook] DeepSeek-V4.1: add the HiCache L2 knob to the Playground | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-09-10 | [#38861](https://github.com/sgl-project/sglang/pull/38861) | merged | Make the remaining DeepSeek-V4.1 NVIDIA cells start | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` |
| 2026-09-10 | [#38947](https://github.com/sgl-project/sglang/pull/38947) | merged | [Refactor] Clarify DeepSeek V4 metadata names for V4.1 | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-09-16 | [#39646](https://github.com/sgl-project/sglang/pull/39646) | merged | dsv4.1: standalone kernels and Python wrappers | `python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh` |
| 2026-09-16 | [#39648](https://github.com/sgl-project/sglang/pull/39648) | merged | dsv4.1: Top-k kernels and candidate selection | `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh` |
| 2026-09-16 | [#39652](https://github.com/sgl-project/sglang/pull/39652) | merged | dsv4.1: compression, KV I/O, and metadata kernels | `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh`, `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` |
| 2026-09-16 | [#39656](https://github.com/sgl-project/sglang/pull/39656) | merged | dsv4.1: RoPE and FP4 packing kernels | `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` |
| 2026-09-16 | [#39677](https://github.com/sgl-project/sglang/pull/39677) | merged | dsv4.1: Rust extension modules for image preprocessing, KV pool names, and PD bootstrap | `rust/sglang-mm/src/dsv41/mod.rs` |
| 2026-09-17 | [#39665](https://github.com/sgl-project/sglang/pull/39665) | merged | dsv4.1: chat encoding and tool parsing | `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` |
| 2026-09-17 | [#39668](https://github.com/sgl-project/sglang/pull/39668) | merged | dsv4.1: vision tower and image preprocessing | `python/sglang/srt/multimodal/deepseek_v41_image_processing.py`, `python/sglang/srt/models/deepseek_v41_vit.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py` |
| 2026-09-18 | [#38798](https://github.com/sgl-project/sglang/pull/38798) | merged | dsv4.1: remaining model and runtime integration | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` |
| 2026-09-19 | [#39704](https://github.com/sgl-project/sglang/pull/39704) | merged | [DSV4.1] Reduce mHC, metadata and small-batch router overhead | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh` |
| 2026-09-19 | [#39957](https://github.com/sgl-project/sglang/pull/39957) | merged | [DSV4.1] Big fused wo_a quant | `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh` |
| 2026-09-20 | [#40217](https://github.com/sgl-project/sglang/pull/40217) | merged | [DeepSeek-V4.1] Bound dense prefill indexer memory | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py` |
| 2026-09-21 | [#39026](https://github.com/sgl-project/sglang/pull/39026) | merged | feat: use XGrammar V4.1 DSML parameter constraints | `test/registered/unit/function_call/test_deepseekv41_detector.py`, `python/sglang/srt/function_call/deepseekv41_detector.py` |
| 2026-09-22 | [#40352](https://github.com/sgl-project/sglang/pull/40352) | merged | [DSv4.1] Score prefill consumer index layers on candidate blocks with DeepGEMM | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` |
| 2026-09-22 | [#40637](https://github.com/sgl-project/sglang/pull/40637) | merged | [Fix] Handle chunked paged MQA metadata in DSV4.1 eager forwards | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-09-24 | [#39929](https://github.com/sgl-project/sglang/pull/39929) | merged | [Bugfix] Align DeepSeek-V4.1 reasoning effort budgets | `python/sglang/srt/entrypoints/openai/encoding_dsv41.py`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-09-25 | [#41018](https://github.com/sgl-project/sglang/pull/41018) | merged | dsv4.1-amd: gfx950 MXFP8 matmul kernels and fp8-grid producers | `python/sglang/kernels/jit/csrc/deepseek_v4/mxfp8_gemv_gfx95.cuh` |
| 2026-09-26 | [#41125](https://github.com/sgl-project/sglang/pull/41125) | merged | [DSv4.1] Move the low-ratio index top-k into dsv4/low_ratio_indexer | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` |
| 2026-09-26 | [#41291](https://github.com/sgl-project/sglang/pull/41291) | merged | [DSv4.1] Move the ratio-1/2 index top-k ops into kernels/ops/attention/dsv4 | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` |
| 2026-09-26 | [#41243](https://github.com/sgl-project/sglang/pull/41243) | merged | [Refactor] Restore logical kernel groups and test organization | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` |
| 2026-09-27 | [#41019](https://github.com/sgl-project/sglang/pull/41019) | merged | dsv4.1-amd: KV cache layouts, FP4 indexer, compressor and router kernels | `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope_hip.cuh`, `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` |
| 2026-09-27 | [#41345](https://github.com/sgl-project/sglang/pull/41345) | merged | [DSV4.1][HiCache] fix: wait for the layer transfer before reading low-ratio index-K | `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-09-28 | [#41020](https://github.com/sgl-project/sglang/pull/41020) | merged | dsv4.1-amd: gfx950 sparse decode attention and sorted top-k | `test/registered/kernels/ops/attention/dsv4/test_dsv41_decode_glue_hip.py`, `python/sglang/kernels/aot/csrc/elementwise/deepseek_v4_topk.cu` |
| 2026-09-28 | [#41021](https://github.com/sgl-project/sglang/pull/41021) | merged | dsv4.1-amd: fused mHC boundary and all-reduce + mHC post kernels | `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_boundary_gfx95.cuh` |
| 2026-09-30 | [#41308](https://github.com/sgl-project/sglang/pull/41308) | merged | dsv4.1-amd: serve DeepSeek-V4.1 on gfx950 | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-01 | [#41337](https://github.com/sgl-project/sglang/pull/41337) | merged | [DSV4/DSA] Name the FlashMLA KV format and drop the V4.1 support probe | `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-10-01 | [#41970](https://github.com/sgl-project/sglang/pull/41970) | merged | [AMD][V4.1][*/N] Switch the fp8 dense GEMMs on gfx950 to aiter's MXFP8 GEMM | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` |
| 2026-10-01 | [#42014](https://github.com/sgl-project/sglang/pull/42014) | merged | [AMD][V4.1][*/N] Build DSpark draft metadata inside the CUDA graph on ROCm | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-10-01 | [#42017](https://github.com/sgl-project/sglang/pull/42017) | merged | [AMD][V4.1][*/N] OPUS sparse prefill on gfx950 through layout conversion | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/attention/unittests/dsv4/test_dsv41_opus_sparse_prefill_hip.py` |
| 2026-10-02 | [#42011](https://github.com/sgl-project/sglang/pull/42011) | merged | [AMD][V4.1][*/N] Fix shared-expert fusion accuracy and speed up MoE routing on ROCm | `test/registered/unit/models/test_deepseek_v4_mxfp4_shared_expert_requant.py`, `python/sglang/srt/layers/quantization/fp8_utils.py`, `python/sglang/srt/layers/moe/topk.py` |
| 2026-10-02 | [#42055](https://github.com/sgl-project/sglang/pull/42055) | merged | [AMD][V4.1][*/N] Fuse MXFP8 activation quant into producer kernels on gfx950 | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py` |
| 2026-10-02 | [#42128](https://github.com/sgl-project/sglang/pull/42128) | merged | [Fix][DSV4.1] SWA page size with bounded replay | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-10-03 | [#41251](https://github.com/sgl-project/sglang/pull/41251) | merged | [Perf] Optimize DeepSeek V4.1 Flash Hopper paths and Blackwell prefill selection | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-03 | [#41657](https://github.com/sgl-project/sglang/pull/41657) | merged | [DSv4.1] Fold q_rope_store into fused_q_norm_rope | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` |
| 2026-10-03 | [#41658](https://github.com/sgl-project/sglang/pull/41658) | merged | [DSv4.1] Faster fp4 index-K gather and combine_topk_swa_indices | `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-10-03 | [#41660](https://github.com/sgl-project/sglang/pull/41660) | merged | [DSv4.1] Fused c1/c2 compress for eager extend, faster c2 decode | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh` |
| 2026-10-04 | [#41476](https://github.com/sgl-project/sglang/pull/41476) | merged | [AMD] Add DeepSeek-V4.1-Flash MI35x nightly accuracy test | `test/registered/amd/accuracy/mi35x/test_deepseek_v41_flash_eval_mi35x.py` |
| 2026-10-05 | [#42273](https://github.com/sgl-project/sglang/pull/42273) | merged | [Dsv4.1] Bounded replay with sparse mla path | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-05 | [#41659](https://github.com/sgl-project/sglang/pull/41659) | merged | [DSv4.1] Prefill indexer: raw selection, row-pair schedule ids, no host syncs | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` |
| 2026-10-06 | [#41603](https://github.com/sgl-project/sglang/pull/41603) | merged | [DSV4.1] Add opt-in TRT-LLM sparse attention support | `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-06 | [#42245](https://github.com/sgl-project/sglang/pull/42245) | merged | [DeepSeek-V4.1] Unify mHC into one state machine and drop medium-batch fusion variants | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` |
| 2026-10-07 | [#41704](https://github.com/sgl-project/sglang/pull/41704) | merged | [DSv4.1] Trim prefill model-entry overhead | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-07 | [#42847](https://github.com/sgl-project/sglang/pull/42847) | merged | [AMD] Update v4.1 amd cookbook 1006 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-10-07 | [#42796](https://github.com/sgl-project/sglang/pull/42796) | merged | [AMD][V4.1] Fix wo_b input flatten for packed fp8 activations on gfx950 | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-08 | [#42726](https://github.com/sgl-project/sglang/pull/42726) | merged | [Docs] Cookbook: interactive SemiAnalysis InferenceX AgentX launches for GLM-5.2, DeepSeek-V4 and DeepSeek-V4.1 | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` |
| 2026-10-08 | [#40177](https://github.com/sgl-project/sglang/pull/40177) | merged | [DSV4.1][PD][5/N] Decode node support DP attention | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-09 | [#43083](https://github.com/sgl-project/sglang/pull/43083) | merged | [Docs] Cookbook: AgentX launches for Qwen3.5 / Qwen3.8-Flash-Next; refresh GLM-5.2, DeepSeek-V4, DeepSeek-V4.1 | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` |
| 2026-10-09 | [#42570](https://github.com/sgl-project/sglang/pull/42570) | merged | [AMD] Set maxseq length limit for DSV4.1 BCG metadata buffers | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-10-10 | [#43000](https://github.com/sgl-project/sglang/pull/43000) | merged | [sgl-router] Serve DeepSeek-V4.1 Flash through sglang-processor | `rust/sglang-processor/src/render/models/deepseek_v4.rs`, `rust/sglang-processor/src/tool_call/models/deepseek_v4.rs`, `rust/sglang-processor/src/think/models/deepseek_v4.rs` |
| 2026-10-10 | [#43165](https://github.com/sgl-project/sglang/pull/43165) | merged | [DSv4.1] Initialize the full-to-SWA mapping for request-window pools | `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-10-11 | [#42808](https://github.com/sgl-project/sglang/pull/42808) | merged | [Dsv4.1] Mega-mhc integration | `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-11 | [#43228](https://github.com/sgl-project/sglang/pull/43228) | merged | [1/N][DSv41] Enable DP attention with MegaMoE | `python/sglang/srt/multimodal/dsv41/vl_routing.py`, `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-12 | [#43077](https://github.com/sgl-project/sglang/pull/43077) | merged | [AMD][V4.1][*/N] Fix DP attention + TP MoE decode NaN and support bounded replay | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-12 | [#40323](https://github.com/sgl-project/sglang/pull/40323) | merged | [DSV4.1][PD][1/N] Support prefill node use cp parallel strategy | `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-12 | [#43799](https://github.com/sgl-project/sglang/pull/43799) | merged | [Docs] Cookbook: refresh SemiAnalysis AgentX launches (GLM-5.2 B300, DeepSeek-V4.1 GB300) | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` |
| 2026-10-12 | [#43734](https://github.com/sgl-project/sglang/pull/43734) | merged | [DeepSeek-V4.1] Admit the NIXL transfer backend for DSpark PD | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-13 | [#43833](https://github.com/sgl-project/sglang/pull/43833) | merged | [DeepSeek-V4.1] mHC: drop seam_open, narrow precomputed stats in take_rows | `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-13 | [#43921](https://github.com/sgl-project/sglang/pull/43921) | merged | [DSv4.1] Reduce sparse-prefill workspace padding | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/manual/test_dsv41_ragged_prefill.py` |
| 2026-10-13 | [#43948](https://github.com/sgl-project/sglang/pull/43948) | merged | [DSv4.1] Temporarily disable B300 PD/CP accuracy test | `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py` |
| 2026-10-13 | [#43983](https://github.com/sgl-project/sglang/pull/43983) | merged | [Docs] Cookbook: refresh SemiAnalysis AgentX launches (DeepSeek-V4.1 GB200/GB300, GLM-5.2 FP8 B300) | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` |
| 2026-10-13 | [#43736](https://github.com/sgl-project/sglang/pull/43736) | merged | [DeepSeek-V4.1] Run decoder SWA bounded replay inside the breakable prefill CUDA graph | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-13 | [#43812](https://github.com/sgl-project/sglang/pull/43812) | merged | [DSV4.1] Support decoder SWA bounded replay with CUDA DP attention | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-13 | [#43993](https://github.com/sgl-project/sglang/pull/43993) | merged | [DSV4.1] Skip Mega mHC fusion on 0-row (DP-idle) batches | `python/sglang/srt/models/deepseek_v4_mhc.py` |
| 2026-10-14 | [#44144](https://github.com/sgl-project/sglang/pull/44144) | merged | [DSV4.1] Derive the late-layer DP geometry from the captured shape under the breakable prefill graph | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-15 | [#43166](https://github.com/sgl-project/sglang/pull/43166) | merged | [DSv4.1] Fold encoder-SWA replay into the extend forward | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-15 | [#44326](https://github.com/sgl-project/sglang/pull/44326) | merged | [DSv4.1] Support TRT-LLM decoder bounded replay with BCG | `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-15 | [#44051](https://github.com/sgl-project/sglang/pull/44051) | merged | [DeepSeek-V4.1] DeepSelect cluster top-k for long rows and bf16 index logits | `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh` |
| 2026-10-15 | [#44368](https://github.com/sgl-project/sglang/pull/44368) | merged | [Doc][AMD] Update v41 amd cookbook 1015 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-10-15 | [#44347](https://github.com/sgl-project/sglang/pull/44347) | merged | [Fix] dsv41: Bound MoE routing to live SWA graph-tail rows | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-15 | [#44555](https://github.com/sgl-project/sglang/pull/44555) | merged | [DSv4.1] Fuse request-window KV copies | `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-10-16 | [#43922](https://github.com/sgl-project/sglang/pull/43922) | merged | [Perf] deepseek-v4.1: Integrate FlashMLA MegaAttention with NVFP4 KV | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-16 | [#41303](https://github.com/sgl-project/sglang/pull/41303) | merged | [Fix] deepseek-v4.1: Keep the full SWA window for short bounded-replay extends | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-16 | [#44654](https://github.com/sgl-project/sglang/pull/44654) | merged | [Doc] cookbook: Add SemiAnalysis AgentX launches to Muse Spark Open, refresh DeepSeek-V4.1-Flash | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` |
| 2026-10-16 | [#44131](https://github.com/sgl-project/sglang/pull/44131) | merged | [Fix] DSv4.1: Fix BCG image handling and add multimodal bounded replay coverage | `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-16 | [#44673](https://github.com/sgl-project/sglang/pull/44673) | merged | [Fix] deepseek-v4.1: Keep the DSpark draft SWA out of the radix tree | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py` |
| 2026-10-16 | [#44712](https://github.com/sgl-project/sglang/pull/44712) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.5 and DeepSeek-V4.1-Flash GB300 | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` |
| 2026-10-16 | [#44696](https://github.com/sgl-project/sglang/pull/44696) | merged | [CI] [NVIDIA] DSv4.1-Flash: Split GB300 accuracy test into one file per config | `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`, `python/sglang/test/dsv41_flash_common.py` |
| 2026-10-16 | [#44783](https://github.com/sgl-project/sglang/pull/44783) | merged | [Perf] DSv4.1: Skip discarded KV rows during window commit | `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-10-16 | [#43813](https://github.com/sgl-project/sglang/pull/43813) | merged | [Feat] dsv4.1: Support encoder SWA bounded replay with CUDA DP attention | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-17 | [#44403](https://github.com/sgl-project/sglang/pull/44403) | merged | [Perf] DSv4.1: Enable decoder bounded replay by default | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-17 | [#44848](https://github.com/sgl-project/sglang/pull/44848) | merged | [Doc] cookbook: Allow PD with DSpark for DeepSeek-V4.1 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-10-17 | [#42787](https://github.com/sgl-project/sglang/pull/42787) | merged | [Refactor] dsv41: Shard Engram tables on hash-column boundaries | `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`, `python/sglang/srt/layers/engram.py` |
| 2026-10-17 | [#44857](https://github.com/sgl-project/sglang/pull/44857) | merged | [Fix] deepseek-v4.1: Keep the cached KV of folded encoder replay rows | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-17 | [#44850](https://github.com/sgl-project/sglang/pull/44850) | merged | [Fix] deepseek-v4.1: Serve prompt-logprob requests under decoder SWA bounded replay | `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-17 | [#42901](https://github.com/sgl-project/sglang/pull/42901) | merged | [Perf] deepseek-v4.1: Skip wasted layer 20 work on earlier prompt tokens under decoder bounded replay | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-10-17 | [#44934](https://github.com/sgl-project/sglang/pull/44934) | merged | [Fix] [AMD] deepseek-v4.1: Reject attention DP with encoder SWA bounded replay on ROCm | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-17 | [#44920](https://github.com/sgl-project/sglang/pull/44920) | merged | [Perf] DSv4.1: Reduce BCG metadata memory | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-18 | [#44937](https://github.com/sgl-project/sglang/pull/44937) | merged | [Doc] cookbook: Add DeepSeek V4.1 Flash 1017 variant | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` |
| 2026-10-18 | [#44930](https://github.com/sgl-project/sglang/pull/44930) | merged | [Perf] deepseek-v4.1: Run encoder SWA bounded replay in the breakable prefill graph | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-10-18 | [#44948](https://github.com/sgl-project/sglang/pull/44948) | merged | [Fix] deepseek-v4.1: Exchange late-layer DP row counts before the forward | `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-10-18 | [#44903](https://github.com/sgl-project/sglang/pull/44903) | merged | [Doc] [AMD] dsv41: Update amd cookbook 1016 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-10-18 | [#44952](https://github.com/sgl-project/sglang/pull/44952) | merged | [Feat] deepseek-v4.1: Run encoder SWA bounded replay on PD prefill workers | `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-18 | [#44963](https://github.com/sgl-project/sglang/pull/44963) | merged | [Perf] DSv4.1: Bound encoder BCG metadata memory | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-18 | [#45035](https://github.com/sgl-project/sglang/pull/45035) | merged | [Perf] deepseek-v4.1: Default decoder SWA bounded replay on for both PD roles on CUDA | `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-10-18 | [#45037](https://github.com/sgl-project/sglang/pull/45037) | merged | [Fix] deepseek-v4.1: Start the PD decode draft SWA window at the prefill draft valid-from | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-10-19 | [#45051](https://github.com/sgl-project/sglang/pull/45051) | merged | [Fix] deepseek-v4.1: Reject encoder replay on a chunk too small for a hit or on other models | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-19 | [#44690](https://github.com/sgl-project/sglang/pull/44690) | merged | [Refactor] kernels/diffusion/tests: Prune dead code and fix tests that never ran | `python/sglang/test/kernels/deepseek_v4/k_cache_reference.py`, `python/sglang/test/kernels/deepseek_v4/common.py`, `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` |
| 2026-10-19 | [#45048](https://github.com/sgl-project/sglang/pull/45048) | merged | [Fix] DSv4.1: Support CUDA image requests with encoder bounded replay | `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/managers/schedule_batch.py` |
| 2026-10-19 | [#45075](https://github.com/sgl-project/sglang/pull/45075) | merged | [Perf] deepseek-v4.1: Default PD to MegaAttention, with the KV layout in the PD handshake | `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-10-19 | [#45059](https://github.com/sgl-project/sglang/pull/45059) | merged | [Perf] deepseek-v4.1: Run decoder replay tail layers from CUDA graphs on eager prefill steps | `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-19 | [#43733](https://github.com/sgl-project/sglang/pull/43733) | merged | [Perf] deepseek-v4.1: Replay the breakable prefill CUDA graph at any context length | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-10-19 | [#45107](https://github.com/sgl-project/sglang/pull/45107) | merged | [Perf] deepseek-v4.1: Run decoder replay tail graphs in prefill-graph steps and under DP attention | `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-19 | [#45223](https://github.com/sgl-project/sglang/pull/45223) | merged | [Perf] deepseek-v4.1: Check request-window SWA history without per-layer host syncs | `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-10-19 | [#45247](https://github.com/sgl-project/sglang/pull/45247) | merged | [Perf] deepseek-v4.1: Reset request-window tags without a host sync | `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-10-20 | [#45112](https://github.com/sgl-project/sglang/pull/45112) | merged | [Refactor] kernels: Regroup operators by computation and dissolve ops/muse_spark | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-20 | [#45276](https://github.com/sgl-project/sglang/pull/45276) | merged | [Perf] deepseek-v4.1: Skip the request-window history check when invariant checks are off | `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-10-20 | [#45275](https://github.com/sgl-project/sglang/pull/45275) | merged | [Perf] deepseek-v4.1: Drop host syncs from encoder-replay folding and tail metadata | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-20 | [#43838](https://github.com/sgl-project/sglang/pull/43838) | merged | [Perf] DeepSeek-V4.1: Run the small-batch decode fusions at TP2 | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-20 | [#45251](https://github.com/sgl-project/sglang/pull/45251) | merged | [Perf] deepseek-v4.1: Score a request's verify rows as one request in the full-scan indexer | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-20 | [#45301](https://github.com/sgl-project/sglang/pull/45301) | merged | [Fix] deepseek-v4.1: Keep the padded query buffer inside decoder tail graphs | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-20 | [#44623](https://github.com/sgl-project/sglang/pull/44623) | merged | [Fix] cache: Support DeepSeek-V4.1 external linker pools | `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_dsv41.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-20 | [#45339](https://github.com/sgl-project/sglang/pull/45339) | merged | [Perf] [AMD] dsv41: Skip unneeded layer 20 computation under decoder-bounded-replay | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-21 | [#45480](https://github.com/sgl-project/sglang/pull/45480) | merged | [Fix] [AMD] dsv41: Set moe act to fp8 by default | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-21 | [#45628](https://github.com/sgl-project/sglang/pull/45628) | merged | [Fix] moe: Apply SGLANG_SIMULATE_* routing on DeepSeek-V4.1 vision-biased gates | `python/sglang/srt/multimodal/dsv41/vl_routing.py` |
| 2026-10-21 | [#45630](https://github.com/sgl-project/sglang/pull/45630) | merged | [Perf] dsv41: Use tuned MXFP8 tactics at decode sizes | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-21 | [#45575](https://github.com/sgl-project/sglang/pull/45575) | merged | [Fix] moe: Keep the DeepSeek V4.1 vision router off the packed-ids path under routing simulation | `python/sglang/srt/multimodal/dsv41/vl_routing.py` |
| 2026-10-21 | [#45577](https://github.com/sgl-project/sglang/pull/45577) | merged | [Perf] dsv4: Gather V4.1 index-K slots once per forward and cache the prefill index plan | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-21 | [#45579](https://github.com/sgl-project/sglang/pull/45579) | merged | [Perf] dsv4: Compute request-window history rows once per batch | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-10-21 | [#45586](https://github.com/sgl-project/sglang/pull/45586) | merged | [Fix] dsv4: Write idle SWA stores to an idle request-window layout | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-10-21 | [#45582](https://github.com/sgl-project/sglang/pull/45582) | merged | [Perf] dsv4: Publish prefill read-done under the request window and on V4.1 | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` |
| 2026-10-21 | [#45633](https://github.com/sgl-project/sglang/pull/45633) | merged | [Perf] dsv41: Fuse the q_norm MXFP8 quantize for wq_b at every row count | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-22 | [#45632](https://github.com/sgl-project/sglang/pull/45632) | merged | [Perf] dsv41: Mega-mHC and the wo_a einsum write MXFP8 for wqkv_a and wo_b | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_boundary.py` |
| 2026-10-22 | [#45294](https://github.com/sgl-project/sglang/pull/45294) | merged | [CI] [NVIDIA] gb300: Run DSV4.1-Flash tests on 2 GPUs with engram host tables | `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` |
| 2026-10-22 | [#45693](https://github.com/sgl-project/sglang/pull/45693) | merged | [Doc] [AMD] dsv41: Update amd cookbook 1021 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-10-22 | [#45741](https://github.com/sgl-project/sglang/pull/45741) | merged | [Perf] dsv4: Gather V4.1 index-K slots once per prefill graph replay | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-22 | [#45726](https://github.com/sgl-project/sglang/pull/45726) | merged | [Perf] dsv41: Fuse request-window layout construction | `python/sglang/kernels/ops/kvcache/dsv41_window_layout.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-10-22 | [#45507](https://github.com/sgl-project/sglang/pull/45507) | merged | [Test] [AMD] deepseek-v4.1: Fix the HIP breakable-graph unit tests for the default prefill context limit and the DSpark draft ring | `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py` |
| 2026-10-22 | [#45495](https://github.com/sgl-project/sglang/pull/45495) | merged | [Doc] Cookbook: update GB300 DSV4.1 disagg AgentX launches from InferenceX #4303 | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` |
| 2026-10-22 | [#45783](https://github.com/sgl-project/sglang/pull/45783) | merged | [Refactor] dsv4: Keep only the two-level V4.1 indexer in the prefill graph | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-10-22 | [#45880](https://github.com/sgl-project/sglang/pull/45880) | merged | [Perf] dsv4: Score the V4.1 index logits in bf16 on SM100 | `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`, `python/sglang/kernels/ops/attention/dsv4/index_logits.py`, `python/sglang/srt/environ.py` |
| 2026-10-23 | [#45904](https://github.com/sgl-project/sglang/pull/45904) | merged | [Perf] dsv4: Keep V4.1 image rows inside the Engram gate kernel | `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` |
| 2026-10-23 | [#45407](https://github.com/sgl-project/sglang/pull/45407) | merged | [Fix] [NVIDIA] deepseek-v4.1: Fix the breakable prefill CUDA graph in the late-layer tail on SM90 | `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-23 | [#45450](https://github.com/sgl-project/sglang/pull/45450) | merged | [Perf] [NVIDIA] dspark: Move the host work between DSv4.1 decode graphs into the graphs for the megakernel path | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py`, `python/sglang/srt/models/deepseek_v4_dspark.py` |
| 2026-10-23 | [#43262](https://github.com/sgl-project/sglang/pull/43262) | merged | [Perf] dsv41: Integrate DeepGEMM MegaGate routing | `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh` |
| 2026-10-23 | [#45934](https://github.com/sgl-project/sglang/pull/45934) | merged | [Perf] dsv4: Write V4.1 K rows with one warp per token in the fused k-norm-rope store | `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` |
| 2026-10-23 | [#45893](https://github.com/sgl-project/sglang/pull/45893) | merged | [Perf] dsv41: Serve token-interleaved V4.1 KV caches with sgl-flash-mla | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-10-23 | [#45941](https://github.com/sgl-project/sglang/pull/45941) | merged | [Perf] dsv4: Replay the V4.1 prefill graph past 16K contexts on SM90 | `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-10-23 | [#46071](https://github.com/sgl-project/sglang/pull/46071) | merged | [Perf] dsv41: Build the MegaGate row masks once per forward | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py` |
| 2026-10-24 | [#46176](https://github.com/sgl-project/sglang/pull/46176) | merged | [Perf] dsv41: Trim per-step DSpark decode overhead | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`, `test/registered/unit/models/test_deepseek_v4_boundary.py` |
| 2026-10-24 | [#46163](https://github.com/sgl-project/sglang/pull/46163) | merged | [Perf] dsv41: Let Mega-mHC write the MegaMoE input under MegaGate | `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_boundary.py` |
| 2026-10-24 | [#45315](https://github.com/sgl-project/sglang/pull/45315) | merged | [Feat] openai: Render DeepSeek-V4/V4.1 chat prompts with deepseek-recipe | `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/function_call/test_deepseekv41_detector.py`, `python/sglang/srt/entrypoints/openai/encoding_dsv4.py` |
| 2026-10-24 | [#46219](https://github.com/sgl-project/sglang/pull/46219) | merged | [Feat] openai: Parse DeepSeek text for the native endpoints through deepseek-recipe | `test/registered/unit/function_call/test_deepseekv41_detector.py`, `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `python/sglang/srt/function_call/deepseekv41_detector.py` |
| 2026-10-24 | [#46151](https://github.com/sgl-project/sglang/pull/46151) | merged | [Fix] [AMD] dsv4.1: Fix decode graph capture with quantized low-ratio activations | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` |
| 2026-10-24 | [#46231](https://github.com/sgl-project/sglang/pull/46231) | merged | [Perf] dsv41: Feed wo_b the fused MXFP8 attention output in the prefill graph | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py` |
| 2026-10-24 | [#46229](https://github.com/sgl-project/sglang/pull/46229) | merged | [Perf] dsv41: Translate SWA locations once per prefill graph step | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` |
| 2026-10-24 | [#46230](https://github.com/sgl-project/sglang/pull/46230) | merged | [Perf] dsv41: Use the fused ratio-2 compressor in the prefill graph | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-25 | [#46243](https://github.com/sgl-project/sglang/pull/46243) | merged | [Feat] rust: Render DeepSeek-V4/V4.1 prompts with deepseek-recipe in sglang-processor and sgl-router | `rust/sglang-processor/src/render/models/deepseek_v4.rs`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/parity/deepseek-v4-flash-0731.json` |
| 2026-10-26 | [#46236](https://github.com/sgl-project/sglang/pull/46236) | merged | [Fix] [AMD] dsv4.1: Fix the V4.1 k-norm-rope store build on ROCm 10 | `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` |
| 2026-10-26 | [#46399](https://github.com/sgl-project/sglang/pull/46399) | merged | [Refactor] dsv41: Write the candidate table into caller-held prefill graph buffers | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-10-26 | [#46263](https://github.com/sgl-project/sglang/pull/46263) | merged | [Perf] [NVIDIA] deepseek-v4.1: Default aggregated servers to MegaAttention only when each rank holds 64 query heads | `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-10-26 | [#46530](https://github.com/sgl-project/sglang/pull/46530) | merged | [Refactor] dsv41: Write engram hash ids and embeddings into caller-allocated prefill graph outputs | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-10-26 | [#46481](https://github.com/sgl-project/sglang/pull/46481) | merged | [Chore] ci: Update test est_time values | `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_h200.py` |
| 2026-10-27 | [#46893](https://github.com/sgl-project/sglang/pull/46893) | merged | [Feat] dsv41: Choose where Engram tables live with `--engram-config` | `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/test/dsv41_flash_common.py` |
| 2026-10-28 | [#46917](https://github.com/sgl-project/sglang/pull/46917) | merged | [Perf] dsv41: Pick the Engram DP lookup collective automatically | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-28 | [#42457](https://github.com/sgl-project/sglang/pull/42457) | merged | [Feat] [AMD] mori: Allow MoRI for DeepSeek-V4.1 DSpark PD | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-28 | [#46955](https://github.com/sgl-project/sglang/pull/46955) | merged | [Perf] dsv41: Use the Engram all-to-all lookup for decode and CUDA graphs | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-10-29 | [#44465](https://github.com/sgl-project/sglang/pull/44465) | merged | [Perf] [AMD] dsv41: Drop the per-step whole-vocab gather of draft logits via sharded accept | `python/sglang/srt/models/deepseek_v4_dspark.py` |
| 2026-10-29 | [#46780](https://github.com/sgl-project/sglang/pull/46780) | merged | [Feat] rust: Parse DeepSeek-V4/V4.1 output with deepseek-recipe | `rust/sglang-processor/src/tool_call/models/deepseek_v4.rs`, `rust/sglang-processor/src/render/models/deepseek_v4.rs`, `rust/sglang-processor/src/think/models/deepseek_v4.rs` |
| 2026-10-30 | [#46677](https://github.com/sgl-project/sglang/pull/46677) | merged | [Perf] [AMD] dsv4.1: Wire up 32x32-block fp8 wo_a GEMM | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py`, `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py`, `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` |
| 2026-11-01 | [#47619](https://github.com/sgl-project/sglang/pull/47619) | merged | [CI] ci: Re-tier CUDA tests across base, extra, nightly, and weekly by importance | `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` |
| 2026-11-02 | [#46088](https://github.com/sgl-project/sglang/pull/46088) | merged | [Perf] dsv41: Fuse decode mHC post, combine and RMSNorm into one kernel | `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_boundary.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` |
| 2026-11-02 | [#42968](https://github.com/sgl-project/sglang/pull/42968) | merged | [Perf] DeepSeek-V4.1: Support indexer TP shard | `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-02 | [#47949](https://github.com/sgl-project/sglang/pull/47949) | merged | [Perf] [NVIDIA] dsv41: Split small-batch decode mHC post-combine-norm rows over a CTA cluster | `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` |
| 2026-11-02 | [#47731](https://github.com/sgl-project/sglang/pull/47731) | merged | [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` |
| 2026-11-04 | [#48004](https://github.com/sgl-project/sglang/pull/48004) | merged | [Refactor] mem_cache: Own state and fixed payloads in the KV storage plan and size from them | `python/sglang/srt/mem_cache/dsv41_request_window.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py` |
| 2026-11-05 | [#41294](https://github.com/sgl-project/sglang/pull/41294) | merged | [Perf] [NVIDIA] dsv41: Use the fused low-ratio compressor on Hopper | `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py` |
| 2026-11-05 | [#47683](https://github.com/sgl-project/sglang/pull/47683) | merged | [Perf] [NVIDIA] gemm: Tiny GEMM as SIMT + mma.sync templates with batch-size dispatch | `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py` |
| 2026-11-05 | [#40421](https://github.com/sgl-project/sglang/pull/40421) | merged | [Perf] [NVIDIA] deepseek-v4.1: Reuse dequantized compressed KV in PD CP prefill (7/N) | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_shared_prefill_kv.py` |
| 2026-11-05 | [#48622](https://github.com/sgl-project/sglang/pull/48622) | merged | [Perf] deepseek_v4: call the current DeepGEMM paged MQA API for DSv4.1 decode | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-11-05 | [#42718](https://github.com/sgl-project/sglang/pull/42718) | merged | [Fix] dsv41: Run DSpark compact verify by mapping packed verify tokens to their requests | `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/dsv4/test_dsv41_compact_verify.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `python/sglang/srt/models/deepseek_v4_dspark.py` |
| 2026-11-06 | [#48733](https://github.com/sgl-project/sglang/pull/48733) | merged | [Perf] [NVIDIA] dsv41: Index-Q RoPE + fp4 pack runs one thread per fp4 block for prefill-sized calls | `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` |
| 2026-11-07 | [#48980](https://github.com/sgl-project/sglang/pull/48980) | merged | [Fix] deepseek-v4.1: Run attention on the real rows of an MLP-sync-padded extend | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-07 | [#45534](https://github.com/sgl-project/sglang/pull/45534) | merged | [Fix] [NVIDIA] DeepSeek-v4.1: scatter the replay tail before the prefill CP gather with DSpark | `test/registered/unit/models/test_deepseek_v4_cp_tail_scatter.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-08 | [#45807](https://github.com/sgl-project/sglang/pull/45807) | merged | [Perf] [NVIDIA] deepseek-v4.1: Fuse BF16 prefill indexer score epilogue | `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` |
| 2026-11-09 | [#47406](https://github.com/sgl-project/sglang/pull/47406) | merged | [Fix] deepseek-v4.1: Fix bounded replay with CP and DSpark | `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-11-09 | [#46062](https://github.com/sgl-project/sglang/pull/46062) | merged | [Perf] [NVIDIA] deepseek-v4.1: Keep one zeroed MegaAttention packed-query buffer instead of zeroing it per layer | `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-09 | [#47658](https://github.com/sgl-project/sglang/pull/47658) | merged | [Perf] SM120: honour SGLANG_OPT_DEEPGEMM_HC_PRENORM for the DeepSeek-V4.1 compensated mhc projection | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` |
| 2026-11-09 | [#49262](https://github.com/sgl-project/sglang/pull/49262) | merged | [Perf] [NVIDIA] dsv41: Write the MegaMoE input from the fused decode mHC post | `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` |
| 2026-11-10 | [#49443](https://github.com/sgl-project/sglang/pull/49443) | merged | [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX DeepSeek-V4.1-Flash curve on MI35x | `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py` |
| 2026-11-10 | [#49321](https://github.com/sgl-project/sglang/pull/49321) | merged | [Perf] [NVIDIA] dsv41: Fork the decode attention mHC mix at the MegaAttention core | `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_boundary.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-11 | [#47469](https://github.com/sgl-project/sglang/pull/47469) | merged | [Perf] [NVIDIA] attention: Add opt-in LiteTopK prefill indexer top-k for DSA (FP8) and DeepSeek-V4.1 (FP4) on SM100 | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-11-11 | [#48456](https://github.com/sgl-project/sglang/pull/48456) | merged | [Perf] [NVIDIA] dsv41: Run the side-stream mHC mix in BF16x3 for Blackwell decode batches | `python/sglang/srt/models/deepseek_v4_mhc.py` |
| 2026-11-13 | [#49719](https://github.com/sgl-project/sglang/pull/49719) | merged | [Refactor] mem_cache: Keep the GDN speculative ReplaySSM ring in a request sub-pool of unified memory | `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-11-13 | [#50039](https://github.com/sgl-project/sglang/pull/50039) | merged | [Fix] deepseek-v4.1: Preserve compact DSpark outputs with CP bounded replay | `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-14 | [#50398](https://github.com/sgl-project/sglang/pull/50398) | merged | [Doc] [AMD] dsv41: Align MI355X agentic cookbook with InferenceX #5029 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-11-15 | [#49170](https://github.com/sgl-project/sglang/pull/49170) | merged | [Fix] deepseek-v4.1: Keep active DP decode ranks out of idle tail replay | `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-16 | [#40333](https://github.com/sgl-project/sglang/pull/40333) | merged | [Feat] [NVIDIA] deepseek-v4.1: Support prefill CP with BCG in PD serving (2/N) | `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py`, `test/registered/unit/layers/test_dsv41_full_topk_cp.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` |
| 2026-11-17 | [#50512](https://github.com/sgl-project/sglang/pull/50512) | merged | [Perf] [AMD] deepseek-v4.1: Build the low-ratio extend slot gather once per forward, without a host sync | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-11-17 | [#50471](https://github.com/sgl-project/sglang/pull/50471) | merged | [Perf] dsv41: Share Engram tables across servers with replication group_shards | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-11-17 | [#50677](https://github.com/sgl-project/sglang/pull/50677) | merged | [Doc] [AMD] dsv41: Add MI355X DP attention agentic recipes for concurrency 128 and 256 | `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-11-17 | [#50874](https://github.com/sgl-project/sglang/pull/50874) | merged | [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check | `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`, `test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py`, `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py` |
| 2026-11-18 | [#51074](https://github.com/sgl-project/sglang/pull/51074) | merged | [Refactor] server_args: Remove deprecated flags, choice values and environment variables | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` |
| 2026-11-18 | [#49514](https://github.com/sgl-project/sglang/pull/49514) | merged | [Fix] openai: Render DSV4.1 message tools with recipe | `test/registered/unit/multimodal/test_deepseek_v41_processor.py`, `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py` |
| 2026-11-18 | [#45261](https://github.com/sgl-project/sglang/pull/45261) | merged | [Fix] [NVIDIA] deepseek_v4: Start DeepSeek-V4.1 on SM12x with TP8/EP8 defaults | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-11-19 | [#51410](https://github.com/sgl-project/sglang/pull/51410) | merged | [Doc] cookbook: Add an RTX PRO 6000 recipe for DeepSeek-V4.1 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-11-20 | [#47660](https://github.com/sgl-project/sglang/pull/47660) | merged | [Feat] [NPU] DSV4.1: Support DeepSeek-V4.1 on Ascend A5 | `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py` |
| 2026-11-26 | [#50205](https://github.com/sgl-project/sglang/pull/50205) | merged | [Feat] [NPU] deepseek-v4.1: Support Ascend A3 W8A8 inference and DSpark | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`, `python/sglang/srt/models/deepseek_v4_mhc.py` |
| 2026-11-26 | [#53032](https://github.com/sgl-project/sglang/pull/53032) | merged | [Perf] [NVIDIA] dsv41: Lift 1024-row decode limits in fused mHC post and FlashInfer MXFP8 autotune | `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-27 | [#53476](https://github.com/sgl-project/sglang/pull/53476) | merged | [CI] dsv41: Split base accuracy evaluations into separate shards | `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_gsm8k.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_mmmu_pro.py`, `python/sglang/test/dsv41_flash_common.py` |
| 2026-11-27 | [#43480](https://github.com/sgl-project/sglang/pull/43480) | merged | [Perf] [AMD] DSV4.1: Fuse wo_b's GEMM with its all-reduce via mori cco on gfx950 | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-29 | [#53222](https://github.com/sgl-project/sglang/pull/53222) | merged | [Feat] [NPU] deepseek-v4.1: Share index KV across QLI and QSLI for Ascend A5 PD | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-11-30 | [#53057](https://github.com/sgl-project/sglang/pull/53057) | merged | [Perf] [NPU] deepseek-v4.1: Fuse A3 and A5 mHC pre-mix with CANN V2 | `python/sglang/srt/models/deepseek_v4_mhc.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` |
| 2026-11-30 | [#53964](https://github.com/sgl-project/sglang/pull/53964) | merged | [Test] unit: Trim the per-commit CPU unit suite to high-signal tests | `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`, `test/registered/unit/models/test_deepseek_v4_amd_fused_mhc.py` |
| 2026-12-02 | [#45465](https://github.com/sgl-project/sglang/pull/45465) | merged | [Perf] [AMD] deepseek-v4.1: speed up encoder SWA replay on HIP (draft SWA ring, folded replay, in-place decode window) | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/unit/mem_cache/test_dsv41_request_window_direct.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py` |
| 2026-12-03 | [#50651](https://github.com/sgl-project/sglang/pull/50651) | merged | [Feat] [NVIDIA] deepseek-v4.1: Honor --dsa-topk-backend flashinfer in the index-layer top-k | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/layers/test_dsv41_full_topk_cp.py`, `test/registered/kernels/ops/attention/test_dsv41_topk_selector.py` |
| 2026-12-04 | [#51636](https://github.com/sgl-project/sglang/pull/51636) | merged | [Perf] dsv41-flash: overlap decode-path projections and cut CUDA-graph memory | `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v4_engram_overlap.py`, `python/sglang/srt/models/deepseek_v4_dspark.py` |
| 2026-12-04 | [#55336](https://github.com/sgl-project/sglang/pull/55336) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3 H200, DSV4.1 B300, Kimi-K3.1-Pro GB300) | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` |
| 2026-12-05 | [#55393](https://github.com/sgl-project/sglang/pull/55393) | merged | [Feat] [NPU] mHC: Use the fused mHC post kernel for DeepSeek V4.1 on Ascend A2 | `python/sglang/srt/models/deepseek_v4_mhc.py` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` |
| 2026-12-06 | [#52723](https://github.com/sgl-project/sglang/pull/52723) | merged | [Feat] [NPU] Engram: offload DSV4.1 tables to the memfabric acc_offload host pool(A3/A5) | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-12-07 | [#54083](https://github.com/sgl-project/sglang/pull/54083) | merged | [Fix] multimodal: Reject unmatched DeepSeek-V4.1 images before loading | `test/registered/unit/multimodal/test_deepseek_v41_processor.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py` |
| 2026-12-07 | [#54082](https://github.com/sgl-project/sglang/pull/54082) | merged | [Fix] multimodal: Preserve narrow images in DeepSeek-V4.1 preprocessing | `test/registered/unit/multimodal/test_deepseek_v41_processor.py`, `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` |
| 2026-12-07 | [#54096](https://github.com/sgl-project/sglang/pull/54096) | merged | [Test] dsv41: Pin a quoted image placeholder rendering as text | `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` |
| 2026-12-07 | [#54072](https://github.com/sgl-project/sglang/pull/54072) | merged | [Fix] function_call: Localize root $ref in model structural tags for DeepSeek V4.1 | `test/registered/unit/function_call/test_deepseekv41_detector.py`, `python/sglang/srt/function_call/utils.py`, `python/sglang/srt/function_call/kimik3_structural_tag.py` |
| 2026-12-08 | [#51267](https://github.com/sgl-project/sglang/pull/51267) | merged | [Perf] [AMD] dsv41: Run the gfx950 mHC boundary as one aiter FlyDSL mega-mHC launch (3/5) | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py` |
| 2026-12-08 | [#51268](https://github.com/sgl-project/sglang/pull/51268) | merged | [Perf] [AMD] dsv41: Sparse attention on aiter opus for the V41_NEW KV layout (4/5) | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-12-08 | [#49563](https://github.com/sgl-project/sglang/pull/49563) | merged | [Perf] [AMD] dsv4: Decoder tail graphs and any-context breakable prefill graph for V4.1 on HIP | `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py` |
| 2026-12-08 | [#54322](https://github.com/sgl-project/sglang/pull/54322) | merged | [Perf] [SM80] deepseek_v4: Fuse the indexer head scores into one kernel on SM80 | `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` |
| 2026-12-08 | [#56062](https://github.com/sgl-project/sglang/pull/56062) | merged | [Doc] [NVIDIA] cookbook: Add Vera Rubin recipe for DeepSeek-V4.1-Flash-1017 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/scripts/tests/deepseek-v4_1-playground.test.mjs`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-12-09 | [#55088](https://github.com/sgl-project/sglang/pull/55088) | merged | [Perf] [AMD] deepseek-v4.1: Default decoder SWA bounded replay on for PD prefill on ROCm | `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-12-10 | [#55257](https://github.com/sgl-project/sglang/pull/55257) | merged | [Feat] [NPU] engram: Support host offload for DeepSeek-V4.1 INT8 tables | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-12-10 | [#54661](https://github.com/sgl-project/sglang/pull/54661) | merged | [Doc] [Ascend] DeepSeek-V4.1: Update Mooncake PD tutorial and add HiCache setup | `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx` |
| 2026-12-10 | [#56967](https://github.com/sgl-project/sglang/pull/56967) | merged | [Doc] [AMD] cookbook: Align DeepSeek-V4.1-Flash MI355X AgentX with InferenceX #5503 | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-12-10 | [#52593](https://github.com/sgl-project/sglang/pull/52593) | merged | [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark | `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py` |
| 2026-12-11 | [#52849](https://github.com/sgl-project/sglang/pull/52849) | merged | [Feat] [NPU] DSpark: Enable DeepSeek V4.1 compact verify on Ascend A3 and A5 | `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`, `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py`, `python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py` |
| 2026-12-11 | [#56203](https://github.com/sgl-project/sglang/pull/56203) | merged | [Test] deepseek-v4.1: Cover per-request SWA replay in the DP graph vote | `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` |
| 2026-12-11 | [#55930](https://github.com/sgl-project/sglang/pull/55930) | merged | [Fix] deepseek-v4.1: Preserve parameter names after linking mHC layers | `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py` |
| 2026-12-11 | [#49784](https://github.com/sgl-project/sglang/pull/49784) | merged | [Fix] dsv4: Turn the V4.1 candidate scheme off when candidate_topk_blocks is 0 | `test/registered/unit/layers/test_dsv41_candidate_blocks.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` |
| 2026-12-13 | [#49283](https://github.com/sgl-project/sglang/pull/49283) | merged | [Perf] [AMD] deepseek-v4.1: Run the closed mHC seams through Mega-mHC in prefill | `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py` |
| 2026-12-13 | [#45554](https://github.com/sgl-project/sglang/pull/45554) | merged | [Doc] [NPU] deepseek-v4-flash/v4.1-flash: Document DSpark Compact and HiCache deployment | `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx` |
| 2026-12-14 | [#53065](https://github.com/sgl-project/sglang/pull/53065) | merged | [Fix] function_call: Keep whitespace in DeepSeek DSML string arguments | `test/registered/unit/function_call/test_deepseekv41_detector.py`, `python/sglang/srt/function_call/deepseekv32_detector.py` |
| 2026-12-14 | [#56186](https://github.com/sgl-project/sglang/pull/56186) | merged | [Fix] cookbook: Omit HiCache from DeepSeek V4.1 PD decode commands | `docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/scripts/tests/deepseek-v4_1-playground.test.mjs` |
| 2026-12-14 | [#58108](https://github.com/sgl-project/sglang/pull/58108) | merged | [Doc] cookbook: Add DeepSeek V4.1 Flash 1214 variant | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4.1-Flash-1214.json` |
| 2026-12-15 | [#53273](https://github.com/sgl-project/sglang/pull/53273) | merged | [Perf] [NPU] deepseek-v4.1: Use CANN MhcPost on non-arch35 NPUs | `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`, `python/sglang/srt/models/deepseek_v4_mhc.py` |
| 2026-12-15 | [#57049](https://github.com/sgl-project/sglang/pull/57049) | merged | [Feat] [NPU] disaggregation: Enable decode radix cache for DeepSeek-V4.1 | `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 2026-12-15 | [#58241](https://github.com/sgl-project/sglang/pull/58241) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 GB300 Dynamo, DSV4.1 B200/GB200 Dynamo, Muse Spark GB300 retune) | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` |
| 2026-12-15 | [#58544](https://github.com/sgl-project/sglang/pull/58544) | merged | [Doc] cookbook: Add computer-use guidance and per-checkpoint sampling to DeepSeek-V4.1 | `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-12-16 | [#58247](https://github.com/sgl-project/sglang/pull/58247) | merged | [Fix] [NPU] dsv41: Size A3 graph SMLA metadata buffers dynamically from producer output | `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`, `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` |
| 2026-12-16 | [#58774](https://github.com/sgl-project/sglang/pull/58774) | merged | [Doc] [NPU] cookbook: Add Ascend A3 and A5 launch recipes for DeepSeek-V4.1-Flash-1214 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/scripts/tests/deepseek-v4_1-playground.test.mjs`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-12-16 | [#58757](https://github.com/sgl-project/sglang/pull/58757) | merged | [Refactor] kernels: Share W4A16 dispatch and consolidate registrations and test fixtures | `test/registered/unit/function_call/test_deepseekv41_detector.py`, `python/sglang/test/kernels/deepseek_v4/compress.py`, `python/sglang/kernels/ops/attention/__init__.py` |
| 2026-12-17 | [#58356](https://github.com/sgl-project/sglang/pull/58356) | merged | [Feat] lora: Support DeepSeek-V4.1 attention, compressor and MoE adapters | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` |
| 2026-12-17 | [#54913](https://github.com/sgl-project/sglang/pull/54913) | merged | [Perf] [NPU] attention: Capture DeepSeek V4.1 DSpark verify metadata in NPUGraph | `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`, `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` |
| 2026-12-17 | [#52427](https://github.com/sgl-project/sglang/pull/52427) | merged | [Feat] [NPU] deepseek-v4.1: Capture low-ratio sources and attention in the prefill graph | `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`, `python/sglang/srt/hardware_backend/npu/attention/dsv4_prefill_graph.py`, `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` |
| 2026-12-17 | [#56180](https://github.com/sgl-project/sglang/pull/56180) | merged | [Fix] deepseek-v4.1: Reduce peak memory in the Torch prefill indexer | `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` |
| 2026-12-18 | [#56831](https://github.com/sgl-project/sglang/pull/56831) | merged | [Feat] processor: Lower DeepSeek-V4/V4.1 forced tool calls and strict tools to their xgrammar model tags | `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` |
| 2026-12-18 | [#58925](https://github.com/sgl-project/sglang/pull/58925) | merged | [Doc] [NPU] cookbook: Document Ascend Docker setup for DeepSeek-V4.1 Flash-1214 | `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` |
| 2026-12-18 | [#56529](https://github.com/sgl-project/sglang/pull/56529) | merged | [Fix] deepseek-v4.1: Recompute MoE shard counts for eager SWA tails | `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-12-19 | [#44129](https://github.com/sgl-project/sglang/pull/44129) | merged | [Fix] mm: encode a multimodal item once per request in chunked prefill | `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-12-20 | [#59930](https://github.com/sgl-project/sglang/pull/59930) | merged | [Perf] [NVIDIA] dsv41-flash: Speed up verification and MXFP4 serving on Hopper | `python/sglang/srt/models/deepseek_v4_mhc.py`, `test/registered/unit/layers/test_dsv41_full_topk_cp.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| 2026-12-21 | [#54707](https://github.com/sgl-project/sglang/pull/54707) | merged | [Perf] dspark: Fuse RMSNorm+MXFP8 quantization and zero-copy commit-KV projection | `python/sglang/srt/models/deepseek_v4_dspark.py`, `test/registered/spec/dspark/test_dspark_commit_kv_mxfp8.py`, `python/sglang/kernels/plugin_kernels/nvidia/deepseek_v41/mxfp8.py` |
| 2026-12-21 | [#55746](https://github.com/sgl-project/sglang/pull/55746) | merged | [Perf] multimodal: Take MiniMax-M3 and DeepSeek-V4.1 per-image work off the tokenizer event loop | `test/registered/unit/multimodal/test_deepseek_v41_processor.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py` |
| 2026-12-22 | [#55624](https://github.com/sgl-project/sglang/pull/55624) | merged | [Fix] deepseek-v4.1: Clamp amax before scaling FP8 KV rows | `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py`, `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` |
| 2026-12-22 | [#60078](https://github.com/sgl-project/sglang/pull/60078) | merged | [Perf] [NVIDIA] dsv41: Shard static verify indexer rows on SM120 | `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py`, `python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py`, `python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py` |
| 2026-12-22 | [#45729](https://github.com/sgl-project/sglang/pull/45729) | merged | [Feat] [NVIDIA] Deepseek-V4.1: Enable decode DP with Prefill CP on a colocate worker | `test/registered/unit/layers/test_dsv41_cp_decode_dp.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-12-22 | [#60407](https://github.com/sgl-project/sglang/pull/60407) | merged | [Test] [NPU] HiCache: Fix zero L2 host hit rate in DeepSeek-V4.1-Flash 1P1D Mooncake case | `test/registered/npu/basic_function/HiCache/mooncake/test_npu_deepseek_v4_1_flash_1017_w4a8_1p1d_16p_mooncake.py` |
| 2026-12-22 | [#54844](https://github.com/sgl-project/sglang/pull/54844) | merged | [Perf] [AMD] dsv4: aiter MegaMoEv2 fused routes and ROCm router gate for V4.1 DEP on HIP | `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-12-22 | [#60546](https://github.com/sgl-project/sglang/pull/60546) | merged | [Fix] [AMD] deepseek-v4.1: Fix server startup crash on ROCm after #45729 | `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` |
| 2026-12-23 | [#53720](https://github.com/sgl-project/sglang/pull/53720) | merged | [Feat] [NPU] deepseek-v4.1: Support encoder and decoder SWA bounded replay for A5 | `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-12-24 | [#60833](https://github.com/sgl-project/sglang/pull/60833) | merged | [Doc] [AMD] cookbook: Add DeepSeek-V4.1-Flash MI355X DEP8 AgentX recipe | `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx` |
| 2026-12-24 | [#58559](https://github.com/sgl-project/sglang/pull/58559) | merged | [Perf] multimodal/cache: Serve resent DeepSeek-V4.1 screenshots from the preprocess cache | `test/registered/unit/multimodal/test_deepseek_v41_processor.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py`, `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` |
| 2026-12-25 | [#54400](https://github.com/sgl-project/sglang/pull/54400) | merged | [Feat] [NPU] deepseek-v4.1: Support interleaved prefill context parallelism | `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py` |
| 2026-12-25 | [#61346](https://github.com/sgl-project/sglang/pull/61346) | merged | [CI] test: Trim anti-pattern and niche-hardware CPU unit tests | `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`, `test/registered/unit/models/test_deepseek_v4_boundary.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` |

## 逐 PR diff 审计卡

### PR #38802 - Add DeepSeek-V4.1 Flash cookbook

- 链接: https://github.com/sgl-project/sglang/pull/38802
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `69777c4d36c0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+584/-2，可读 patch 616 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` added +375/-0 (375 lines); hunks: -0,0 +1,375；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` added +190/-0 (190 lines); hunks: -0,0 +1,190；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` added +375/-0 (375 lines); hunks: -0,0 +1,375
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` added +190/-0 (190 lines); hunks: -0,0 +1,190
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -0,0 +1,375 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+//
+// Cells marked `verified` are transcribed from recorded runs on that hardware with
+// real weights. DP-Attention, DeepEP and MegaMoE are absent by design: they have
+// never been enabled on this model. EP is set equal to TP on every shape here.
+export const config = {
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -0,0 +1,190 @@
+---
+title: DeepSeek-V4.1
+description: "Deploy DeepSeek-V4.1 Flash with SGLang — launch recipes, feature compatibility, and tuning notes for GB300, H200, B200, B300 and MI350X."
+tag: NEW
+---
+## Deployment
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx
@@ -1,7 +1,6 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` added +375/-0; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` added +190/-0; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/cookbook/autoregressive/intro.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38839 - Fix the DeepSeek-V4.1 reasoning example and make every NVIDIA cell start

- 链接: https://github.com/sgl-project/sglang/pull/38839
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `5caafd2118b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+16/-5，可读 patch 80 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +11/-4 (15 lines); hunks: -235,8 +235,8 @@ export const config = {; -271,10 +271,14 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +5/-1 (6 lines); hunks: -114,6 +114,8 @@ Overriding them is the most common cause of a disappointing...; -123,6 +125,7 @@ client = OpenAI(base_url="http://localhost:30000/v1", api_ke...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +11/-4 (15 lines); hunks: -235,8 +235,8 @@ export const config = {; -271,10 +271,14 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +5/-1 (6 lines); hunks: -114,6 +114,8 @@ Overriding them is the most common cause of a disappointing...; -123,6 +125,7 @@ client = OpenAI(base_url="http://localhost:30000/v1", api_ke...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -235,8 +235,8 @@ export const config = {
-    // ---------- B200 / B300: verification round open. Mirrors the GB300 recipe
-    // because the kernels dispatch by architecture family. ----------
+    // ---------- B200: verification round open. Mirrors the GB300 recipe because
+    // the kernels dispatch by architecture family. ----------
@@ -271,10 +271,14 @@ export const config = {
+    // ---------- B300: 4x B300, TP4 + EP4. Same recipe as GB300 — the kernels
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -114,6 +114,8 @@ Overriding them is the most common cause of a disappointing measurement: it leav
+The parser can only split a thinking block the model actually produced, and **thinking is off by default** (`SGLANG_DEFAULT_THINKING=false`). Sending `reasoning_effort` turns it o
@@ -123,6 +125,7 @@ client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
+    reasoning_effort="high",
@@ -131,7 +134,7 @@ print("Answer:", msg.content)
-Reasoning effort is part of the request contract for this model: send `reasoning_effort` on the request, either as a tier or as an integer budget. Tiers with no V4.1 counterpart (
+On the request, `reasoning_effort` accepts the tiers `low`, `high`, `xhigh` and `max`, or a float in `[0.0, 0.99]` that maps onto the model's 1–100 budget. An integer budget is re
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +11/-4; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +5/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38844 - [Cookbook] DeepSeek-V4.1: add the HiCache L2 knob to the Playground

- 链接: https://github.com/sgl-project/sglang/pull/38844
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `a37ded1693f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+25/-0，可读 patch 36 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +13/-0 (13 lines); hunks: -114,6 +114,19 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +12/-0 (12 lines); hunks: -188,3 +188,15 @@ Prefill/decode disaggregation is validated token-identical...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +13/-0 (13 lines); hunks: -114,6 +114,19 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +12/-0 (12 lines); hunks: -188,3 +188,15 @@ Prefill/decode disaggregation is validated token-identical...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -114,6 +114,19 @@ export const config = {
+    // GPU → CPU KV offload (L2 only; no storage tier). Hidden on MI350X: both
+    // ROCm cells run `--disable-radix-cache`, which the server rejects alongside
+    // `--enable-hierarchical-cache`.
+    hicache: {
+      excludesHw: ["mi350x"],
+      writePolicies: [
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -188,3 +188,15 @@ Prefill/decode disaggregation is validated token-identical against a single serv
+### 3.5 HiCache (Hierarchical KV Caching)
+HiCache extends RadixAttention with a hierarchy of KV cache tiers, significantly expanding effective context capacity for long-context and multi-turn scenarios.
+To enable HiCache, open the **HiCache** card in the [Playground above](#playground) and flip **Enable**: the Playground emits `--enable-hierarchical-cache` on top of the recipe's
+The Write policy knob controls the GPU → CPU write and defaults to `write_through` (the upstream default): every page is mirrored to the CPU tier as it is written. `write_through_
+The card is not offered on MI350X: the ROCm recipes run `--disable-radix-cache`, and the server rejects that alongside `--enable-hierarchical-cache`.
+Only the L2 tier is exposed here. For the storage (L3) tier and the canonical flag set, see the [HiCache best-practices recipe](../../../docs/advanced_features/hicache_best_practi
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +13/-0; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +12/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38861 - Make the remaining DeepSeek-V4.1 NVIDIA cells start

- 链接: https://github.com/sgl-project/sglang/pull/38861
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `4b7331fb7770`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+31/-14，可读 patch 130 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +31/-14 (45 lines); hunks: -1,8 +1,16; -169,6 +177,8 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +31/-14 (45 lines); hunks: -1,8 +1,16; -169,6 +177,8 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -1,8 +1,16 @@
-// real weights. DP-Attention, DeepEP and MegaMoE are absent by design: they have
-// never been enabled on this model. EP is set equal to TP on every shape here.
+// real weights.
+//
+// Every DSpark cell caps --cuda-graph-max-bs-decode: the derived batch list does
+// not fit while capturing the DSpark decode graphs, on any NVIDIA platform. The
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +31/-14
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38947 - [Refactor] Clarify DeepSeek V4 metadata names for V4.1

- 链接: https://github.com/sgl-project/sglang/pull/38947
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`；关联提交 `dc5f59c3a2c4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+123/-220，可读 patch 924 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +18/-49 (67 lines); hunks: -162,8 +162,7 @@ class DSV4AttnMetadata:; -181,7 +180,7 @@ class DSV4AttnMetadata:; symbols: DSV4AttnMetadata, positions, get_flashmla_metadata, copy_，涉及 `DSV4AttnMetadata, positions, get_flashmla_metadata`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +14/-27 (41 lines); hunks: -179,8 +179,7 @@ class DSV4AttnMetadata:; -205,7 +204,7 @@ class DSV4AttnMetadata:; symbols: DSV4AttnMetadata, positions, get_flashmla_metadata, copy_，涉及 `DSV4AttnMetadata, positions, get_flashmla_metadata`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +17/-27 (44 lines); hunks: -42,9 +42,8 @@ def get_compress_state_ring_size(; -56,9 +55,8 @@ def get_compress_state_ring_size(; symbols: get_compress_state_ring_size, get_compress_state_write_pad, __init__，涉及 `get_compress_state_ring_size, get_compress_state_write_pad, __init__`；`test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +5/-13 (18 lines); hunks: -365,7 +365,7 @@ def _make_core_metadata(self, base: int):; -377,10 +377,7 @@ def test_bcg_is_explicit_and_dsv4_backend_opt_in_only(self):; symbols: _make_core_metadata, test_bcg_is_explicit_and_dsv4_backend_opt_in_only, test_refresh_replay_metadata_preserves_captured_tensor_storage, test_sparse_prefill_c128_uses_live_extent，涉及 `_make_core_metadata, test_bcg_is_explicit_and_dsv4_backend_opt_in_only, test_refresh_replay_metadata_preserves_captured_tensor_storage`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +18/-49 (67 lines); hunks: -162,8 +162,7 @@ class DSV4AttnMetadata:; -181,7 +180,7 @@ class DSV4AttnMetadata:; symbols: DSV4AttnMetadata, positions, get_flashmla_metadata, copy_
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +14/-27 (41 lines); hunks: -179,8 +179,7 @@ class DSV4AttnMetadata:; -205,7 +204,7 @@ class DSV4AttnMetadata:; symbols: DSV4AttnMetadata, positions, get_flashmla_metadata, copy_
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +17/-27 (44 lines); hunks: -42,9 +42,8 @@ def get_compress_state_ring_size(; -56,9 +55,8 @@ def get_compress_state_ring_size(; symbols: get_compress_state_ring_size, get_compress_state_write_pad, __init__
  - `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +5/-13 (18 lines); hunks: -365,7 +365,7 @@ def _make_core_metadata(self, base: int):; -377,10 +377,7 @@ def test_bcg_is_explicit_and_dsv4_backend_opt_in_only(self):; symbols: _make_core_metadata, test_bcg_is_explicit_and_dsv4_backend_opt_in_only, test_refresh_replay_metadata_preserves_captured_tensor_storage, test_sparse_prefill_c128_uses_live_extent
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -162,8 +162,7 @@ class DSV4AttnMetadata:
-    # SWA KV-store write target (out_cache_loc translated to SWA space), computed
-    # once per iteration in make_core_attn_metadata and read by the store path.
+    # Shared by all layer stores; locations are in SWA space.
@@ -181,7 +180,7 @@ class DSV4AttnMetadata:
-    c1_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
+    c0_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -179,8 +179,7 @@ class DSV4AttnMetadata:
-    # SWA KV-store write target (out_cache_loc translated to SWA space), computed
-    # once per iteration in make_core_attn_metadata and read by the store path.
+    # Shared by all layer stores; locations are in SWA space.
@@ -205,7 +204,7 @@ class DSV4AttnMetadata:
-    c1_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
+    c0_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -42,9 +42,8 @@ def get_compress_state_ring_size(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +18/-49; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +14/-27; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +17/-27
  - tests: `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +5/-13
- 验证与风险: diff 自带测试面 `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`, `test/registered/unit/disaggregation/test_disaggregation_wire.py`, `test/registered/unit/layers/test_dsv4_nonpaged_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39646 - dsv4.1: standalone kernels and Python wrappers

- 链接: https://github.com/sgl-project/sglang/pull/39646
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh`；关联提交 `91f691c49077`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+2741/-19，可读 patch 2848 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh` added +276/-0 (276 lines); hunks: -0,0 +1,276。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh` added +276/-0 (276 lines); hunks: -0,0 +1,276
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh
@@ -0,0 +1,276 @@
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.h>
+#include <sgl_kernel/utils.cuh>
+#include <tvm/ffi/container/tensor.h>
+#include <cstdint>
+// Tile-scheduler metadata for FlashMLA's split-KV decode.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh` added +276/-0
- 验证与风险: diff 自带测试面 `test/registered/kernel/attention/test_dsv4_q_rope_store.py`, `test/registered/kernel/attention/test_flashmla_sched_meta.py`, `test/registered/kernel/layernorm/test_mxfp8_epilogue.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39648 - dsv4.1: Top-k kernels and candidate selection

- 链接: https://github.com/sgl-project/sglang/pull/39648
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/candidate_block_table.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh`, `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh`；关联提交 `faaff1eca887`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+1754/-526，可读 patch 3053 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh` modified +338/-314 (652 lines); hunks: -7,11 +7,11; -23,52 +23,48；`python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh` added +440/-0 (440 lines); hunks: -0,0 +1,440；`python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh` modified +239/-162 (401 lines); hunks: -20,9 +20,9; -38,27 +38,14 @@ enum class TopKMode {; symbols: TopKMode，涉及 `TopKMode`；`python/sglang/kernels/jit/csrc/deepseek_v4/candidate_block_table.cuh` added +218/-0 (218 lines); hunks: -0,0 +1,218。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh` modified +338/-314 (652 lines); hunks: -7,11 +7,11; -23,52 +23,48
  - `python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh` added +440/-0 (440 lines); hunks: -0,0 +1,440
  - `python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh` modified +239/-162 (401 lines); hunks: -20,9 +20,9; -38,27 +38,14 @@ enum class TopKMode {; symbols: TopKMode
  - `python/sglang/kernels/jit/csrc/deepseek_v4/candidate_block_table.cuh` added +218/-0 (218 lines); hunks: -0,0 +1,218
  - `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh` added +155/-0 (155 lines); hunks: -0,0 +1,155
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh
@@ -7,11 +7,11 @@
-///  - the output is the page-table transform of the selected raw indices
-///    (`TopKProblem::emit` then `transform_output`).
+///  - the dispatcher optionally transforms selected raw indices through a page
+///    table after the device implementation writes them.
-///  - the cluster size is fixed at 8 (dynamic persistent clusters are hard).
+///  - the dispatcher selects cluster size 8 or 16 from the probed occupancy.
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh
@@ -0,0 +1,440 @@
+/**
+ * \brief DeepSeek-V4.1's bf16 top-k kernel for short rows (<= 16384 scores)
+ * Adapted from https://github.com/deepseek-ai/DeepSelect
+ * Plain SIMT (no tensor cores or clusters), tuned for 16384-wide rows with k = 512.
+ */
+#pragma once
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh
@@ -20,9 +20,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh` modified +338/-314; `python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh` added +440/-0; `python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh` modified +239/-162; `python/sglang/kernels/jit/csrc/deepseek_v4/candidate_block_table.cuh` added +218/-0; `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh` added +155/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/kits/dsa_metadata_kit.py`, `test/registered/kernels/benchmark/attention/bench_topk.py`, `test/registered/kernels/ops/attention/test_topk_v2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39652 - dsv4.1: compression, KV I/O, and metadata kernels

- 链接: https://github.com/sgl-project/sglang/pull/39652
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/c_plan.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/fused_norm_rope_v2.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` 等 8 个文件；关联提交 `13d593b6cf88`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+2102/-279，可读 patch 2789 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh` added +398/-0 (398 lines); hunks: -0,0 +1,398；`python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh` added +312/-0 (312 lines); hunks: -0,0 +1,312；`python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: KVLayout，涉及 `KVLayout`；`python/sglang/kernels/jit/csrc/deepseek_v4/store.cuh` modified +137/-24 (161 lines); hunks: -8,13 +8,15; -29,12 +31,21 @@ struct FusedStoreCacheParam {。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh` added +398/-0 (398 lines); hunks: -0,0 +1,398
  - `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh` added +312/-0 (312 lines); hunks: -0,0 +1,312
  - `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: KVLayout
  - `python/sglang/kernels/jit/csrc/deepseek_v4/store.cuh` modified +137/-24 (161 lines); hunks: -8,13 +8,15; -29,12 +31,21 @@ struct FusedStoreCacheParam {
  - `python/sglang/kernels/jit/csrc/deepseek_v4/fused_norm_rope_v2.cuh` modified +50/-11 (61 lines); hunks: -9,6 +9,7; -386,14 +387,16 @@ constexpr int64_t kFp8TwoPoolRowBytes = 512;
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh
@@ -0,0 +1,398 @@
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.h>
+#include <sgl_kernel/math.cuh>
+#include <sgl_kernel/type.cuh>
+#include <sgl_kernel/utils.cuh>
+#include <sgl_kernel/vec.cuh>
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh
@@ -0,0 +1,312 @@
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.h>
+#include <sgl_kernel/math.cuh>
+#include <sgl_kernel/type.cuh>
+#include <sgl_kernel/utils.cuh>
+#include <sgl_kernel/vec.cuh>
diff -- python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh
@@ -0,0 +1,212 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh` added +398/-0; `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh` added +312/-0; `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` added +212/-0; `python/sglang/kernels/jit/csrc/deepseek_v4/store.cuh` modified +137/-24; `python/sglang/kernels/jit/csrc/deepseek_v4/fused_norm_rope_v2.cuh` modified +50/-11; `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/fp4_utils.cuh` added +60/-0
- 验证与风险: diff 自带测试面 `test/registered/kernel/attention/test_deepseek_v4_compress_plan_bounds.py`, `test/registered/kernels/ops/attention/test_deepseek_v4_compress_plan_draft_pad.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39656 - dsv4.1: RoPE and FP4 packing kernels

- 链接: https://github.com/sgl-project/sglang/pull/39656
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh`；关联提交 `c2443458e179`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+864/-5，可读 patch 930 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` added +441/-0 (441 lines); hunks: -0,0 +1,441。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` added +441/-0 (441 lines); hunks: -0,0 +1,441
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh
@@ -0,0 +1,441 @@
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.h>
+#include <sgl_kernel/math.cuh>
+#include <sgl_kernel/type.cuh>
+#include <sgl_kernel/utils.cuh>
+#include <sgl_kernel/vec.cuh>
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` added +441/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh`, `python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py`, `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_rope.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #39677 - dsv4.1: Rust extension modules for image preprocessing, KV pool names, and PD bootstrap

- 链接: https://github.com/sgl-project/sglang/pull/39677
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-mm/src/dsv41/mod.rs`；关联提交 `2f7d04da5d2a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+197/-0，可读 patch 284 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/sglang-mm/src/dsv41/mod.rs` added +139/-0 (139 lines); hunks: -0,0 +1,139。
- 代码 diff 细节:
  - `rust/sglang-mm/src/dsv41/mod.rs` added +139/-0 (139 lines); hunks: -0,0 +1,139
- 关键代码摘录:

```diff
diff -- rust/sglang-mm/src/dsv41/mod.rs
@@ -0,0 +1,139 @@
+//! V4.1 PIL bicubic resize, centered padding and CHW patch packing.
+use crate::common::{par, resize};
+use half::bf16;
+pub struct ImagePlan {
+    pub out_h: usize,
+    pub out_w: usize,
```

- 提取文件（未人工审阅）:
  - other: `rust/sglang-mm/src/dsv41/mod.rs` added +139/-0
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #39665 - dsv4.1: chat encoding and tool parsing

- 链接: https://github.com/sgl-project/sglang/pull/39665
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/entrypoints/openai/encoding_dsv41.py`；关联提交 `464fffbec8d0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+1034/-58，可读 patch 1332 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` added +705/-0 (705 lines); hunks: -0,0 +1,705; symbols: to_json, tools_from_openai_format, tool_calls_from_openai_format, encode_arguments_to_dsml，涉及 `to_json, tools_from_openai_format, tool_calls_from_openai_format`。
- 代码 diff 细节:
  - `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` added +705/-0 (705 lines); hunks: -0,0 +1,705; symbols: to_json, tools_from_openai_format, tool_calls_from_openai_format, encode_arguments_to_dsml
- 关键代码摘录:

```diff
diff -- python/sglang/srt/entrypoints/openai/encoding_dsv41.py
@@ -0,0 +1,705 @@
+# Adapted from the DeepSeek-V4.1 release reference implementation.
+"""Encode DeepSeek-V4.1 chat messages.
+Mid-conversation system messages trigger the assistant generation header.
+"""
+import copy
+import json
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` added +705/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/entrypoints/openai/test_serving_chat.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39668 - dsv4.1: vision tower and image preprocessing

- 链接: https://github.com/sgl-project/sglang/pull/39668
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v41_vit.py`, `python/sglang/srt/multimodal/deepseek_v41_image_processing.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py`；关联提交 `c89c63fa3895`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+493/-2，可读 patch 546 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` added +200/-0 (200 lines); hunks: -0,0 +1,200; symbols: num_image_tokens, llm_grid, solve_resize_ratio, safe_resize，涉及 `num_image_tokens, llm_grid, solve_resize_ratio`；`python/sglang/srt/models/deepseek_v41_vit.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: _rms_norm, get_vision_cos_sin, apply_rotary, PatchEmbed，涉及 `_rms_norm, get_vision_cos_sin, apply_rotary`；`python/sglang/srt/multimodal/processors/deepseek_v41.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: DeepseekV41ImageProcessor, __init__, preprocess_fingerprint_payload, process_mm_data_async，涉及 `DeepseekV41ImageProcessor, __init__, preprocess_fingerprint_payload`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` added +200/-0 (200 lines); hunks: -0,0 +1,200; symbols: num_image_tokens, llm_grid, solve_resize_ratio, safe_resize
  - `python/sglang/srt/models/deepseek_v41_vit.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: _rms_norm, get_vision_cos_sin, apply_rotary, PatchEmbed
  - `python/sglang/srt/multimodal/processors/deepseek_v41.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: DeepseekV41ImageProcessor, __init__, preprocess_fingerprint_payload, process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/deepseek_v41_image_processing.py
@@ -0,0 +1,200 @@
+"""Image preprocessing.
+An image becomes a `n_vit_h x n_vit_w` patch grid for the ViT and a `n_llm_h x n_llm_w` token grid
+after the 3x3 aligner downsample, which the LLM sees as
+    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
+Every one of those positions carries `image_token_id` in `input_ids`; only the token type tells them
+apart. The IMAGE slots are filled with aligner rows in reading order.
diff -- python/sglang/srt/models/deepseek_v41_vit.py
@@ -0,0 +1,151 @@
+"""DeepSeek-V4.1 vision tower and aligner."""
+from functools import lru_cache
+import torch
+import torch.nn.functional as F
+from torch import nn
+from sglang.srt.layers.attention.vision import (
diff -- python/sglang/srt/multimodal/processors/deepseek_v41.py
@@ -0,0 +1,127 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` added +200/-0; `python/sglang/srt/models/deepseek_v41_vit.py` added +151/-0; `python/sglang/srt/multimodal/processors/deepseek_v41.py` added +127/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/multimodal/test_processor_async_call_sites.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38798 - dsv4.1: remaining model and runtime integration

- 链接: https://github.com/sgl-project/sglang/pull/38798
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py`, `python/sglang/srt/configs/deepseek_v4.py`, `python/sglang/srt/configs/deepseek_v41.py` 等 19 个文件；关联提交 `a6cf05817f11`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 103 个文件，+8802/-718，可读 patch 11068 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2070/-101 (2171 lines)；`python/sglang/srt/models/deepseek_v4.py` modified +1520/-105 (1625 lines); hunks: -5,6 +5,7; -29,7 +30,13; symbols: _get_mhc_ops, wo_a_fp8_gemm_enabled, _wo_a_aiter_gemm_eligible, _apply_wo_a_bf16_matmul，涉及 `_get_mhc_ops, wo_a_fp8_gemm_enabled, _wo_a_aiter_gemm_eligible`；`python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` added +266/-0 (266 lines); hunks: -0,0 +1,266; symbols: _rope_fq4, RMSNorm, __init__, forward，涉及 `_rope_fq4, RMSNorm, __init__`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +191/-18 (209 lines); hunks: -1,5 +1,6; -17,6 +18,7; symbols: _compute_q, forward, MarkovW2ShardGeometry, DSparkV4MarkovHead，涉及 `_compute_q, forward, MarkovW2ShardGeometry`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2070/-101 (2171 lines)
  - `python/sglang/srt/models/deepseek_v4.py` modified +1520/-105 (1625 lines); hunks: -5,6 +5,7; -29,7 +30,13; symbols: _get_mhc_ops, wo_a_fp8_gemm_enabled, _wo_a_aiter_gemm_eligible, _apply_wo_a_bf16_matmul
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` added +266/-0 (266 lines); hunks: -0,0 +1,266; symbols: _rope_fq4, RMSNorm, __init__, forward
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +191/-18 (209 lines); hunks: -1,5 +1,6; -17,6 +18,7; symbols: _compute_q, forward, MarkovW2ShardGeometry, DSparkV4MarkovHead
  - `python/sglang/srt/multimodal/dsv41/vl_routing.py` added +106/-0 (106 lines); hunks: -0,0 +1,106; symbols: _scale_fused_shared_weights, vision_topk
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -5,6 +5,7 @@
+from types import SimpleNamespace
@@ -29,7 +30,13 @@
+from sglang.kernels.ops.attention.dsv4.wo_a_bf16 import (
+    wo_a_bf16_gemv,
+    wo_a_bf16_small_batch,
+    wo_a_bf16_small_batch_mxfp8,
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -0,0 +1,266 @@
+"""DeepSeek V4.1 ratio-1/2 compressors and indexers.
+Only kv_source layers own compressed latents; later layers of the same ratio
+share that storage.
+"""
+from __future__ import annotations
+from typing import Optional, Tuple
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -1,5 +1,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2070/-101; `python/sglang/srt/models/deepseek_v4.py` modified +1520/-105; `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` added +266/-0; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +191/-18; `python/sglang/srt/multimodal/dsv41/vl_routing.py` added +106/-0; `python/sglang/srt/configs/deepseek_v41.py` added +88/-0
  - tests: `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py` modified +4/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`, `test/registered/kernels/ops/attention/test_q8kv8_sparse_prefill_backend.py`, `test/registered/spec/dspark/test_dspark_draft_path_default.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39704 - [DSV4.1] Reduce mHC, metadata and small-batch router overhead

- 链接: https://github.com/sgl-project/sglang/pull/39704
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `7fac84b6391b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+1039/-59，可读 patch 1456 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +260/-37 (297 lines); hunks: -2494,24 +2494,41 @@ def forward(; -3149,6 +3166,7 @@ def _hc_combine(; symbols: forward, _hc_combine, combine_and_norm, _hc_mix_and_combine，涉及 `forward, _hc_combine, combine_and_norm`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1 (2 lines); hunks: -4294,7 +4294,7 @@ def make_core_attn_metadata(; symbols: make_core_attn_metadata，涉及 `make_core_attn_metadata`；`python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh` added +190/-0 (190 lines); hunks: -0,0 +1,190。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +260/-37 (297 lines); hunks: -2494,24 +2494,41 @@ def forward(; -3149,6 +3166,7 @@ def _hc_combine(; symbols: forward, _hc_combine, combine_and_norm, _hc_mix_and_combine
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1 (2 lines); hunks: -4294,7 +4294,7 @@ def make_core_attn_metadata(; symbols: make_core_attn_metadata
  - `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh` added +190/-0 (190 lines); hunks: -0,0 +1,190
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -2494,24 +2494,41 @@ def forward(
-        if mhc is not None:
+        if mhc is not None and mhc.overlap_only:
+            mhc.start_stats_before_all_reduce()
+            o = attn_tp_all_reduce(o)
+        elif mhc is not None:
-            o, mhc.output, mhc.normalized = all_reduce_mhc_norm(
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -4294,7 +4294,7 @@ def make_core_attn_metadata(
-            and 0 < seq_lens_casual.numel() <= 8
+            and 0 < seq_lens_casual.numel() <= 384
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh
@@ -0,0 +1,190 @@
+// Prefill mHC post/combine/RMSNorm with the original BF16 intermediates.
+// Stage the collapsed row in shared memory to bound register use while preserving
+// the original Triton prefill normalization reduction and PTX arithmetic.
+#pragma once
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +260/-37; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1; `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh` added +190/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_fp4_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39957 - [DSV4.1] Big fused wo_a quant

- 链接: https://github.com/sgl-project/sglang/pull/39957
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py`；关联提交 `d1acbe07467e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+1070/-27，可读 patch 1236 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +53/-22 (75 lines); hunks: -30,7 +30,9; -443,6 +445,11 @@ def _wo_a_aiter_gemm_eligible(; symbols: _wo_a_aiter_gemm_eligible, _fused_wo_a_arch_supported, _apply_wo_a_bf16_matmul, __init__，涉及 `_wo_a_aiter_gemm_eligible, _fused_wo_a_arch_supported, _apply_wo_a_bf16_matmul`；`test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py` modified +1/-0 (1 lines); hunks: -78,6 +78,7 @@ def __init__(self, rank=3):; symbols: __init__，涉及 `__init__`；`python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh` added +806/-0 (806 lines); hunks: -0,0 +1,806。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +53/-22 (75 lines); hunks: -30,7 +30,9; -443,6 +445,11 @@ def _wo_a_aiter_gemm_eligible(; symbols: _wo_a_aiter_gemm_eligible, _fused_wo_a_arch_supported, _apply_wo_a_bf16_matmul, __init__
  - `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py` modified +1/-0 (1 lines); hunks: -78,6 +78,7 @@ def __init__(self, rank=3):; symbols: __init__
  - `python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh` added +806/-0 (806 lines); hunks: -0,0 +1,806
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -30,7 +30,9 @@
-from sglang.kernels.ops.attention.dsv4.wo_a_bf16 import (
+from sglang.kernels.ops.attention.dsv4.wo_a import MAX_M as _FUSED_WO_A_MAX_TOKENS
+from sglang.kernels.ops.attention.dsv4.wo_a import (
+    fused_rope_wo_a_bf16,
@@ -443,6 +445,11 @@ def _wo_a_aiter_gemm_eligible(
+@functools.lru_cache(maxsize=1)
diff -- test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py
@@ -78,6 +78,7 @@ def __init__(self, rank=3):
+        self.use_fused_wo_a = False
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh
@@ -0,0 +1,806 @@
+// Fused inverse-RoPE + grouped WO-A BF16 GEMM + MXFP8 quantization, SM100.
+//
+// Collapses three launches on the DSV4 decode/verify path (fused_rope_inplace,
+// _wo_a_partial, _wo_a_reduce_quant) into one cluster-launched kernel.
+//
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +53/-22; `python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh` added +806/-0
  - tests: `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py` modified +1/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_wo_a_fused.py`, `test/registered/kernels/ops/layernorm/test_mxfp8_epilogue.py`, `test/registered/unit/layers/quantization/test_fp8_blockwise_linear_backends.py`, `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40217 - [DeepSeek-V4.1] Bound dense prefill indexer memory

- 链接: https://github.com/sgl-project/sglang/pull/40217
- 状态/时间: merged / 2026-09-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`；关联提交 `95521da18df4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+641/-94，可读 patch 830 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +29/-84 (113 lines); hunks: -19,7 +19,6; -61,6 +60,7; symbols: _has_dense_fp4_indexer, _dense_fp4_mqa_logits, _low_ratio_source_projections, enter_late_layer_tail，涉及 `_has_dense_fp4_indexer, _dense_fp4_mqa_logits, _low_ratio_source_projections`；`test/registered/unit/layers/test_dsv41_candidate_blocks.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: TestPrefillCandidateBlocks, test_causal_partial_blocks_and_forced_newest_block, test_underfilled_and_empty_candidates, test_replay_tail_keeps_request_boundaries_and_empty_tails，涉及 `TestPrefillCandidateBlocks, test_causal_partial_blocks_and_forced_newest_block, test_underfilled_and_empty_candidates`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +29/-84 (113 lines); hunks: -19,7 +19,6; -61,6 +60,7; symbols: _has_dense_fp4_indexer, _dense_fp4_mqa_logits, _low_ratio_source_projections, enter_late_layer_tail
  - `test/registered/unit/layers/test_dsv41_candidate_blocks.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: TestPrefillCandidateBlocks, test_causal_partial_blocks_and_forced_newest_block, test_underfilled_and_empty_candidates, test_replay_tail_keeps_request_boundaries_and_empty_tails
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -19,7 +19,6 @@
-from sglang.kernels.ops.attention.dsv4 import topk_transform_ragged_v2
@@ -61,6 +60,7 @@
+    PrefillCandidateBlocks,
@@ -71,6 +71,7 @@
+from sglang.srt.layers.attention.dsv4.dense_prefill_indexer import dense_prefill_topk
@@ -313,21 +314,6 @@ def _has_dense_fp4_indexer() -> bool:
diff -- test/registered/unit/layers/test_dsv41_candidate_blocks.py
@@ -0,0 +1,86 @@
+import unittest
+import torch
+from sglang.srt.layers.attention.dsv4.candidate_indexer import (
+    PrefillCandidateBlocks,
+    candidate_block_mask,
+    select_candidate_block_ids,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +29/-84
  - tests: `test/registered/unit/layers/test_dsv41_candidate_blocks.py` added +86/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_dense_prefill_indexer.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39026 - feat: use XGrammar V4.1 DSML parameter constraints

- 链接: https://github.com/sgl-project/sglang/pull/39026
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/deepseekv41_detector.py`, `test/registered/unit/function_call/test_deepseekv41_detector.py`；关联提交 `ae7a516ba723`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 17 个文件，+380/-97，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_deepseekv41_detector.py` added +337/-0 (337 lines)；`python/sglang/srt/function_call/deepseekv41_detector.py` modified +3/-83 (86 lines)。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_deepseekv41_detector.py` added +337/-0 (337 lines)
  - `python/sglang/srt/function_call/deepseekv41_detector.py` modified +3/-83 (86 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_deepseekv41_detector.py` added +337/-0
  - runtime: `python/sglang/srt/function_call/deepseekv41_detector.py` modified +3/-83
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_deepseekv41_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40352 - [DSv4.1] Score prefill consumer index layers on candidate blocks with DeepGEMM

- 链接: https://github.com/sgl-project/sglang/pull/40352
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`；关联提交 `c79510cc2a33`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+753/-105，可读 patch 1028 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +85/-76 (161 lines); hunks: -60,7 +60,9; -71,7 +73,7; symbols: _maybe_precompute_flashmla_sched_meta, _expand_index_page_table, init_forward_metadata_indexer, _low_ratio_prefill_indexer_metadata，涉及 `_maybe_precompute_flashmla_sched_meta, _expand_index_page_table, init_forward_metadata_indexer`；`test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: Case, make_case, rows_of, reference_blocks，涉及 `Case, make_case, rows_of`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +85/-76 (161 lines); hunks: -60,7 +60,9; -71,7 +73,7; symbols: _maybe_precompute_flashmla_sched_meta, _expand_index_page_table, init_forward_metadata_indexer, _low_ratio_prefill_indexer_metadata
  - `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: Case, make_case, rows_of, reference_blocks
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -60,7 +60,9 @@
-    PrefillCandidateBlocks,
+    PrefillIndexerInputs,
+    cut_request_masks,
+    expand_index_page_table,
@@ -71,7 +73,7 @@
-from sglang.srt.layers.attention.dsv4.dense_prefill_indexer import dense_prefill_topk
diff -- test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py
@@ -0,0 +1,229 @@
+"""The DeepGEMM two-level indexer on the dense prefill path against the torch
+block selection and the dense implementation of the same protocol."""
+import unittest
+from typing import NamedTuple
+import msgspec
+import torch
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +85/-76
  - tests: `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` added +229/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40637 - [Fix] Handle chunked paged MQA metadata in DSV4.1 eager forwards

- 链接: https://github.com/sgl-project/sglang/pull/40637
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `4cbf290fb9e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+281/-25，可读 patch 399 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +38/-11 (49 lines); hunks: -3447,17 +3447,44 @@ def _low_ratio_index_topk_decode(self, layer, x, q_lora,...; symbols: _low_ratio_index_topk_decode，涉及 `_low_ratio_index_topk_decode`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +38/-11 (49 lines); hunks: -3447,17 +3447,44 @@ def _low_ratio_index_topk_decode(self, layer, x, q_lora,...; symbols: _low_ratio_index_topk_decode
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -3447,17 +3447,44 @@ def _low_ratio_index_topk_decode(self, layer, x, q_lora, pos, req=None) -> None:
-        logits = deep_gemm_fp4_paged_mqa_logits(
-            (q_fp4, q_sf),
-            k_cache,
-            weights,
-            metadata.compressed_seq_lens,
-            metadata.page_table,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +38/-11
- 验证与风险: diff 自带测试面 `test/registered/unit/layers/test_dsv4_nonpaged_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39929 - [Bugfix] Align DeepSeek-V4.1 reasoning effort budgets

- 链接: https://github.com/sgl-project/sglang/pull/39929
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `python/sglang/srt/entrypoints/openai/encoding_dsv41.py`；关联提交 `6bbd689ab416`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-3，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` modified +2/-2 (4 lines); hunks: -66,8 +66,8；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -134,7 +134,7 @@ print("Answer:", msg.content)。
- 代码 diff 细节:
  - `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` modified +2/-2 (4 lines); hunks: -66,8 +66,8
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -134,7 +134,7 @@ print("Answer:", msg.content)
- 关键代码摘录:

```diff
diff -- python/sglang/srt/entrypoints/openai/encoding_dsv41.py
@@ -66,8 +66,8 @@
-    "low": 25,
-    "high": 50,
+    "low": 50,
+    "high": 75,
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -134,7 +134,7 @@ print("Answer:", msg.content)
-On the request, `reasoning_effort` accepts the tiers `low`, `high`, `xhigh` and `max`, or a float in `[0.0, 0.99]` that maps onto the model's 1–100 budget. An integer budget is re
+On the request, `reasoning_effort` accepts the tiers `low` (50), `high` (75), `xhigh` (75), and `max` (100), or a float in `[0.0, 0.99]` that maps onto the model's 1–100 budget. A
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` modified +2/-2
  - docs: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/entrypoints/openai/encoding_dsv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41018 - dsv4.1-amd: gfx950 MXFP8 matmul kernels and fp8-grid producers

- 链接: https://github.com/sgl-project/sglang/pull/41018
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/mxfp8_gemv_gfx95.cuh`；关联提交 `27e883a20d2d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+2287/-1，可读 patch 2321 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/mxfp8_gemv_gfx95.cuh` added +376/-0 (376 lines); hunks: -0,0 +1,376。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/mxfp8_gemv_gfx95.cuh` added +376/-0 (376 lines); hunks: -0,0 +1,376
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/mxfp8_gemv_gfx95.cuh
@@ -0,0 +1,376 @@
+// MXFP8 skinny GEMM for gfx950: out[M, N] bf16 = X[M, K] . W[N, K]^T, M <= 32, fp8 e4m3 operands,
+// one ue8m0 scale per 32 K on both sides, fp32 accumulation on v_mfma_scale_f32_16x16x128_f8f6f4.
+// The sum order is fixed by (tile, wave, step): repeated calls are bitwise equal, and a row's bits depend
+// on the config (its wave count), not on M.
+//
+// Operand layout of the 16x16x128 scaled MFMA (undocumented):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/mxfp8_gemv_gfx95.cuh` added +376/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/quantization/test_fp8_grid_producers_gfx95.py`, `test/registered/kernels/ops/quantization/test_mxfp8_amd_gfx95.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41125 - [DSv4.1] Move the low-ratio index top-k into dsv4/low_ratio_indexer

- 链接: https://github.com/sgl-project/sglang/pull/41125
- 状态/时间: merged / 2026-09-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`；关联提交 `8772916e06e6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+2253/-1683，可读 patch 4417 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +144/-560 (704 lines); hunks: -19,10 +19,6; -33,10 +29,6; symbols: _is_sm100_or_newer, _get_logical_forward_mode, _maybe_precompute_flashmla_sched_meta, _every_request_fits，涉及 `_is_sm100_or_newer, _get_logical_forward_mode, _maybe_precompute_flashmla_sched_meta`；`test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +83/-49 (132 lines); hunks: -3,82 +3,116; symbols: TestPrefillCandidateBlocks, id_sets, masked_topk, TestCandidateBlockIds，涉及 `TestPrefillCandidateBlocks, id_sets, masked_topk`；`test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +119/-59 (178 lines); hunks: -7,11 +7,12; -35,7 +36,10; symbols: Case, make_case, rows_of，涉及 `Case, make_case, rows_of`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +144/-560 (704 lines); hunks: -19,10 +19,6; -33,10 +29,6; symbols: _is_sm100_or_newer, _get_logical_forward_mode, _maybe_precompute_flashmla_sched_meta, _every_request_fits
  - `test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +83/-49 (132 lines); hunks: -3,82 +3,116; symbols: TestPrefillCandidateBlocks, id_sets, masked_topk, TestCandidateBlockIds
  - `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +119/-59 (178 lines); hunks: -7,11 +7,12; -35,7 +36,10; symbols: Case, make_case, rows_of
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -19,10 +19,6 @@
-from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
-    mask_topk_scores,
-    select_candidate_blocks,
-)
@@ -33,10 +29,6 @@
-from sglang.kernels.ops.attention.dsv4.fp4_indexer import fp4_index_logits_decode
diff -- test/registered/unit/layers/test_dsv41_candidate_blocks.py
@@ -3,82 +3,116 @@
-    candidate_block_mask,
-    select_candidate_blocks,
+    topk_among_blocks,
-from sglang.srt.layers.attention.dsv4.candidate_indexer import PrefillCandidateBlocks
+from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds
+from sglang.srt.layers.attention.dsv4.v41_indexer.types import get_tail_row_indices
diff -- test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py
@@ -7,11 +7,12 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +144/-560
  - tests: `test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +83/-49; `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +119/-59
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_dense_prefill_indexer.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`, `test/registered/unit/layers/test_dsv4_nonpaged_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41291 - [DSv4.1] Move the ratio-1/2 index top-k ops into kernels/ops/attention/dsv4

- 链接: https://github.com/sgl-project/sglang/pull/41291
- 状态/时间: merged / 2026-09-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`；关联提交 `0967a013c2ab`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+419/-329，可读 patch 983 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +15/-14 (29 lines); hunks: -19,6 +19,10; -30,6 +34,9; symbols: _low_ratio_index_topk_prefill_graph, _low_ratio_index_topk_decode，涉及 `_low_ratio_index_topk_prefill_graph, _low_ratio_index_topk_decode`；`test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +2/-2 (4 lines); hunks: -2,12 +2,12；`test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +2/-4 (6 lines); hunks: -7,11 +7,9。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +15/-14 (29 lines); hunks: -19,6 +19,10; -30,6 +34,9; symbols: _low_ratio_index_topk_prefill_graph, _low_ratio_index_topk_decode
  - `test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +2/-2 (4 lines); hunks: -2,12 +2,12
  - `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +2/-4 (6 lines); hunks: -7,11 +7,9
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -19,6 +19,10 @@
+from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
+    mask_topk_scores,
+    select_candidate_blocks,
+)
@@ -30,6 +34,9 @@
+from sglang.kernels.ops.attention.dsv4.index_logits import (
diff -- test/registered/unit/layers/test_dsv41_candidate_blocks.py
@@ -2,12 +2,12 @@
-from sglang.srt.layers.attention.dsv4.candidate_indexer import (
-    PrefillCandidateBlocks,
+from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
+from sglang.srt.layers.attention.dsv4.candidate_indexer import PrefillCandidateBlocks
diff -- test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py
@@ -7,11 +7,9 @@
+from sglang.kernels.ops.attention.dsv4.candidate_blocks import select_candidate_blocks
-from sglang.srt.layers.attention.dsv4.candidate_indexer import (
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +15/-14
  - tests: `test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +2/-2; `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +2/-4
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41243 - [Refactor] Restore logical kernel groups and test organization

- 链接: https://github.com/sgl-project/sglang/pull/41243
- 状态/时间: merged / 2026-09-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `38ec649048df`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 357 个文件，+4018/-4973，可读 patch 10150 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +3/-3 (6 lines); hunks: -32,13 +32,13；`python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +1/-1 (2 lines); hunks: -11,11 +11,11。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +3/-3 (6 lines); hunks: -32,13 +32,13
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +1/-1 (2 lines); hunks: -11,11 +11,11
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -32,13 +32,13 @@
-from sglang.kernels.ops.attention.dsv4.wo_a import (
-    fused_rope_wo_a_bf16,
+from sglang.kernels.ops.attention.dsv4.wo_a import fused_rope_wo_a_bf16
+from sglang.kernels.ops.attention.flash_mla_sm120 import SM120_DECODE_MAX_TOKENS
+from sglang.kernels.ops.gemm.dsv4_wo_a import (
-from sglang.kernels.ops.attention.flash_mla_sm120 import SM120_DECODE_MAX_TOKENS
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -11,11 +11,11 @@
-from sglang.kernels.ops.attention.dsv4 import linear_bf16_fp32
+from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +3/-3; `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41019 - dsv4.1-amd: KV cache layouts, FP4 indexer, compressor and router kernels

- 链接: https://github.com/sgl-project/sglang/pull/41019
- 状态/时间: merged / 2026-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope_hip.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/store.cuh` 等 8 个文件；关联提交 `effb75218808`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+2766/-116，可读 patch 3544 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope_hip.cuh` added +156/-0 (156 lines); hunks: -0,0 +1,156；`python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` added +91/-0 (91 lines); hunks: -0,0 +1,91; symbols: quantize_to_e2m1_codes, dequantize_e2m1_codes, quantize_k_cache_v41_fp4, dequantize_k_cache_v41_fp4，涉及 `quantize_to_e2m1_codes, dequantize_e2m1_codes, quantize_k_cache_v41_fp4`；`python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +79/-6 (85 lines); hunks: -15,6 +15,7; -258,6 +259,12 @@ struct FusedKNormRopeFlashMLAParams {；`python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/fp4_utils.cuh` modified +52/-0 (52 lines); hunks: -23,18 +23,66 @@ constexpr float kAmaxFloor = 6.0f * 1.1754943508222875e-38f;; -50,8 +98,12 @@ SGL_DEVICE fp32x2_t block_scale(float amax) {。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope_hip.cuh` added +156/-0 (156 lines); hunks: -0,0 +1,156
  - `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` added +91/-0 (91 lines); hunks: -0,0 +1,91; symbols: quantize_to_e2m1_codes, dequantize_e2m1_codes, quantize_k_cache_v41_fp4, dequantize_k_cache_v41_fp4
  - `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +79/-6 (85 lines); hunks: -15,6 +15,7; -258,6 +259,12 @@ struct FusedKNormRopeFlashMLAParams {
  - `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/fp4_utils.cuh` modified +52/-0 (52 lines); hunks: -23,18 +23,66 @@ constexpr float kAmaxFloor = 6.0f * 1.1754943508222875e-38f;; -50,8 +98,12 @@ SGL_DEVICE fp32x2_t block_scale(float amax) {
  - `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` modified +18/-21 (39 lines); hunks: -5,8 +5,10; -111,8 +113,6 @@ struct PagedKV {
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope_hip.cuh
@@ -0,0 +1,156 @@
+/// Index-K write of `fp4_indexer_rope.cuh` into the split FlyDSL layout: payload `[npages, 1, 4, kPageSize, 16]`
+/// (chunk `c` holds elements `[32c, 32c + 32)`) and ue8m0 exponents `[npages, 1, 4, kPageSize]` with
+/// the slot axis transposed as a 16 x 4 tile -- the bytes `store_fp4_index_k_cache_split` writes.
+#pragma once
+#ifndef USE_ROCM
+#error "fp4_indexer_rope_hip.cuh writes the FlyDSL index-K layout, which exists on ROCm only"
diff -- python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py
@@ -0,0 +1,91 @@
+"""Independent packed-FP4 (V41_FP4 layout) cache oracle for the V4.1 store and reader tests."""
+from typing import Optional
+import torch
+KV_DIM = 512
+FP4_GROUP = 16  # values per e4m3 scale
+E2M1_BYTES_PER_TOKEN = KV_DIM // 2
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh
@@ -15,6 +15,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope_hip.cuh` added +156/-0; `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +79/-6; `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/fp4_utils.cuh` modified +52/-0; `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` modified +18/-21; `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` modified +13/-2; `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh` modified +1/-1
  - tests: `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` added +91/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py`, `test/registered/kernels/ops/attention/dsv4/test_v41_kv_store.py`, `test/registered/kernels/ops/attention/test_fp4_indexer_hip.py`, `test/registered/kernels/ops/gemm/test_router_gemv_hip.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41345 - [DSV4.1][HiCache] fix: wait for the layer transfer before reading low-ratio index-K

- 链接: https://github.com/sgl-project/sglang/pull/41345
- 状态/时间: merged / 2026-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；关联提交 `38d865489af5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+8/-0，可读 patch 35 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +2/-0 (2 lines); hunks: -1867,6 +1867,7 @@ def get_low_ratio_index_k_dequant(; -1877,6 +1878,7 @@ def get_low_ratio_index_k_fp4(; symbols: get_low_ratio_index_k_dequant, get_low_ratio_index_k_fp4，涉及 `get_low_ratio_index_k_dequant, get_low_ratio_index_k_fp4`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +2/-0 (2 lines); hunks: -1867,6 +1867,7 @@ def get_low_ratio_index_k_dequant(; -1877,6 +1878,7 @@ def get_low_ratio_index_k_fp4(; symbols: get_low_ratio_index_k_dequant, get_low_ratio_index_k_fp4
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -1867,6 +1867,7 @@ def get_low_ratio_index_k_dequant(
+        self.wait_layer_transfer(layer_id)
@@ -1877,6 +1878,7 @@ def get_low_ratio_index_k_fp4(
+        self.wait_layer_transfer(layer_id)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +2/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/mem_cache/test_dsv4_compressed_pools.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41020 - dsv4.1-amd: gfx950 sparse decode attention and sorted top-k

- 链接: https://github.com/sgl-project/sglang/pull/41020
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/aot/csrc/elementwise/deepseek_v4_topk.cu`, `test/registered/kernels/ops/attention/dsv4/test_dsv41_decode_glue_hip.py`；关联提交 `096b066fb4f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+2569/-17，可读 patch 2801 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/attention/dsv4/test_dsv41_decode_glue_hip.py` added +358/-0 (358 lines); hunks: -0,0 +1,358; symbols: index_slots, reference_position_mask, candidate_block_ids_to_mask, ids_to_position_mask，涉及 `index_slots, reference_position_mask, candidate_block_ids_to_mask`；`python/sglang/kernels/aot/csrc/elementwise/deepseek_v4_topk.cu` modified +172/-6 (178 lines); hunks: -46,6 +46,7 @@ constexpr size_t kSMEM = 48 * 1024; // bytes; -57,6 +58,8 @@ struct TopKParams {。
- 代码 diff 细节:
  - `test/registered/kernels/ops/attention/dsv4/test_dsv41_decode_glue_hip.py` added +358/-0 (358 lines); hunks: -0,0 +1,358; symbols: index_slots, reference_position_mask, candidate_block_ids_to_mask, ids_to_position_mask
  - `python/sglang/kernels/aot/csrc/elementwise/deepseek_v4_topk.cu` modified +172/-6 (178 lines); hunks: -46,6 +46,7 @@ constexpr size_t kSMEM = 48 * 1024; // bytes; -57,6 +58,8 @@ struct TopKParams {
- 关键代码摘录:

```diff
diff -- test/registered/kernels/ops/attention/dsv4/test_dsv41_decode_glue_hip.py
@@ -0,0 +1,358 @@
+"""The V4.1 HIP decode glue is bitwise the torch chains it replaces and selects within each row's reach."""
+from __future__ import annotations
+import random
+import sys
+import pytest
+import torch
diff -- python/sglang/kernels/aot/csrc/elementwise/deepseek_v4_topk.cu
@@ -46,6 +46,7 @@ constexpr size_t kSMEM = 48 * 1024;  // bytes
+// seq_lens[b] must not exceed scores.size(1) or page_table.size(1) << page_bits: a row reads up to its length
@@ -57,6 +58,8 @@ struct TopKParams {
+  // Emit each row's picks in ascending order (see bitonic_sort_u32).
+  bool sort_output;
@@ -251,6 +254,116 @@ radix_topk(const float* __restrict__ input, int32_t* __restrict__ output, uint32
+#ifdef USE_ROCM
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/attention/dsv4/test_dsv41_decode_glue_hip.py` added +358/-0
  - runtime: `python/sglang/kernels/aot/csrc/elementwise/deepseek_v4_topk.cu` modified +172/-6
- 验证与风险: diff 自带测试面 `python/sglang/kernels/aot/tests/test_topk.py`, `test/registered/kernels/ops/attention/dsv4/test_compact_attention_hip.py`, `test/registered/kernels/ops/attention/dsv4/test_dsv41_decode_glue_hip.py`, `test/registered/kernels/ops/attention/dsv4/test_swapab_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41021 - dsv4.1-amd: fused mHC boundary and all-reduce + mHC post kernels

- 链接: https://github.com/sgl-project/sglang/pull/41021
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_boundary_gfx95.cuh`；关联提交 `9654e5c4bcb2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1990/-1，可读 patch 2025 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_boundary_gfx95.cuh` added +593/-0 (593 lines); hunks: -0,0 +1,593。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_boundary_gfx95.cuh` added +593/-0 (593 lines); hunks: -0,0 +1,593
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/mhc_boundary_gfx95.cuh
@@ -0,0 +1,593 @@
+// gfx950 prefill-regime kernel for the fused mHC sublayer boundary: the operation sequence
+// of the Triton _hc_boundary_partial_kernel (mhc_boundary_hip.py) at its decode configuration,
+// so a row's fp32 result is bitwise identical in both regimes. Compiled with -ffp-contract=off:
+// the Triton binary contracts none of the hc_post multiplies and adds.
+#pragma once
+#ifndef USE_ROCM
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_boundary_gfx95.cuh` added +593/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/communication/test_all_reduce_mhc_hip.py`, `test/registered/kernels/ops/layernorm/test_hc_boundary_hip.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41308 - dsv4.1-amd: serve DeepSeek-V4.1 on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/41308
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` 等 18 个文件；关联提交 `3a398442bfcc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 39 个文件，+5723/-365，可读 patch 7675 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1211/-198 (1409 lines); hunks: -4,37 +4,91; -74,6 +128,69 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGN...; symbols: _pad_last_dim, _fold_lengths_into_index_lists, _fold_lengths_for_aiter_sparse, _create_flashmla_metadata，涉及 `_pad_last_dim, _fold_lengths_into_index_lists, _fold_lengths_for_aiter_sparse`；`test/registered/unit/models/test_deepseek_v4_amd_tp4.py` added +454/-0 (454 lines); hunks: -0,0 +1,454; symbols: group, _Projection, __init__, __call__，涉及 `group, _Projection, __init__`；`python/sglang/srt/models/deepseek_v4.py` modified +194/-80 (274 lines); hunks: -425,7 +425,9 @@ def _wo_a_aiter_gemm_eligible(; -459,31 +461,48 @@ def _apply_wo_a_bf16_matmul(; symbols: _wo_a_aiter_gemm_eligible, _apply_wo_a_bf16_matmul, deepseek_v4_low_ratio_sources, __init__，涉及 `_wo_a_aiter_gemm_eligible, _apply_wo_a_bf16_matmul, deepseek_v4_low_ratio_sources`；`python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: init_mqa_layer, wo_a_emits_fp8_grid, wo_a_split_k_allowed, use_fused_qk_norm_rope，涉及 `init_mqa_layer, wo_a_emits_fp8_grid, wo_a_split_k_allowed`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1211/-198 (1409 lines); hunks: -4,37 +4,91; -74,6 +128,69 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGN...; symbols: _pad_last_dim, _fold_lengths_into_index_lists, _fold_lengths_for_aiter_sparse, _create_flashmla_metadata
  - `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` added +454/-0 (454 lines); hunks: -0,0 +1,454; symbols: group, _Projection, __init__, __call__
  - `python/sglang/srt/models/deepseek_v4.py` modified +194/-80 (274 lines); hunks: -425,7 +425,9 @@ def _wo_a_aiter_gemm_eligible(; -459,31 +461,48 @@ def _apply_wo_a_bf16_matmul(; symbols: _wo_a_aiter_gemm_eligible, _apply_wo_a_bf16_matmul, deepseek_v4_low_ratio_sources, __init__
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: init_mqa_layer, wo_a_emits_fp8_grid, wo_a_split_k_allowed, use_fused_qk_norm_rope
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +204/-2 (206 lines); hunks: -1,11 +1,22; -15,6 +26,22; symbols: apply_mhc_post_pre_boundary, hc_boundary, _can_fuse_mhc, _make_mhc_fusion
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -4,37 +4,91 @@
-from dataclasses import dataclass, field
+from dataclasses import dataclass, field, fields
+    ClassVar,
+    Tuple,
+from sglang.kernels.ops.attention.dsv4.attn_glue_hip import (
+    expand_index_page_table,
diff -- test/registered/unit/models/test_deepseek_v4_amd_tp4.py
@@ -0,0 +1,454 @@
+"""DeepSeek-V4.1 TP4 collectives on gfx950: fused all-reduce + mHC post under graph replay and bit-exact Engram reconstruction."""
+import os
+from contextlib import nullcontext
+from types import SimpleNamespace
+from unittest.mock import patch
+import pytest
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -425,7 +425,9 @@ def _wo_a_aiter_gemm_eligible(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1211/-198; `python/sglang/srt/models/deepseek_v4.py` modified +194/-80; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` added +247/-0; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +204/-2; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` added +205/-0
  - tests: `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` added +454/-0; `test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py` modified +102/-1; `test/registered/unit/layers/test_dsv41_candidate_graph_variants.py` added +91/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/test_dsv4_hip_bcg_metadata.py`, `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py`, `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py`, `test/registered/attention/unittests/dsv4/test_hip_flash_mla_aiter_sparse.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41337 - [DSV4/DSA] Name the FlashMLA KV format and drop the V4.1 support probe

- 链接: https://github.com/sgl-project/sglang/pull/41337
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；关联提交 `3ed6367d3f28`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+8/-23，可读 patch 89 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +1/-19 (20 lines); hunks: -159,16 +159,6 @@ def resolve_compressed_kv_layout(; -194,17 +184,9 @@ def select_dsv4_kv_layout() -> Tuple[KVLayout, Optional[str]]:; symbols: resolve_compressed_kv_layout, flashmla_supports_v41_kv_layouts, select_dsv4_kv_layout，涉及 `resolve_compressed_kv_layout, flashmla_supports_v41_kv_layouts, select_dsv4_kv_layout`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +1/-19 (20 lines); hunks: -159,16 +159,6 @@ def resolve_compressed_kv_layout(; -194,17 +184,9 @@ def select_dsv4_kv_layout() -> Tuple[KVLayout, Optional[str]]:; symbols: resolve_compressed_kv_layout, flashmla_supports_v41_kv_layouts, select_dsv4_kv_layout
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -159,16 +159,6 @@ def resolve_compressed_kv_layout(
-def flashmla_supports_v41_kv_layouts() -> bool:
-    """Whether the installed FlashMLA decode kernel reads the V41 / V41_FP4
-    formats; its docstring lists the bytes-per-token it detects."""
-    try:
-        from sgl_kernel.flash_mla import flash_mla_with_kvcache
-    except Exception:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +1/-19
- 验证与风险: runtime 路径改动集中在 `python/pyproject.toml`, `python/sglang/srt/entrypoints/engine.py`, `python/sglang/srt/environ.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41970 - [AMD][V4.1][*/N] Switch the fp8 dense GEMMs on gfx950 to aiter's MXFP8 GEMM

- 链接: https://github.com/sgl-project/sglang/pull/41970
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py`；关联提交 `73ba6513f469`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+215/-31，可读 patch 417 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` modified +16/-10 (26 lines); hunks: -59,31 +59,37 @@ def fused_rmsnorm_fake_quant_eligible(; -99,7 +105,7 @@ def q_norm_fake_quant(attn, q_lora: torch.Tensor) -> Tuple[to...; symbols: fused_rmsnorm_fake_quant_eligible, _native_mxfp8_consumer, _mxfp8_consumer, q_norm_fake_quant，涉及 `fused_rmsnorm_fake_quant_eligible, _native_mxfp8_consumer, _mxfp8_consumer`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` modified +16/-10 (26 lines); hunks: -59,31 +59,37 @@ def fused_rmsnorm_fake_quant_eligible(; -99,7 +105,7 @@ def q_norm_fake_quant(attn, q_lora: torch.Tensor) -> Tuple[to...; symbols: fused_rmsnorm_fake_quant_eligible, _native_mxfp8_consumer, _mxfp8_consumer, q_norm_fake_quant
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py
@@ -59,31 +59,37 @@ def fused_rmsnorm_fake_quant_eligible(
-    (V4.1), whose dense route takes the norm output already on the fp8 grid as an
-    Fp8GridActivation."""
+    (V4.1), whose native or aiter dense route takes the norm output already on the fp8
+    grid (Fp8GridActivation) or as fp8 + ue8m0 (Mxfp8Activation)."""
+    backend = resolve_block_fp8_mxfp8_backend()
-        and resolve_block_fp8_mxfp8_backend().is_gfx95_mxfp8_native()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` modified +16/-10
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/quantization/test_mxfp8_amd_gfx95.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42014 - [AMD][V4.1][*/N] Build DSpark draft metadata inside the CUDA graph on ROCm

- 链接: https://github.com/sgl-project/sglang/pull/42014
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；关联提交 `f45c004e18d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+50/-8，可读 patch 107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +47/-8 (55 lines); hunks: -112,6 +112,8; -792,6 +794,20 @@ def _grouped_asm_enabled() -> bool:; symbols: _grouped_asm_enabled, DSV4RawDSparkDraftMetadata, copy_, _GraphBucket，涉及 `_grouped_asm_enabled, DSV4RawDSparkDraftMetadata, copy_`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +47/-8 (55 lines); hunks: -112,6 +112,8; -792,6 +794,20 @@ def _grouped_asm_enabled() -> bool:; symbols: _grouped_asm_enabled, DSV4RawDSparkDraftMetadata, copy_, _GraphBucket
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -112,6 +112,8 @@
+_DSPARK_DRAFT_RAW_METADATA = envs.SGLANG_HIP_DSPARK_DRAFT_RAW_METADATA.get()
@@ -792,6 +794,20 @@ def _grouped_asm_enabled() -> bool:
+@dataclass
+class DSV4RawDSparkDraftMetadata:
+    req_pool_indices: torch.Tensor
+    seq_lens: torch.Tensor
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +47/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/environ.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42017 - [AMD][V4.1][*/N] OPUS sparse prefill on gfx950 through layout conversion

- 链接: https://github.com/sgl-project/sglang/pull/42017
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/attention/unittests/dsv4/test_dsv41_opus_sparse_prefill_hip.py`；关联提交 `3c4e2187793d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+497/-3，可读 patch 606 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +232/-3 (235 lines); hunks: -44,10 +44,16; -81,12 +87,18; symbols: _pad_last_dim, _OpusPrefillState, _fold_lengths_into_index_lists, init_flashmla_related，涉及 `_pad_last_dim, _OpusPrefillState, _fold_lengths_into_index_lists`；`test/registered/attention/unittests/dsv4/test_dsv41_opus_sparse_prefill_hip.py` added +161/-0 (161 lines); hunks: -0,0 +1,161; symbols: _opus_available, _padded_lists, _csr_reference, _attention_reference，涉及 `_opus_available, _padded_lists, _csr_reference`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +232/-3 (235 lines); hunks: -44,10 +44,16; -81,12 +87,18; symbols: _pad_last_dim, _OpusPrefillState, _fold_lengths_into_index_lists, init_flashmla_related
  - `test/registered/attention/unittests/dsv4/test_dsv41_opus_sparse_prefill_hip.py` added +161/-0 (161 lines); hunks: -0,0 +1,161; symbols: _opus_available, _padded_lists, _csr_reference, _attention_reference
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -44,10 +44,16 @@
+from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
+from sglang.kernels.ops.attention.dsv4.opus_sparse_prefill_hip import (
+    Csr,
+    combined_to_csr,
+    opus_sparse_prefill,
+)
diff -- test/registered/attention/unittests/dsv4/test_dsv41_opus_sparse_prefill_hip.py
@@ -0,0 +1,161 @@
+"""The DSV4.1 OPUS sparse prefill path on gfx950: the -1 padded lists to CSR conversion, the
+two-source OPUS attention against an fp32 reference, and the -1 filled raw top-k buffers it reads."""
+import unittest
+import torch
+from sglang.srt.utils import is_gfx95_supported, is_hip
+from sglang.test.ci.ci_register import register_amd_ci
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +232/-3
  - tests: `test/registered/attention/unittests/dsv4/test_dsv41_opus_sparse_prefill_hip.py` added +161/-0
- 验证与风险: diff 自带测试面 `test/registered/attention/unittests/dsv4/test_dsv41_opus_sparse_prefill_hip.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42011 - [AMD][V4.1][*/N] Fix shared-expert fusion accuracy and speed up MoE routing on ROCm

- 链接: https://github.com/sgl-project/sglang/pull/42011
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_deepseek_v4_mxfp4_shared_expert_requant.py`；关联提交 `29f6d408c01c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+248/-14，可读 patch 424 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v4_mxfp4_shared_expert_requant.py` modified +18/-3 (21 lines); hunks: -1,7 +1,9; -64,12 +66,25 @@ def test_packing_layout_contract(self):; symbols: test_packing_layout_contract, test_ties_round_to_even, test_roundtrip_error_is_mxfp4_sized，涉及 `test_packing_layout_contract, test_ties_round_to_even, test_roundtrip_error_is_mxfp4_sized`；`python/sglang/srt/layers/quantization/fp8_utils.py` modified +42/-0 (42 lines); hunks: -1729,6 +1729,10 @@ def quantize_block_fp8_weight_to_mxfp4(; -1747,6 +1751,44 @@ def quantize_block_fp8_weight_to_mxfp4(; symbols: quantize_block_fp8_weight_to_mxfp4, _quantize_block_fp8_weight_to_mxfp4_rne, requant_weight_ue8m0_inplace，涉及 `quantize_block_fp8_weight_to_mxfp4, _quantize_block_fp8_weight_to_mxfp4_rne, requant_weight_ue8m0_inplace`；`python/sglang/srt/layers/moe/topk.py` modified +34/-7 (41 lines); hunks: -1441,8 +1441,12 @@ def biased_topk_jit_kernel_impl(; -1455,6 +1459,7 @@ def biased_topk_jit_kernel_impl(; symbols: biased_topk_jit_kernel_impl, _post_process_topk_ids, select_experts，涉及 `biased_topk_jit_kernel_impl, _post_process_topk_ids, select_experts`；`python/sglang/srt/layers/moe/moe_runner/aiter.py` modified +4/-0 (4 lines); hunks: -12,6 +12,7; -43,6 +44,8; symbols: AiterQuantType, run，涉及 `AiterQuantType, run`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v4_mxfp4_shared_expert_requant.py` modified +18/-3 (21 lines); hunks: -1,7 +1,9; -64,12 +66,25 @@ def test_packing_layout_contract(self):; symbols: test_packing_layout_contract, test_ties_round_to_even, test_roundtrip_error_is_mxfp4_sized
  - `python/sglang/srt/layers/quantization/fp8_utils.py` modified +42/-0 (42 lines); hunks: -1729,6 +1729,10 @@ def quantize_block_fp8_weight_to_mxfp4(; -1747,6 +1751,44 @@ def quantize_block_fp8_weight_to_mxfp4(; symbols: quantize_block_fp8_weight_to_mxfp4, _quantize_block_fp8_weight_to_mxfp4_rne, requant_weight_ue8m0_inplace
  - `python/sglang/srt/layers/moe/topk.py` modified +34/-7 (41 lines); hunks: -1441,8 +1441,12 @@ def biased_topk_jit_kernel_impl(; -1455,6 +1459,7 @@ def biased_topk_jit_kernel_impl(; symbols: biased_topk_jit_kernel_impl, _post_process_topk_ids, select_experts
  - `python/sglang/srt/layers/moe/moe_runner/aiter.py` modified +4/-0 (4 lines); hunks: -12,6 +12,7; -43,6 +44,8; symbols: AiterQuantType, run
  - `python/sglang/kernels/ops/moe/rocm_router_gate.py` modified +17/-4 (21 lines); hunks: -224,11 +224,13 @@ def _router_gate_kernel(; -247,7 +249,12 @@ def _router_gate_kernel(; symbols: _router_gate_kernel, rocm_router_gate
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v4_mxfp4_shared_expert_requant.py
@@ -1,7 +1,9 @@
+from unittest import mock
+from sglang.srt.layers.quantization import fp8_utils
@@ -64,12 +66,25 @@ def test_packing_layout_contract(self):
-        # Zero padding is not asserted byte-exactly: the quantizer encodes 0.0
-        # as -0.0 (code 8), which the kernel decodes back to zero. Check the
-        # padding dequantizes to zero without pinning its sign bit.
diff -- python/sglang/srt/layers/quantization/fp8_utils.py
@@ -1729,6 +1729,10 @@ def quantize_block_fp8_weight_to_mxfp4(
+    if _is_hip:
+        return _quantize_block_fp8_weight_to_mxfp4_rne(
+            fp8_weight, fp8_scale, weight_block_size, mxfp4_block_size
+        )
@@ -1747,6 +1751,44 @@ def quantize_block_fp8_weight_to_mxfp4(
+def _quantize_block_fp8_weight_to_mxfp4_rne(
diff -- python/sglang/srt/layers/moe/topk.py
@@ -1441,8 +1441,12 @@ def biased_topk_jit_kernel_impl(
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v4_mxfp4_shared_expert_requant.py` modified +18/-3
  - runtime: `python/sglang/srt/layers/quantization/fp8_utils.py` modified +42/-0; `python/sglang/srt/layers/moe/topk.py` modified +34/-7; `python/sglang/srt/layers/moe/moe_runner/aiter.py` modified +4/-0; `python/sglang/kernels/ops/moe/rocm_router_gate.py` modified +17/-4; `python/sglang/srt/environ.py` modified +4/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/moe/test_rocm_router_gate.py`, `test/registered/unit/models/test_deepseek_v4_mxfp4_shared_expert_requant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42055 - [AMD][V4.1][*/N] Fuse MXFP8 activation quant into producer kernels on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/42055
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py`, `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py`；关联提交 `a74f259f3815`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+185/-33，可读 patch 454 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` modified +48/-2 (50 lines); hunks: -165,12 +165,36 @@ def post_attention_norm(layer, x: torch.Tensor, coefficien...; -196,15 +220,37 @@ def wo_b_takes_fp8_grid(attn) -> bool:; symbols: post_attention_norm, _ffn_norm_emits_mxfp8, live_rows, wo_b_takes_fp8_grid，涉及 `post_attention_norm, _ffn_norm_emits_mxfp8, live_rows`；`python/sglang/srt/models/deepseek_v4.py` modified +9/-2 (11 lines); hunks: -462,7 +462,8 @@ def _apply_wo_a_bf16_matmul(; -528,7 +529,7 @@ def _apply_wo_a_bf16_matmul(; symbols: _apply_wo_a_bf16_matmul, _apply_gguf_grouped_wo_a, forward，涉及 `_apply_wo_a_bf16_matmul, _apply_gguf_grouped_wo_a, forward`；`test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py` modified +2/-1 (3 lines); hunks: -120,7 +120,8 @@ def _forward_prepare(; symbols: _forward_prepare，涉及 `_forward_prepare`；`python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +1/-0 (1 lines); hunks: -28,6 +28,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` modified +48/-2 (50 lines); hunks: -165,12 +165,36 @@ def post_attention_norm(layer, x: torch.Tensor, coefficien...; -196,15 +220,37 @@ def wo_b_takes_fp8_grid(attn) -> bool:; symbols: post_attention_norm, _ffn_norm_emits_mxfp8, live_rows, wo_b_takes_fp8_grid
  - `python/sglang/srt/models/deepseek_v4.py` modified +9/-2 (11 lines); hunks: -462,7 +462,8 @@ def _apply_wo_a_bf16_matmul(; -528,7 +529,7 @@ def _apply_wo_a_bf16_matmul(; symbols: _apply_wo_a_bf16_matmul, _apply_gguf_grouped_wo_a, forward
  - `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py` modified +2/-1 (3 lines); hunks: -120,7 +120,8 @@ def _forward_prepare(; symbols: _forward_prepare
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +1/-0 (1 lines); hunks: -28,6 +28,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py
@@ -165,12 +165,36 @@ def post_attention_norm(layer, x: torch.Tensor, coefficients=None) -> torch.Tens
+    if _ffn_norm_emits_mxfp8(layer, x.shape[0]):
+        x_quant, out = rmsnorm_with_sinkhorn(
+            x, norm.weight.data, norm.variance_epsilon, coefficients, emit_fp8=True
+        )
+        # the shared expert's gate_up takes it in place of its own quant (_forward_shared_experts)
+        out._hip_mxfp8_operand = x_quant
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -462,7 +462,8 @@ def _apply_wo_a_bf16_matmul(
-) -> torch.Tensor | Mxfp8SwizzledInput:
+    emit_fp8: bool = False,
+) -> torch.Tensor | Mxfp8SwizzledInput | Fp8GridActivation | Mxfp8Activation:
@@ -528,7 +529,7 @@ def _apply_wo_a_bf16_matmul(
-        y = _hip.wo_a_fp8_grid_matmul(o, wo_a, fp8_grid)
+        y = _hip.wo_a_fp8_grid_matmul(o, wo_a, fp8_grid, emit_fp8=emit_fp8)
diff -- test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py
@@ -120,7 +120,8 @@ def _forward_prepare(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` modified +48/-2; `python/sglang/srt/models/deepseek_v4.py` modified +9/-2; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +1/-0
  - tests: `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py` modified +2/-1
- 验证与风险: diff 自带测试面 `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42128 - [Fix][DSV4.1] SWA page size with bounded replay

- 链接: https://github.com/sgl-project/sglang/pull/42128
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；关联提交 `ef867fa40d2e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+22/-2，可读 patch 52 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-2 (4 lines); hunks: -2420,7 +2420,7 @@ def _build_sparse_prefill_chunk_cache(; -3316,7 +3316,7 @@ def _forward_attention(; symbols: _build_sparse_prefill_chunk_cache, _forward_attention，涉及 `_build_sparse_prefill_chunk_cache, _forward_attention`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +5/-0 (5 lines); hunks: -1858,6 +1858,11 @@ def get_swa_key_layout(self) -> KVLayout:; symbols: get_swa_key_layout, get_swa_key_page_size, get_swa_key_bytes_per_token，涉及 `get_swa_key_layout, get_swa_key_page_size, get_swa_key_bytes_per_token`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-2 (4 lines); hunks: -2420,7 +2420,7 @@ def _build_sparse_prefill_chunk_cache(; -3316,7 +3316,7 @@ def _forward_attention(; symbols: _build_sparse_prefill_chunk_cache, _forward_attention
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +5/-0 (5 lines); hunks: -1858,6 +1858,11 @@ def get_swa_key_layout(self) -> KVLayout:; symbols: get_swa_key_layout, get_swa_key_page_size, get_swa_key_bytes_per_token
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -2420,7 +2420,7 @@ def _build_sparse_prefill_chunk_cache(
-            swa_page_size=self.token_to_kv_pool.swa_kv_pool.page_size,
+            swa_page_size=self.token_to_kv_pool.get_swa_key_page_size(),
@@ -3316,7 +3316,7 @@ def _forward_attention(
-            swa_kv_page_size = token_to_kv_pool.swa_kv_pool.page_size
+            swa_kv_page_size = token_to_kv_pool.get_swa_key_page_size()
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -1858,6 +1858,11 @@ def get_swa_key_layout(self) -> KVLayout:
+    def get_swa_key_page_size(self) -> int:
+        if self.request_window is not None:
+            return self.request_window.page_size
+        return self.swa_kv_pool.page_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-2; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +5/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/mem_cache/test_dsv4_compressed_pools.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41251 - [Perf] Optimize DeepSeek V4.1 Flash Hopper paths and Blackwell prefill selection

- 链接: https://github.com/sgl-project/sglang/pull/41251
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `391e665dab9b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 32 个文件，+2096/-189，可读 patch 2810 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +113/-82 (195 lines); hunks: -2802,12 +2802,21 @@ def refresh_mhc_norm_weight_cache(self):; -3321,7 +3330,10 @@ def combine_and_norm():; symbols: refresh_mhc_norm_weight_cache, combine_and_norm, _hc_mix_stats, _hc_mix_stats_impl，涉及 `refresh_mhc_norm_weight_cache, combine_and_norm, _hc_mix_stats`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +113/-82 (195 lines); hunks: -2802,12 +2802,21 @@ def refresh_mhc_norm_weight_cache(self):; -3321,7 +3330,10 @@ def combine_and_norm():; symbols: refresh_mhc_norm_weight_cache, combine_and_norm, _hc_mix_stats, _hc_mix_stats_impl
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -2802,12 +2802,21 @@ def refresh_mhc_norm_weight_cache(self):
-            and get_platform().is_sm100
+            and (get_platform().is_sm100 or get_platform().is_sm90)
+            if get_platform().is_sm90:
+                from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight
+                # The compensated BF16 projection uses ordinary tensor cores;
+                # it does not require Blackwell or DeepGEMM's prenorm kernel.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +113/-82
- 验证与风险: diff 自带测试面 `test/registered/kernels/benchmark/attention/bench_fp4_index_logits.py`, `test/registered/kernels/ops/activation/test_activation.py`, `test/registered/kernels/ops/attention/test_fp4_indexer.py`, `test/registered/kernels/ops/attention/test_q8kv8_sparse_prefill_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41657 - [DSv4.1] Fold q_rope_store into fused_q_norm_rope

- 链接: https://github.com/sgl-project/sglang/pull/41657
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `379ec90fb24a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+64/-177，可读 patch 349 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +8/-20 (28 lines); hunks: -1338,27 +1338,15 @@ def _compute_q_b(; symbols: _compute_q_b，涉及 `_compute_q_b`；`python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +38/-19 (57 lines); hunks: -80,7 +80,7 @@ struct FusedQNormRopeParams {; -129,24 +129,26 @@ Q_KERNEL void fused_q_norm_rope(const __grid_constant__ Fu...。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +8/-20 (28 lines); hunks: -1338,27 +1338,15 @@ def _compute_q_b(; symbols: _compute_q_b
  - `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +38/-19 (57 lines); hunks: -80,7 +80,7 @@ struct FusedQNormRopeParams {; -129,24 +129,26 @@ Q_KERNEL void fused_q_norm_rope(const __grid_constant__ Fu...
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -1338,27 +1338,15 @@ def _compute_q_b(
-            if (
-                (_is_cuda or _is_gfx95_supported)
-                and q_out is not None
-                and (
-                    0 < q.shape[0] <= 8
-                    or (
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh
@@ -80,7 +80,7 @@ struct FusedQNormRopeParams {
-template <typename DType, int64_t kHeadDim, int64_t kRopeDim, typename PosT, bool kUsePDL>
+template <typename DType, int64_t kHeadDim, int64_t kRopeDim, typename PosT, bool kUsePDL, bool kApplyNorm>
@@ -129,24 +129,26 @@ Q_KERNEL void fused_q_norm_rope(const __grid_constant__ FusedQNormRopeParams par
-  float sum_of_squares = 0.0f;
+  if constexpr (kApplyNorm) {
+    float sum_of_squares = 0.0f;
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +8/-20; `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +38/-19
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_dsv4_q_rope_store.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41658 - [DSv4.1] Faster fp4 index-K gather and combine_topk_swa_indices

- 链接: https://github.com/sgl-project/sglang/pull/41658
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；关联提交 `d75d5b33f71a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+191/-51，可读 patch 347 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +6/-0 (6 lines); hunks: -699,6 +699,12 @@ def get_index_k_fp4(; symbols: get_index_k_fp4，涉及 `get_index_k_fp4`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +6/-0 (6 lines); hunks: -699,6 +699,12 @@ def get_index_k_fp4(; symbols: get_index_k_fp4
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -699,6 +699,12 @@ def get_index_k_fp4(
+        if buf.is_cuda:
+            from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
+                gather_fp4_index_k,
+            )
+            return gather_fp4_index_k(buf, slots, page_size=self.page_size)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +6/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_combine_topk_swa_indices.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41660 - [DSv4.1] Fused c1/c2 compress for eager extend, faster c2 decode

- 链接: https://github.com/sgl-project/sglang/pull/41660
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `5916999afbc5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+642/-74，可读 patch 938 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +39/-6 (45 lines); hunks: -2803,6 +2803,22 @@ def _low_ratio_compress(self, layer, x, req, pos, forward...; -2872,13 +2888,18 @@ def _low_ratio_compress_decode(self, layer, x, req, pos)...; symbols: _low_ratio_compress, _low_ratio_compress_decode, _low_ratio_compress_fused，涉及 `_low_ratio_compress, _low_ratio_compress_decode, _low_ratio_compress_fused`；`python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh` modified +172/-38 (210 lines); hunks: -18,6 +18,8; -34,30 +36,40 @@ struct Compress2DecodeParams {; symbols: C2Mode，涉及 `C2Mode`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +39/-6 (45 lines); hunks: -2803,6 +2803,22 @@ def _low_ratio_compress(self, layer, x, req, pos, forward...; -2872,13 +2888,18 @@ def _low_ratio_compress_decode(self, layer, x, req, pos)...; symbols: _low_ratio_compress, _low_ratio_compress_decode, _low_ratio_compress_fused
  - `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh` modified +172/-38 (210 lines); hunks: -18,6 +18,8; -34,30 +36,40 @@ struct Compress2DecodeParams {; symbols: C2Mode
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -2803,6 +2803,22 @@ def _low_ratio_compress(self, layer, x, req, pos, forward_batch) -> None:
+        elif (
+            layer.compressor.use_fused_compress
+            and forward_batch.forward_mode.is_extend_without_speculative()
+            and forward_batch.extend_start_loc is not None
+        ):
+            # DP padding extends extend_seq_lens but not extend_start_loc, whose
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh
@@ -18,6 +18,8 @@
+using device::math::fast_mod_div_u32_t;
@@ -34,30 +36,40 @@ struct Compress2DecodeParams {
-  /// Positions per request slot in the pair-state ring.
-  uint32_t ring_size;
+  fast_mod_div_u32_t ring_size;            // Positions per request slot in the pair-state ring.
-/// \brief grid = num_tokens, block = kHeadDim / kC2VecSize.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +39/-6; `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh` modified +172/-38
- 验证与风险: diff 自带测试面 `test/registered/kernels/benchmark/attention/bench_dsv4_c2_decode.py`, `test/registered/kernels/ops/attention/dsv4/test_c2_prefill_ring.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41476 - [AMD] Add DeepSeek-V4.1-Flash MI35x nightly accuracy test

- 链接: https://github.com/sgl-project/sglang/pull/41476
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_deepseek_v41_flash_eval_mi35x.py`；关联提交 `f2385314b2b3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+207/-120，可读 patch 377 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/mi35x/test_deepseek_v41_flash_eval_mi35x.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: TestDeepseekV41FlashEvalMI35x, setUpClass, test_deepseek_v41_flash_gsm8k_accuracy，涉及 `TestDeepseekV41FlashEvalMI35x, setUpClass, test_deepseek_v41_flash_gsm8k_accuracy`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_deepseek_v41_flash_eval_mi35x.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: TestDeepseekV41FlashEvalMI35x, setUpClass, test_deepseek_v41_flash_gsm8k_accuracy
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_deepseek_v41_flash_eval_mi35x.py
@@ -0,0 +1,154 @@
+"""MI35x DeepSeek-V4.1-Flash GSM8K Completion Evaluation Test (4-GPU)
+Tests deepseek-ai/DeepSeek-V4.1-Flash with the GSM8K few-shot benchmark on
+MI35x.
+Server arguments follow the MI350X High-Throughput cell of the cookbook recipe
+(docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx): TP4 + EP4 with
+DSpark speculative decoding, decode CUDA graphs up to the 256-request cap, and
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/mi35x/test_deepseek_v41_flash_eval_mi35x.py` added +154/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_deepseek_v41_flash_eval_mi35x.py`, `test/run_suite.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42273 - [Dsv4.1] Bounded replay with sparse mla path

- 链接: https://github.com/sgl-project/sglang/pull/42273
- 状态/时间: merged / 2026-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `f70e8c68fc76`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+247/-21，可读 patch 433 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +24/-7 (31 lines); hunks: -232,6 +232,8 @@ def _maybe_precompute_flashmla_sched_meta(; -2382,11 +2384,15 @@ def _build_sparse_prefill_chunk_cache(; symbols: _maybe_precompute_flashmla_sched_meta, _build_sparse_prefill_chunk_cache, _build_forward_metadata，涉及 `_maybe_precompute_flashmla_sched_meta, _build_sparse_prefill_chunk_cache, _build_forward_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +24/-7 (31 lines); hunks: -232,6 +232,8 @@ def _maybe_precompute_flashmla_sched_meta(; -2382,11 +2384,15 @@ def _build_sparse_prefill_chunk_cache(; symbols: _maybe_precompute_flashmla_sched_meta, _build_sparse_prefill_chunk_cache, _build_forward_metadata
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -232,6 +232,8 @@ def _maybe_precompute_flashmla_sched_meta(
+    if 4 * (5 * b + 1 + num_sm_parts * META_INTS) > 48 * 1024:
+        return
@@ -2382,11 +2384,15 @@ def _build_sparse_prefill_chunk_cache(
-        # The chunk cache gathers the W-1 positions before the chunk; under the
-        # tail those are late-layer window slots this prefill never wrote.
-        assert self.forward_metadata.late_layer_tail is None
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +24/-7
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_flashmla_sched_meta.py`, `test/registered/kernels/ops/attention/test_q8kv8_sparse_prefill_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41659 - [DSv4.1] Prefill indexer: raw selection, row-pair schedule ids, no host syncs

- 链接: https://github.com/sgl-project/sglang/pull/41659
- 状态/时间: merged / 2026-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`；关联提交 `520d6d0229ae`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+441/-293，可读 patch 1494 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +36/-19 (55 lines); hunks: -82,7 +82,6; -122,6 +121,7; symbols: _low_ratio_index_topk, _low_ratio_index_topk_captured, _get_low_ratio_selection，涉及 `_low_ratio_index_topk, _low_ratio_index_topk_captured, _get_low_ratio_selection`；`test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +145/-0 (145 lines); hunks: -98,6 +98,86 @@ def make_case(rows, ctx, seed) -> Case:; -186,6 +266,21 @@ def select_dense(blocks, case: Case):; symbols: make_case, make_multi_case, retable, per_request_ids，涉及 `make_case, make_multi_case, retable`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +36/-19 (55 lines); hunks: -82,7 +82,6; -122,6 +121,7; symbols: _low_ratio_index_topk, _low_ratio_index_topk_captured, _get_low_ratio_selection
  - `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +145/-0 (145 lines); hunks: -98,6 +98,86 @@ def make_case(rows, ctx, seed) -> Case:; -186,6 +266,21 @@ def select_dense(blocks, case: Case):; symbols: make_case, make_multi_case, retable, per_request_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -82,7 +82,6 @@
-    Selection,
@@ -122,6 +121,7 @@
+from sglang.srt.utils.common import async_h2d
@@ -3093,7 +3093,6 @@ def _low_ratio_index_topk(
-        out = self._get_low_ratio_selection(ratio)
@@ -3111,27 +3110,28 @@ def _low_ratio_index_topk(
diff -- test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py
@@ -98,6 +98,86 @@ def make_case(rows, ctx, seed) -> Case:
+def make_multi_case(rows_per_request, ctx, seed) -> Case:
+    """Several requests over one index-K pool, each owning its own slot range, so
+    their rows carry different request ids. `dense` is left empty: this fixture is
+    for comparing two schedules of the same rows, not against a scalar reference."""
+    torch.manual_seed(seed)
+    dev = "cuda"
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +36/-19
  - tests: `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +145/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41603 - [DSV4.1] Add opt-in TRT-LLM sparse attention support

- 链接: https://github.com/sgl-project/sglang/pull/41603
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh`, `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py` 等 9 个文件；关联提交 `620c76f25db1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+684/-70，可读 patch 1113 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +51/-30 (81 lines); hunks: -11,20 +11,30; -38,8 +48,6; symbols: _get_trtllm_workspace_buffer, _install_persistent_trtllm_semaphores, _forward_trtllm, _get_trtllm_bmm_scales，涉及 `_get_trtllm_workspace_buffer, _install_persistent_trtllm_semaphores, _forward_trtllm`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +44/-10 (54 lines); hunks: -516,11 +516,13 @@ def set_sparse_topk(; -536,17 +538,40 @@ def _tile_padded(fill, src=None, width=None):; symbols: set_sparse_topk, init_trtllm_sparse_buffers, _tile_padded, init_forward_metadata_in_graph，涉及 `set_sparse_topk, init_trtllm_sparse_buffers, _tile_padded`；`python/sglang/srt/models/deepseek_v4.py` modified +16/-1 (17 lines); hunks: -1339,6 +1339,9 @@ def _compute_q_b(; -2252,7 +2255,19 @@ def forward(; symbols: _compute_q_b, forward，涉及 `_compute_q_b, forward`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +14/-1 (15 lines); hunks: -191,6 +191,9 @@ def _compute_q(; -270,7 +273,17 @@ def forward(; symbols: _compute_q, forward，涉及 `_compute_q, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +51/-30 (81 lines); hunks: -11,20 +11,30; -38,8 +48,6; symbols: _get_trtllm_workspace_buffer, _install_persistent_trtllm_semaphores, _forward_trtllm, _get_trtllm_bmm_scales
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +44/-10 (54 lines); hunks: -516,11 +516,13 @@ def set_sparse_topk(; -536,17 +538,40 @@ def _tile_padded(fill, src=None, width=None):; symbols: set_sparse_topk, init_trtllm_sparse_buffers, _tile_padded, init_forward_metadata_in_graph
  - `python/sglang/srt/models/deepseek_v4.py` modified +16/-1 (17 lines); hunks: -1339,6 +1339,9 @@ def _compute_q_b(; -2252,7 +2255,19 @@ def forward(; symbols: _compute_q_b, forward
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +14/-1 (15 lines); hunks: -191,6 +191,9 @@ def _compute_q(; -270,7 +273,17 @@ def forward(; symbols: _compute_q, forward
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +16/-8 (24 lines); hunks: -16,6 +16,7; -217,9 +218,14 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py
@@ -11,20 +11,30 @@
+from sglang.kernels.ops.attention.dsv4.trtllm_metadata import pack_sparse_tail
+    get_buffer,
+try:
+    import flashinfer.mla._core as _fi_core
+    from flashinfer.mla import trtllm_batch_decode_sparse_mla_dsv4
+except ImportError as exc:
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -516,11 +516,13 @@ def set_sparse_topk(
-        """Decode tables of 128 SWA columns then compressed KV, -1 for an invalid
-        index, lens counting all 128 SWA slots; only the c4 tail is per layer."""
+        """Build tile-padded TRT-LLM tables and lengths for indexed attention
+        or SWA-only DSpark blocks; indexed tails are refreshed per layer."""
-        assert self.swa_page_indices.shape == (num_tokens, SWA_WINDOW)
+        swa_width = self.swa_page_indices.shape[1]
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -1339,6 +1339,9 @@ def _compute_q_b(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +51/-30; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +44/-10; `python/sglang/srt/models/deepseek_v4.py` modified +16/-1; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +14/-1; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +16/-8; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +12/-11
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42245 - [DeepSeek-V4.1] Unify mHC into one state machine and drop medium-batch fusion variants

- 链接: https://github.com/sgl-project/sglang/pull/42245
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py`, `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`, `python/sglang/srt/models/deepseek_v4_mhc.py` 等 6 个文件；关联提交 `730f1f3e5be9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+1363/-1507，可读 patch 3732 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +256/-840 (1096 lines); hunks: -39,7 +39,6; -57,7 +56,6; symbols: MhcOps, _get_mhc_ops, get_mhc_ops, forward，涉及 `MhcOps, _get_mhc_ops, get_mhc_ops`；`python/sglang/srt/models/deepseek_v4_mhc.py` added +715/-0 (715 lines); hunks: -0,0 +1,715; symbols: HcConfig, HcSubLayer, HcNormed, HcQuantized，涉及 `HcConfig, HcSubLayer, HcNormed`；`python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +61/-27 (88 lines); hunks: -1,5 +1,5; -10,7 +10,9; symbols: MhcPostOperands, apply_mhc_post_pre_boundary, _can_fuse_mhc, _make_mhc_fusion，涉及 `MhcPostOperands, apply_mhc_post_pre_boundary, _can_fuse_mhc`；`test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +28/-13 (41 lines); hunks: -54,6 +54,7 @@ def group():; -74,21 +75,31 @@ def __init__(self, group):; symbols: group, _Projection, __init__, maybe_use_decode_attn_tp，涉及 `group, _Projection, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +256/-840 (1096 lines); hunks: -39,7 +39,6; -57,7 +56,6; symbols: MhcOps, _get_mhc_ops, get_mhc_ops, forward
  - `python/sglang/srt/models/deepseek_v4_mhc.py` added +715/-0 (715 lines); hunks: -0,0 +1,715; symbols: HcConfig, HcSubLayer, HcNormed, HcQuantized
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +61/-27 (88 lines); hunks: -1,5 +1,5; -10,7 +10,9; symbols: MhcPostOperands, apply_mhc_post_pre_boundary, _can_fuse_mhc, _make_mhc_fusion
  - `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +28/-13 (41 lines); hunks: -54,6 +54,7 @@ def group():; -74,21 +75,31 @@ def __init__(self, group):; symbols: group, _Projection, __init__, maybe_use_decode_attn_tp
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +16/-19 (35 lines); hunks: -35,6 +35,7; -732,35 +733,31 @@ def _forward_hc_pre_from_prev(; symbols: _forward_hc_pre_from_prev
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -39,7 +39,6 @@
-from sglang.kernels.ops.layernorm.mhc_post_split_h import mhc_post_split_h
@@ -57,7 +56,6 @@
-    is_npu_arch35,
@@ -107,13 +105,17 @@
+    should_skip_post_experts_all_reduce,
+from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -0,0 +1,715 @@
+"""DeepSeek-V4.1 manifold-constrained hyper-connections (mHC).
+The residual is ``R [T, hc_mult, hidden]`` -- hc_mult parallel streams per token --
+and each sublayer is wrapped in a hyper-connection (DeepSeek's ``attn_hc`` and
+``ffn_hc``) carrying a ``(pre, post, comb)`` triplet. Per hyper-connection:
+    1. mix stats  predict ``(pre, post, comb)`` from ``R``
+    2. combine    collapse the streams with the PREVIOUS triplet's ``pre``, then norm
diff -- python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py
@@ -1,5 +1,5 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +256/-840; `python/sglang/srt/models/deepseek_v4_mhc.py` added +715/-0; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +61/-27; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +16/-19; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +17/-15
  - tests: `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +28/-13
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41704 - [DSv4.1] Trim prefill model-entry overhead

- 链接: https://github.com/sgl-project/sglang/pull/41704
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `2f6e0ec45dd8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+39/-1，可读 patch 71 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +6/-1 (7 lines); hunks: -4065,9 +4065,12 @@ def _forward_layers_hc_pre_from_prev(; -4244,7 +4247,9 @@ def forward(; symbols: _forward_layers_hc_pre_from_prev, forward，涉及 `_forward_layers_hc_pre_from_prev, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +6/-1 (7 lines); hunks: -4065,9 +4065,12 @@ def _forward_layers_hc_pre_from_prev(; -4244,7 +4247,9 @@ def forward(; symbols: _forward_layers_hc_pre_from_prev, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4065,9 +4065,12 @@ def _forward_layers_hc_pre_from_prev(
+                # Only multimodal placeholders become image_token_id, so a text-only
+                # batch skips this full-residual where.
+                    and forward_batch.contains_mm_inputs()
@@ -4244,7 +4247,9 @@ def forward(
-            hidden_states = hidden_states.unsqueeze(1).repeat(1, self.hc_mult, 1)
+            from sglang.kernels.ops.layernorm.mhc import hc_broadcast
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42847 - [AMD] Update v4.1 amd cookbook 1006

- 链接: https://github.com/sgl-project/sglang/pull/42847
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `9a21d8295822`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+101/-38，可读 patch 268 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +41/-31 (72 lines); hunks: -9,14 +9,14; -49,12 +49,13 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +60/-7 (67 lines); hunks: -1,6 +1,6; -39,10 +39,10 @@ docker run --gpus all \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +41/-31 (72 lines); hunks: -9,14 +9,14; -49,12 +49,13 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +60/-7 (67 lines); hunks: -1,6 +1,6; -39,10 +39,10 @@ docker run --gpus all \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -9,14 +9,14 @@
-// enabled on this model. EP is set equal to TP on every shape here.
+// enabled on this model. EP is set equal to TP on every shape except MI355X.
-  supportedHardware: ["h200", "b200", "b300", "gb300", "mi350x"],
+  supportedHardware: ["h200", "b200", "b300", "gb300", "mi355x"],
@@ -49,12 +49,13 @@ export const config = {
-    // DeepSeek-V4.1 support has not shipped in a release yet.
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -1,6 +1,6 @@
-description: "Deploy DeepSeek-V4.1 Flash with SGLang — launch recipes, feature compatibility, and tuning notes for GB300, H200, B200, B300 and MI350X."
+description: "Deploy DeepSeek-V4.1 Flash with SGLang — launch recipes, feature compatibility, and tuning notes for GB300, H200, B200, B300 and MI355X."
@@ -39,10 +39,10 @@ docker run --gpus all \
-**AMD GPUs (ROCm)** — ROCm support for this model is likewise a preview build, `lmsysorg/sglang:dev-dsv41-mi35x`; the command panel picks it automatically for the MI350X cell.
+**AMD GPUs (ROCm)** — AMD uses the daily-updated `lmsysorg/sglang-rocm` images. You can find the latest images on [Docker Hub](https://hub.docker.com/r/lmsysorg/sglang-rocm/tags).
-docker pull lmsysorg/sglang:dev-dsv41-mi35x
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +41/-31; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +60/-7
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42796 - [AMD][V4.1] Fix wo_b input flatten for packed fp8 activations on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/42796
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `168458fd9035`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +1/-1 (2 lines); hunks: -2621,7 +2621,7 @@ def _project_wo_b(self, o, defer_all_reduce: bool = False):; symbols: _project_wo_b，涉及 `_project_wo_b`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +1/-1 (2 lines); hunks: -2621,7 +2621,7 @@ def _project_wo_b(self, o, defer_all_reduce: bool = False):; symbols: _project_wo_b
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -2621,7 +2621,7 @@ def _project_wo_b(self, o, defer_all_reduce: bool = False):
-            o if isinstance(o, Mxfp8SwizzledInput) else o.flatten(1),
+            o.flatten(1) if isinstance(o, torch.Tensor) else o,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42726 - [Docs] Cookbook: interactive SemiAnalysis InferenceX AgentX launches for GLM-5.2, DeepSeek-V4 and DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/42726
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `7b6b6ee25eed`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+16341/-255，可读 patch 1160 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` added +6158/-0 (6158 lines)；`docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` added +4361/-0 (4361 lines)；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +27/-151 (178 lines); hunks: -75,7 +75,7 @@ docker run \; -95,7 +95,7 @@ import { benchmarks } from "/src/snippets/configs/deepseek-ai/...；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +14/-1 (15 lines); hunks: -70,7 +70,7 @@ Pick your hardware + recipe to generate the launch command:; -82,6 +82,19 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` added +6158/-0 (6158 lines)
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` added +4361/-0 (4361 lines)
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +27/-151 (178 lines); hunks: -75,7 +75,7 @@ docker run \; -95,7 +95,7 @@ import { benchmarks } from "/src/snippets/configs/deepseek-ai/...
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +14/-1 (15 lines); hunks: -70,7 +70,7 @@ Pick your hardware + recipe to generate the launch command:; -82,6 +82,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx
@@ -75,7 +75,7 @@ docker run \
-For **MI355X → Pro / Pro Official → FP4 → Multi-Nodes**, the panel generates a **1P1D deployment**: one prefill node and one decode node, each running an independent worker. Selec
+For **MI355X → Pro / Pro Official → FP4 → Multi-Nodes**, the panel generates a **1P1D deployment**: one prefill node and one decode node, each running an independent worker. Selec
@@ -95,7 +95,7 @@ import { benchmarks } from "/src/snippets/configs/deepseek-ai/deepseek-v4-benchm
-<Deployment config={config} benchmarks={benchmarks} />
+<Deployment config={config} benchmarks={benchmarks} agenticLink="agentic-long-context-deployment" />
@@ -134,6 +134,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -70,7 +70,7 @@ Pick your hardware + recipe to generate the launch command:
-<Deployment config={config} />
+<Deployment config={config} agenticLink="agentic-long-context-deployment" />
@@ -82,6 +82,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
+## Agentic Long-Context Deployment
+Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends
+- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind `sglang_rou
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` added +6158/-0; `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` added +4361/-0; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +27/-151; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +14/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #40177 - [DSV4.1][PD][5/N] Decode node support DP attention

- 链接: https://github.com/sgl-project/sglang/pull/40177
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `b0e06359acf9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+14/-7，可读 patch 48 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-5 (9 lines); hunks: -17,7 +17,7; -292,15 +292,14 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-5 (9 lines); hunks: -17,7 +17,7; -292,15 +292,14 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -17,7 +17,7 @@
-from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform, num_dp_ranks_of
+from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
@@ -292,15 +292,14 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-            or num_dp_ranks_of(cfg) != 1
-            or attn_dp_enabled_of(cfg)
+            or cfg.enable_prefill_cp
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43083 - [Docs] Cookbook: AgentX launches for Qwen3.5 / Qwen3.8-Flash-Next; refresh GLM-5.2, DeepSeek-V4, DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/43083
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `1fc6b8962c02`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+14703/-1042，可读 patch 5223 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +848/-459 (1307 lines); hunks: -1,37 +1,57; -101,6 +121,37 @@ export const agentx = {；`docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +299/-338 (637 lines); hunks: -1,37 +1,57; -183,10 +203,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +848/-459 (1307 lines); hunks: -1,37 +1,57; -101,6 +121,37 @@ export const agentx = {
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +299/-338 (637 lines); hunks: -1,37 +1,57; -183,10 +203,10 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx
@@ -1,37 +1,57 @@
-// (SemiAnalysisAI/InferenceX main@0259609ce99d plus open PRs #3187, #3598, #3631, #3659, #3745), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ceb50ba21208 plus open PRs #2978, #3606, #3701, #3744, #3782, #3816, #3817, #3836, #3840), with SA-specific settings removed.
- "generatedOn": "2026-10-06",
+ "generatedOn": "2026-10-08",
-  "main": "0259609ce99d0f4f7bd7180c3b3436e4f0334a46",
+  "main": "ceb50ba212080174e0563d2be1db9b0d654ab2ef",
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx
@@ -1,37 +1,57 @@
-// (SemiAnalysisAI/InferenceX main@0259609ce99d plus open PRs #3187, #3598, #3631, #3659, #3745), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ceb50ba21208 plus open PRs #2978, #3606, #3701, #3744, #3782, #3816, #3817, #3836, #3840), with SA-specific settings removed.
- "generatedOn": "2026-10-06",
+ "generatedOn": "2026-10-08",
-  "main": "0259609ce99d0f4f7bd7180c3b3436e4f0334a46",
+  "main": "ceb50ba212080174e0563d2be1db9b0d654ab2ef",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +848/-459; `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +299/-338
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42570 - [AMD] Set maxseq length limit for DSV4.1 BCG metadata buffers

- 链接: https://github.com/sgl-project/sglang/pull/42570
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；关联提交 `5eca4d8caf1d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+19/-3，可读 patch 58 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +19/-3 (22 lines); hunks: -65,6 +65,7; -853,6 +854,9 @@ class DeepseekV4HipRadixBackend(; symbols: DeepseekV4HipRadixBackend, _prefill_metadata_for_batch, _graph_metadata_max_seq_len, init_forward_metadata_for_breakable_cuda_graph_capture，涉及 `DeepseekV4HipRadixBackend, _prefill_metadata_for_batch, _graph_metadata_max_seq_len`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +19/-3 (22 lines); hunks: -65,6 +65,7; -853,6 +854,9 @@ class DeepseekV4HipRadixBackend(; symbols: DeepseekV4HipRadixBackend, _prefill_metadata_for_batch, _graph_metadata_max_seq_len, init_forward_metadata_for_breakable_cuda_graph_capture
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -65,6 +65,7 @@
+    _prefill_graph_max_seq_len,
@@ -853,6 +854,9 @@ class DeepseekV4HipRadixBackend(
+    # This attribute is used in python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py.
+    # PrefillCudaGraphRunner looks this up via getattr; contexts over prefill.max_seq_len run eager.
+    can_run_prefill_cuda_graph = DeepseekV4AttnBackend.can_run_prefill_cuda_graph
@@ -2239,6 +2243,15 @@ def _prefill_metadata_for_batch(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +19/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43000 - [sgl-router] Serve DeepSeek-V4.1 Flash through sglang-processor

- 链接: https://github.com/sgl-project/sglang/pull/43000
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-processor/src/render/models/deepseek_v4.rs`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json`, `rust/sglang-processor/tests/fixtures/parity/deepseek-v4.1-flash.json`；关联提交 `16423cb6d2f9`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 28 个文件，+5976/-14372，可读 patch 21371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +43/-28 (71 lines); hunks: -31,20 +31,7 @@ pub(crate) fn render(; -57,16 +44,7 @@ pub(crate) fn render(；`rust/sglang-processor/src/tool_call/models/deepseek_v4.rs` modified +16/-2 (18 lines); hunks: -1,4 +1,5; -18,12 +19,22 @@ pub(super) struct DsmlTags {；`rust/sglang-processor/src/think/models/deepseek_v4.rs` modified +8/-1 (9 lines); hunks: -1,4 +1,5; -8,3 +9,9 @@ pub(super) const THINK: ThinkConfig = ThinkConfig {；`rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +758/-13833 (14591 lines); hunks: -82,108 +82,12; -197,13 +101,13。
- 代码 diff 细节:
  - `rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +43/-28 (71 lines); hunks: -31,20 +31,7 @@ pub(crate) fn render(; -57,16 +44,7 @@ pub(crate) fn render(
  - `rust/sglang-processor/src/tool_call/models/deepseek_v4.rs` modified +16/-2 (18 lines); hunks: -1,4 +1,5; -18,12 +19,22 @@ pub(super) struct DsmlTags {
  - `rust/sglang-processor/src/think/models/deepseek_v4.rs` modified +8/-1 (9 lines); hunks: -1,4 +1,5; -8,3 +9,9 @@ pub(super) const THINK: ThinkConfig = ThinkConfig {
  - `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +758/-13833 (14591 lines); hunks: -82,108 +82,12; -197,13 +101,13
  - `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` added +3644/-0 (3644 lines); hunks: -0,0 +1,3644
- 关键代码摘录:

```diff
diff -- rust/sglang-processor/src/render/models/deepseek_v4.rs
@@ -31,20 +31,7 @@ pub(crate) fn render(
-    let mut prefix = String::new();
-    if let Some(last) = messages.last_mut().filter(|m| m["role"] == "assistant")
-        && let Some(content) = last["content"].as_str().map(str::to_owned)
-    {
-        if request
-            .get("continue_final_message")
diff -- rust/sglang-processor/src/tool_call/models/deepseek_v4.rs
@@ -1,4 +1,5 @@
-//! DeepSeek-V4 (`DeepSeekV4Detector` in `function_call/deepseekv4_detector.py`):
+//! DeepSeek-V4 and V4.1 (`DeepSeekV4Detector` and `DeepSeekV41Detector` in
+//! `function_call/deepseekv4_detector.py` and `deepseekv41_detector.py`):
@@ -18,12 +19,22 @@ pub(super) struct DsmlTags {
+    strip_strings: bool,
+    strip_strings: true,
diff -- rust/sglang-processor/src/think/models/deepseek_v4.rs
@@ -1,4 +1,5 @@
```

- 提取文件（未人工审阅）:
  - runtime: `rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +43/-28; `rust/sglang-processor/src/tool_call/models/deepseek_v4.rs` modified +16/-2; `rust/sglang-processor/src/think/models/deepseek_v4.rs` modified +8/-1
  - tests: `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +758/-13833; `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` added +3644/-0; `rust/sglang-processor/tests/fixtures/parity/deepseek-v4.1-flash.json` added +67/-0
- 验证与风险: 选中的变更文件包含测试 `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json`, `rust/sglang-processor/tests/fixtures/parity/deepseek-v4.1-flash.json`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43165 - [DSv4.1] Initialize the full-to-SWA mapping for request-window pools

- 链接: https://github.com/sgl-project/sglang/pull/43165
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；关联提交 `17852cdfe819`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+94/-0，可读 patch 121 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +1/-0 (1 lines); hunks: -1080,6 +1080,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +1/-0 (1 lines); hunks: -1080,6 +1080,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -1080,6 +1080,7 @@ def __init__(
+        self.full_to_swa_index_mapping = None
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42808 - [Dsv4.1] Mega-mhc integration

- 链接: https://github.com/sgl-project/sglang/pull/42808
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `d32d8fa0d169`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+137/-9，可读 patch 321 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +52/-7 (59 lines); hunks: -28,6 +28,7; -129,6 +130,7 @@ class HcState(msgspec.Struct):; symbols: HcState, release, residual, HcNextBoundary，涉及 `HcState, release, residual`；`python/sglang/srt/models/deepseek_v4.py` modified +16/-2 (18 lines); hunks: -2842,12 +2842,14 @@ def _init_boundaries(self) -> None:; -3297,11 +3299,16 @@ def forward_hc_pre_from_prev(; symbols: _init_boundaries, refresh_mhc_norm_weight_cache, forward_hc_pre_from_prev, run_attn_hc，涉及 `_init_boundaries, refresh_mhc_norm_weight_cache, forward_hc_pre_from_prev`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +52/-7 (59 lines); hunks: -28,6 +28,7; -129,6 +130,7 @@ class HcState(msgspec.Struct):; symbols: HcState, release, residual, HcNextBoundary
  - `python/sglang/srt/models/deepseek_v4.py` modified +16/-2 (18 lines); hunks: -2842,12 +2842,14 @@ def _init_boundaries(self) -> None:; -3297,11 +3299,16 @@ def forward_hc_pre_from_prev(; symbols: _init_boundaries, refresh_mhc_norm_weight_cache, forward_hc_pre_from_prev, run_attn_hc
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -28,6 +28,7 @@
+from sglang.kernels.ops.layernorm.mhc_mega import mhc_mega_boundary
@@ -129,6 +130,7 @@ class HcState(msgspec.Struct):
+    stats: Optional[HcTriplet] = None
@@ -138,6 +140,7 @@ def release(self) -> None:
+        self.stats = None
@@ -179,6 +182,7 @@ class HcNextBoundary(NamedTuple):
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -2842,12 +2842,14 @@ def _init_boundaries(self) -> None:
+            hc=self.ffn_hc,
+                hc=self._next_layer.attn_hc,
@@ -3297,11 +3299,16 @@ def forward_hc_pre_from_prev(
+        mega_mhc_seam_open: bool = True,
-        pre-mix. ``seam_open`` is False when the late-layer tail narrows the rows after
-        this layer, so nothing precomputed for the next one would still describe it."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +52/-7; `python/sglang/srt/models/deepseek_v4.py` modified +16/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43228 - [1/N][DSv41] Enable DP attention with MegaMoE

- 链接: https://github.com/sgl-project/sglang/pull/43228
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`, `python/sglang/srt/multimodal/dsv41/vl_routing.py`, `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py`；关联提交 `6576e50cd5e5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+345/-38，可读 patch 526 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +80/-11 (91 lines); hunks: -1,14 +1,19; -20,10 +25,17 @@ def _scale_fused_shared_weights(weights, num_fused_shared_ex...; symbols: _scale_fused_shared_weights, vision_topk，涉及 `_scale_fused_shared_weights, vision_topk`；`test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py` modified +64/-0 (64 lines); hunks: -6,10 +6,12; -79,6 +81,68 @@ def test_disables_shared_fusion_without_enforce(self):; symbols: test_disables_shared_fusion_without_enforce, test_v41_vision_admits_cuda_megamoe_with_dp_attention, test_enables_shared_fusion_when_enforced，涉及 `test_disables_shared_fusion_without_enforce, test_v41_vision_admits_cuda_megamoe_with_dp_attention, test_enables_shared_fusion_when_enforced`；`python/sglang/srt/models/deepseek_v4.py` modified +6/-2 (8 lines); hunks: -4455,10 +4455,14 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +3/-1 (4 lines); hunks: -257,7 +257,9 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +80/-11 (91 lines); hunks: -1,14 +1,19; -20,10 +25,17 @@ def _scale_fused_shared_weights(weights, num_fused_shared_ex...; symbols: _scale_fused_shared_weights, vision_topk
  - `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py` modified +64/-0 (64 lines); hunks: -6,10 +6,12; -79,6 +81,68 @@ def test_disables_shared_fusion_without_enforce(self):; symbols: test_disables_shared_fusion_without_enforce, test_v41_vision_admits_cuda_megamoe_with_dp_attention, test_enables_shared_fusion_when_enforced
  - `python/sglang/srt/models/deepseek_v4.py` modified +6/-2 (8 lines); hunks: -4455,10 +4455,14 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +3/-1 (4 lines); hunks: -257,7 +257,9 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/dsv41/vl_routing.py
@@ -1,14 +1,19 @@
+from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
+    _post_process_topk_ids,
-from sglang.srt.layers.moe.utils import has_per_rank_fused_shared_slots
+from sglang.srt.layers.moe.utils import (
+    get_moe_a2a_backend,
+    has_per_rank_fused_shared_slots,
diff -- test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py
@@ -6,10 +6,12 @@
+from sglang.srt.layers.moe import MoeA2ABackend
+from sglang.srt.models import deepseek_v4
@@ -79,6 +81,68 @@ def test_disables_shared_fusion_without_enforce(self):
+    def test_v41_vision_admits_cuda_megamoe_with_dp_attention(self):
+        """A vision-capable checkpoint must initialize for text or image serving
+        with DP attention and CUDA MegaMoE. CP, PP and other A2A paths still lack
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4455,10 +4455,14 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +80/-11; `python/sglang/srt/models/deepseek_v4.py` modified +6/-2; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +3/-1
  - tests: `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py` modified +64/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43077 - [AMD][V4.1][*/N] Fix DP attention + TP MoE decode NaN and support bounded replay

- 链接: https://github.com/sgl-project/sglang/pull/43077
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `37d2e5c34fea`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+159/-7，可读 patch 316 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +104/-0 (104 lines); hunks: -76,6 +76,7; -94,6 +95,7; symbols: _run_moe_ffn_dp_sync, op_combine_b, _mask_dp_pad_rows, _late_layer_dp_counts，涉及 `_run_moe_ffn_dp_sync, op_combine_b, _mask_dp_pad_rows`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +12/-3 (15 lines); hunks: -18,7 +18,7; -325,8 +325,17 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +104/-0 (104 lines); hunks: -76,6 +76,7; -94,6 +95,7; symbols: _run_moe_ffn_dp_sync, op_combine_b, _mask_dp_pad_rows, _late_layer_dp_counts
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +12/-3 (15 lines); hunks: -18,7 +18,7; -325,8 +325,17 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -76,6 +76,7 @@
+    DpPaddingMode,
@@ -94,6 +95,7 @@
+    set_dp_buffer_len_from_batch,
@@ -3470,6 +3472,11 @@ def _run_moe_ffn_dp_sync(
+            # The gather ships the whole padded chunk and the MoE runs on it, but
+            # graph replay never refreshes pad rows, so they hold stale pool
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -18,7 +18,7 @@
-from sglang.srt.utils.common import is_gfx95_supported, is_npu
+from sglang.srt.utils.common import is_gfx95_supported, is_hip, is_npu
@@ -325,8 +325,17 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-            # input_ids_global is a DP-wide gather, so the tail slice cannot apply.
-            ("DP attention", attn_dp_enabled_of(cfg)),
+            # DP attention + TP MoE re-sizes the MoE gather to every rank's tail
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +104/-0; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +12/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40323 - [DSV4.1][PD][1/N] Support prefill node use cp parallel strategy

- 链接: https://github.com/sgl-project/sglang/pull/40323
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py`；关联提交 `62ff466ac0c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+216/-30，可读 patch 360 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: TestDeepseekV41PDCPDSpark, setUpClass, _server_info, test_gsm8k，涉及 `TestDeepseekV41PDCPDSpark, setUpClass, _server_info`；`python/sglang/srt/models/deepseek_v4.py` modified +37/-9 (46 lines); hunks: -2724,7 +2724,8 @@ def __init__(; -3512,7 +3513,14 @@ def _run_moe_ffn_dp_sync(; symbols: __init__, _run_moe_ffn_dp_sync, determine_num_fused_shared_experts, forward，涉及 `__init__, _run_moe_ffn_dp_sync, determine_num_fused_shared_experts`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1 (8 lines); hunks: -1526,7 +1526,13 @@ def _low_ratio_prefill_indexer_metadata(; symbols: _low_ratio_prefill_indexer_metadata, low_ratio_prefill_graph, can_run_prefill_cuda_graph，涉及 `_low_ratio_prefill_indexer_metadata, low_ratio_prefill_graph, can_run_prefill_cuda_graph`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +24/-6 (30 lines); hunks: -289,23 +289,41 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: TestDeepseekV41PDCPDSpark, setUpClass, _server_info, test_gsm8k
  - `python/sglang/srt/models/deepseek_v4.py` modified +37/-9 (46 lines); hunks: -2724,7 +2724,8 @@ def __init__(; -3512,7 +3513,14 @@ def _run_moe_ffn_dp_sync(; symbols: __init__, _run_moe_ffn_dp_sync, determine_num_fused_shared_experts, forward
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1 (8 lines); hunks: -1526,7 +1526,13 @@ def _low_ratio_prefill_indexer_metadata(; symbols: _low_ratio_prefill_indexer_metadata, low_ratio_prefill_graph, can_run_prefill_cuda_graph
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +24/-6 (30 lines); hunks: -289,23 +289,41 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py
@@ -0,0 +1,127 @@
+"""V4.1 prefill CP + PD disaggregation + DSpark on eight B300 GPUs.
+GPU 0-3: TP4/CP4 prefill. GPU 4-7: TP4 decode. Both workers use the
+DeepSeek-V4.1-Flash checkpoint's bundled DSpark draft and Mooncake transfer.
+"""
+import unittest
+import requests
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -2724,7 +2724,8 @@ def __init__(
-            and config.vision_n_layers > 0,
+            and config.vision_n_layers > 0
+            and not getattr(config, "language_model_only", False),
@@ -3512,7 +3513,14 @@ def _run_moe_ffn_dp_sync(
-            hidden_states = attn_cp_interleave_reduce_scatter(hidden_states)
+            if self.config.model_type == "deepseek_v41":
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1526,7 +1526,13 @@ def _low_ratio_prefill_indexer_metadata(
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py` added +127/-0
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +37/-9; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +24/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43799 - [Docs] Cookbook: refresh SemiAnalysis AgentX launches (GLM-5.2 B300, DeepSeek-V4.1 GB300)

- 链接: https://github.com/sgl-project/sglang/pull/43799
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `b0c84d45189a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1624/-590，可读 patch 3227 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1304/-364 (1668 lines); hunks: -1,28 +1,28; -34,23 +34,18 @@ export const agentx = {；`docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +28/-27 (55 lines); hunks: -1,28 +1,28; -34,23 +34,18 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1304/-364 (1668 lines); hunks: -1,28 +1,28; -34,23 +34,18 @@ export const agentx = {
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +28/-27 (55 lines); hunks: -1,28 +1,28; -34,23 +34,18 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx
@@ -1,28 +1,28 @@
-// (SemiAnalysisAI/InferenceX main@ceb50ba21208 plus open PRs #2978, #3606, #3701, #3744, #3782, #3816, #3817, #3836, #3840), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@4f00011e81e6 plus open PRs #2978, #3606, #3701, #3817, #3836, #3859, #3860, #3890), with SA-specific settings removed.
- "generatedOn": "2026-10-08",
+ "generatedOn": "2026-10-12",
-  "main": "ceb50ba212080174e0563d2be1db9b0d654ab2ef",
+  "main": "4f00011e81e6d9eb9bda5c0f6870b58d2254f40b",
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx
@@ -1,28 +1,28 @@
-// (SemiAnalysisAI/InferenceX main@ceb50ba21208 plus open PRs #2978, #3606, #3701, #3744, #3782, #3816, #3817, #3836, #3840), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@4f00011e81e6 plus open PRs #2978, #3606, #3701, #3817, #3836, #3859, #3860, #3890), with SA-specific settings removed.
- "generatedOn": "2026-10-08",
+ "generatedOn": "2026-10-12",
-  "main": "ceb50ba212080174e0563d2be1db9b0d654ab2ef",
+  "main": "4f00011e81e6d9eb9bda5c0f6870b58d2254f40b",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1304/-364; `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +28/-27
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43734 - [DeepSeek-V4.1] Admit the NIXL transfer backend for DSpark PD

- 链接: https://github.com/sgl-project/sglang/pull/43734
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `6a7abcfc9b60`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-2 (4 lines); hunks: -297,15 +297,15 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-2 (4 lines); hunks: -297,15 +297,15 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -297,15 +297,15 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-            or cfg.disaggregation_transfer_backend != "mooncake"
+            or cfg.disaggregation_transfer_backend not in ("mooncake", "nixl")
-                "DeepSeek-V4.1 DSpark PD requires static verify, Mooncake, "
+                "DeepSeek-V4.1 DSpark PD requires static verify, Mooncake or NIXL, "
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43833 - [DeepSeek-V4.1] mHC: drop seam_open, narrow precomputed stats in take_rows

- 链接: https://github.com/sgl-project/sglang/pull/43833
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `107cff72d30c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+37/-42，可读 patch 197 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +35/-28 (63 lines); hunks: -36,11 +36,14; -156,18 +159,24 @@ def materialized(self, cfg: HcConfig) -> HcState:; symbols: materialized, with_residual, take_rows, _compute_triplet，涉及 `materialized, with_residual, take_rows`；`python/sglang/srt/models/deepseek_v4.py` modified +2/-14 (16 lines); hunks: -3324,17 +3324,10 @@ def forward_hc_pre_from_prev(; -3369,7 +3362,6 @@ def run_attn_hc(state: mhc.HcState) -> mhc.HcState:; symbols: forward_hc_pre_from_prev, run_attn_hc, run_ffn_hc，涉及 `forward_hc_pre_from_prev, run_attn_hc, run_ffn_hc`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +35/-28 (63 lines); hunks: -36,11 +36,14; -156,18 +159,24 @@ def materialized(self, cfg: HcConfig) -> HcState:; symbols: materialized, with_residual, take_rows, _compute_triplet
  - `python/sglang/srt/models/deepseek_v4.py` modified +2/-14 (16 lines); hunks: -3324,17 +3324,10 @@ def forward_hc_pre_from_prev(; -3369,7 +3362,6 @@ def run_attn_hc(state: mhc.HcState) -> mhc.HcState:; symbols: forward_hc_pre_from_prev, run_attn_hc, run_ffn_hc
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -36,11 +36,14 @@
-from sglang.srt.models.deepseek_v2 import MoEOutput, _is_hip, _is_npu, _is_xpu
+from sglang.srt.models.deepseek_v2 import MoEOutput
-from sglang.srt.utils import is_gfx95_supported
+from sglang.srt.utils import is_gfx95_supported, is_hip, is_npu, is_xpu
+_is_hip = is_hip()
+_is_npu = is_npu()
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3324,17 +3324,10 @@ def forward_hc_pre_from_prev(
-        seam_open: bool = True,
-        mega_mhc_seam_open: bool = True,
-        pre-mix. ``seam_open`` preserves the existing tail-mode boundary policy;
-        ``mega_mhc_seam_open`` disables Mega mHC for both sublayers in the layer
-        immediately before row selection."""
+        pre-mix."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +35/-28; `python/sglang/srt/models/deepseek_v4.py` modified +2/-14
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43921 - [DSv4.1] Reduce sparse-prefill workspace padding

- 链接: https://github.com/sgl-project/sglang/pull/43921
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/manual/test_dsv41_ragged_prefill.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`；关联提交 `23150f7ae005`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+274/-15，可读 patch 350 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-0 (1 lines); hunks: -2483,6 +2483,7 @@ def _build_sparse_prefill_chunk_cache(; symbols: _build_sparse_prefill_chunk_cache，涉及 `_build_sparse_prefill_chunk_cache`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-0 (1 lines); hunks: -2916,6 +2916,7 @@ def _build_opus_prefill_cache(; symbols: _build_opus_prefill_cache，涉及 `_build_opus_prefill_cache`；`test/manual/test_dsv41_ragged_prefill.py` added +215/-0 (215 lines); hunks: -0,0 +1,215; symbols: make_cache, rectangular_gather, TestRaggedPrefill, test_gather_and_attention，涉及 `make_cache, rectangular_gather, TestRaggedPrefill`；`test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +27/-1 (28 lines); hunks: -772,10 +772,36 @@ def test_sparse_prefill_c4_uses_live_extent(self):; symbols: test_sparse_prefill_c4_uses_live_extent, test_sparse_prefill_compressed_gather_packs_request_lengths, test_sparse_prefill_c128_uses_live_extent，涉及 `test_sparse_prefill_c4_uses_live_extent, test_sparse_prefill_compressed_gather_packs_request_lengths, test_sparse_prefill_c128_uses_live_extent`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-0 (1 lines); hunks: -2483,6 +2483,7 @@ def _build_sparse_prefill_chunk_cache(; symbols: _build_sparse_prefill_chunk_cache
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-0 (1 lines); hunks: -2916,6 +2916,7 @@ def _build_opus_prefill_cache(; symbols: _build_opus_prefill_cache
  - `test/manual/test_dsv41_ragged_prefill.py` added +215/-0 (215 lines); hunks: -0,0 +1,215; symbols: make_cache, rectangular_gather, TestRaggedPrefill, test_gather_and_attention
  - `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +27/-1 (28 lines); hunks: -772,10 +772,36 @@ def test_sparse_prefill_c4_uses_live_extent(self):; symbols: test_sparse_prefill_c4_uses_live_extent, test_sparse_prefill_compressed_gather_packs_request_lengths, test_sparse_prefill_c128_uses_live_extent
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -2483,6 +2483,7 @@ def _build_sparse_prefill_chunk_cache(
+            seq_lens_cpu=seq_lens_cpu_list,
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -2916,6 +2916,7 @@ def _build_opus_prefill_cache(
+            seq_lens_cpu=seq_lens_cpu,
diff -- test/manual/test_dsv41_ragged_prefill.py
@@ -0,0 +1,215 @@
+"""Standalone CUDA regression for ragged sparse-prefill history gathering."""
+import unittest
+import torch
+from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
+    CompressedGather,
+    SparsePrefillChunkCache,
diff -- test/registered/attention/unittests/dsv4/test_deepseek_v4.py
@@ -772,10 +772,36 @@ def test_sparse_prefill_c4_uses_live_extent(self):
-                expected_extent = max(max_seq_len // 4, 1)
+                expected_extent = max_seq_len // 4
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-0; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-0
  - tests: `test/manual/test_dsv41_ragged_prefill.py` added +215/-0; `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +27/-1
- 验证与风险: 选中的变更文件包含测试 `test/manual/test_dsv41_ragged_prefill.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43948 - [DSv4.1] Temporarily disable B300 PD/CP accuracy test

- 链接: https://github.com/sgl-project/sglang/pull/43948
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py`；关联提交 `07566cbf0d6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-1，可读 patch 23 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py` modified +8/-1 (9 lines); hunks: -16,7 +16,12; -51,6 +56,8; symbols: TestDeepseekV41PDCPDSpark，涉及 `TestDeepseekV41PDCPDSpark`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py` modified +8/-1 (9 lines); hunks: -16,7 +16,12; -51,6 +56,8; symbols: TestDeepseekV41PDCPDSpark
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py
@@ -16,7 +16,12 @@
-register_cuda_ci(est_time=1800, stage="extra-b", runner_config="8-gpu-b300")
+register_cuda_ci(
+    est_time=1800,
+    stage="extra-b",
+    runner_config="8-gpu-b300",
+    disabled="Temporarily disabled: DSV4.1 PD+CP B300 E2E.",
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py` modified +8/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_pd_cp_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43983 - [Docs] Cookbook: refresh SemiAnalysis AgentX launches (DeepSeek-V4.1 GB200/GB300, GLM-5.2 FP8 B300)

- 链接: https://github.com/sgl-project/sglang/pull/43983
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `dbad07a06fbe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+451/-845，可读 patch 2033 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +279/-726 (1005 lines); hunks: -1,52 +1,47; -89,14 +84,14 @@ export const agentx = {；`docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +29/-34 (63 lines); hunks: -1,52 +1,47; -1470,11 +1465,11 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +279/-726 (1005 lines); hunks: -1,52 +1,47; -89,14 +84,14 @@ export const agentx = {
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +29/-34 (63 lines); hunks: -1,52 +1,47; -1470,11 +1465,11 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx
@@ -1,52 +1,47 @@
-// (SemiAnalysisAI/InferenceX main@4f00011e81e6 plus open PRs #2978, #3606, #3701, #3817, #3836, #3859, #3860, #3890), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@029d019d1b4b plus open PRs #2978, #3606, #3817, #3836, #3859, #3860, #3927), with SA-specific settings removed.
-  "main": "4f00011e81e6d9eb9bda5c0f6870b58d2254f40b",
+  "main": "029d019d1b4bb89717ca8db137e6000d8e6bf583",
-   "2978": {
-    "run": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/34548026742",
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx
@@ -1,52 +1,47 @@
-// (SemiAnalysisAI/InferenceX main@4f00011e81e6 plus open PRs #2978, #3606, #3701, #3817, #3836, #3859, #3860, #3890), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@029d019d1b4b plus open PRs #2978, #3606, #3817, #3836, #3859, #3860, #3927), with SA-specific settings removed.
-  "main": "4f00011e81e6d9eb9bda5c0f6870b58d2254f40b",
+  "main": "029d019d1b4bb89717ca8db137e6000d8e6bf583",
-   "2978": {
-    "run": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/34548026742",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +279/-726; `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +29/-34
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43736 - [DeepSeek-V4.1] Run decoder SWA bounded replay inside the breakable prefill CUDA graph

- 链接: https://github.com/sgl-project/sglang/pull/43736
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `2341e647d36f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+303/-22，可读 patch 497 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +236/-18 (254 lines); hunks: -915,6 +915,11 @@ class LateLayerTail(msgspec.Struct, frozen=True):; -978,6 +983,12 @@ class DSV4Metadata:; symbols: LateLayerTail, rows, DSV4Metadata, core_metadata，涉及 `LateLayerTail, rows, DSV4Metadata`；`python/sglang/srt/models/deepseek_v4.py` modified +60/-3 (63 lines); hunks: -796,6 +796,29 @@ def deepseek_v4_engram_hash_ids(hasher, input_ids: torch.Te...; -3929,6 +3952,12 @@ def _scatter_tail_rows(; symbols: deepseek_v4_engram_hash_ids, deepseek_v4_enter_late_layer_tail, deepseek_v4_exit_late_layer_tail, MqaAttentionBase，涉及 `deepseek_v4_engram_hash_ids, deepseek_v4_enter_late_layer_tail, deepseek_v4_exit_late_layer_tail`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-1 (5 lines); hunks: -338,10 +338,13 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +236/-18 (254 lines); hunks: -915,6 +915,11 @@ class LateLayerTail(msgspec.Struct, frozen=True):; -978,6 +983,12 @@ class DSV4Metadata:; symbols: LateLayerTail, rows, DSV4Metadata, core_metadata
  - `python/sglang/srt/models/deepseek_v4.py` modified +60/-3 (63 lines); hunks: -796,6 +796,29 @@ def deepseek_v4_engram_hash_ids(hasher, input_ids: torch.Te...; -3929,6 +3952,12 @@ def _scatter_tail_rows(; symbols: deepseek_v4_engram_hash_ids, deepseek_v4_enter_late_layer_tail, deepseek_v4_exit_late_layer_tail, MqaAttentionBase
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-1 (5 lines); hunks: -338,10 +338,13 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -915,6 +915,11 @@ class LateLayerTail(msgspec.Struct, frozen=True):
+    # Prefill CUDA graph: token_indices/positions are persistent buffers of a fixed
+    # capacity (real rows first, padding after); scatter_indices maps every row back
+    # into the extend, padding rows to a dummy row past the end.
+    scatter_indices: Optional[torch.Tensor] = None
+    real_rows_count: Optional[int] = None
@@ -978,6 +983,12 @@ class DSV4Metadata:
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -796,6 +796,29 @@ def deepseek_v4_engram_hash_ids(hasher, input_ids: torch.Tensor) -> torch.Tensor
+def deepseek_v4_enter_late_layer_tail(sentinel: torch.Tensor) -> torch.Tensor:
+    # Decoder SWA bounded replay under the prefill CUDA graph: swap the attention
+    # backend onto the tail metadata of the *live* batch (the captured args hold
+    # the capture-time batch). The sentinel keeps the break in the replay sequence.
+    forward_batch = get_tc_piecewise_forward_context().forward_batch
+    get_attn_backend().prefill_graph_enter_late_layer_tail(forward_batch)
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -338,10 +338,13 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +236/-18; `python/sglang/srt/models/deepseek_v4.py` modified +60/-3; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43812 - [DSV4.1] Support decoder SWA bounded replay with CUDA DP attention

- 链接: https://github.com/sgl-project/sglang/pull/43812
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `5917604a9577`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+151/-83，可读 patch 315 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +38/-76 (114 lines); hunks: -76,7 +76,6; -96,7 +95,6; symbols: _mask_dp_pad_rows, _late_layer_dp_counts, _enter_late_layer_dp, _exit_late_layer_dp，涉及 `_mask_dp_pad_rows, _late_layer_dp_counts, _enter_late_layer_dp`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +13/-7 (20 lines); hunks: -18,7 +18,7; -343,15 +343,21 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +38/-76 (114 lines); hunks: -76,7 +76,6; -96,7 +95,6; symbols: _mask_dp_pad_rows, _late_layer_dp_counts, _enter_late_layer_dp, _exit_late_layer_dp
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +13/-7 (20 lines); hunks: -18,7 +18,7; -343,15 +343,21 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -76,7 +76,6 @@
-    DpPaddingMode,
@@ -96,7 +95,6 @@
-    set_dp_buffer_len_from_batch,
@@ -166,6 +164,11 @@
+from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
+    enter_late_layer_dp,
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -18,7 +18,7 @@
-from sglang.srt.utils.common import is_gfx95_supported, is_hip, is_npu
+from sglang.srt.utils.common import is_gfx95_supported, is_npu
@@ -343,15 +343,21 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-            # DP attention + TP MoE re-sizes the MoE gather to every rank's tail
-            # (deepseek_v4 _late_layer_dp_counts, ROCm only); other DP layouts do not.
+            # Late-layer communication uses one row count per attention-DP rank.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +38/-76; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +13/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43993 - [DSV4.1] Skip Mega mHC fusion on 0-row (DP-idle) batches

- 链接: https://github.com/sgl-project/sglang/pull/43993
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `684fea8af3b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +1/-0 (1 lines); hunks: -603,6 +603,7 @@ def _post_fusion(; symbols: _post_fusion，涉及 `_post_fusion`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +1/-0 (1 lines); hunks: -603,6 +603,7 @@ def _post_fusion(; symbols: _post_fusion
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -603,6 +603,7 @@ def _post_fusion(
+        and y.shape[0] > 0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_mhc.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44144 - [DSV4.1] Derive the late-layer DP geometry from the captured shape under the breakable prefill graph

- 链接: https://github.com/sgl-project/sglang/pull/44144
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `e00754bab19a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+27/-17，可读 patch 89 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +6/-5 (11 lines); hunks: -4153,6 +4153,11 @@ def _forward_layers_hc_pre_from_prev(; -4167,12 +4172,8 @@ def _forward_layers_hc_pre_from_prev(; symbols: _forward_layers_hc_pre_from_prev，涉及 `_forward_layers_hc_pre_from_prev`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +6/-5 (11 lines); hunks: -4153,6 +4153,11 @@ def _forward_layers_hc_pre_from_prev(; -4167,12 +4172,8 @@ def _forward_layers_hc_pre_from_prev(; symbols: _forward_layers_hc_pre_from_prev
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4153,6 +4153,11 @@ def _forward_layers_hc_pre_from_prev(
+        tail_in_graph = (
+            tail is not None
+            and tail.scatter_indices is not None
+            and is_in_breakable_cuda_graph()
+        )
@@ -4167,12 +4172,8 @@ def _forward_layers_hc_pre_from_prev(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +6/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43166 - [DSv4.1] Fold encoder-SWA replay into the extend forward

- 链接: https://github.com/sgl-project/sglang/pull/43166
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `c891c5c7ca5c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+678/-54，可读 patch 863 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +30/-0 (30 lines); hunks: -941,6 +941,13 @@ def _tail_rows(; -1103,6 +1110,7 @@ class DeepseekV4AttnBackend(; symbols: _tail_rows, _pad_rows, DeepseekV4AttnBackend, __init__，涉及 `_tail_rows, _pad_rows, DeepseekV4AttnBackend`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +30/-0 (30 lines); hunks: -941,6 +941,13 @@ def _tail_rows(; -1103,6 +1110,7 @@ class DeepseekV4AttnBackend(; symbols: _tail_rows, _pad_rows, DeepseekV4AttnBackend, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -941,6 +941,13 @@ def _tail_rows(
+def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch.Tensor:
+    assert t.shape[0] <= num_rows, (t.shape[0], num_rows)
+    if t.shape[0] == num_rows:
+        return t
+    return torch.nn.functional.pad(t, (0, num_rows - t.shape[0]))
@@ -1103,6 +1110,7 @@ class DeepseekV4AttnBackend(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +30/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44326 - [DSv4.1] Support TRT-LLM decoder bounded replay with BCG

- 链接: https://github.com/sgl-project/sglang/pull/44326
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `64a0a08f0a5d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+118/-23，可读 patch 316 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +12/-7 (19 lines); hunks: -382,11 +382,7 @@ def _forward_trtllm_prefill(; -395,7 +391,12 @@ def _forward_trtllm_prefill(; symbols: _forward_trtllm_prefill，涉及 `_forward_trtllm_prefill`；`python/sglang/srt/models/deepseek_v4.py` modified +2/-0 (2 lines); hunks: -2466,6 +2466,8 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-8 (14 lines); hunks: -215,10 +215,12 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; -266,12 +268,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +12/-7 (19 lines); hunks: -382,11 +382,7 @@ def _forward_trtllm_prefill(; -395,7 +391,12 @@ def _forward_trtllm_prefill(; symbols: _forward_trtllm_prefill
  - `python/sglang/srt/models/deepseek_v4.py` modified +2/-0 (2 lines); hunks: -2466,6 +2466,8 @@ def forward(; symbols: forward
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-8 (14 lines); hunks: -215,10 +215,12 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; -266,12 +268,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py
@@ -382,11 +382,7 @@ def _forward_trtllm_prefill(
-        """Drive the decode kernel as varlen prefill with one table row per token.
-        ``seq_lens`` includes cached prefixes; the kernel derives causal SWA
-        validity from it. This path runs eagerly.
-        """
+        """Run varlen prefill eagerly, including at BCG breaks."""
@@ -395,7 +391,12 @@ def _forward_trtllm_prefill(
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -2466,6 +2466,8 @@ def forward(
+                    # TRT-LLM returns BF16 even with FP8 queries.
+                    dtype=x.dtype,
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -215,10 +215,12 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-        and cfg.cuda_graph_config.prefill.backend != Backend.DISABLED
+        and cfg.cuda_graph_config.prefill.backend
+        not in (Backend.DISABLED, Backend.BREAKABLE)
-            "DeepSeek-V4.1 TRT-LLM requires --cuda-graph-backend-prefill disabled"
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +12/-7; `python/sglang/srt/models/deepseek_v4.py` modified +2/-0; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44051 - [DeepSeek-V4.1] DeepSelect cluster top-k for long rows and bf16 index logits

- 链接: https://github.com/sgl-project/sglang/pull/44051
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh`；关联提交 `9d68ecce2e81`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+1247/-330，可读 patch 2131 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh` modified +55/-37 (92 lines); hunks: -9,30 +9,39; -41,12 +50,11 @@ struct BlockAmaxParams {。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh` modified +55/-37 (92 lines); hunks: -9,30 +9,39; -41,12 +50,11 @@ struct BlockAmaxParams {
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh
@@ -9,30 +9,39 @@
+#include <algorithm>
+#include <type_traits>
-/// block, the row's newest block forced to +inf. Contract: BlockAmaxKernel.
+/// block, the row's newest block forced to +inf. Scores and keys are each fp32
+/// or bf16; a bf16 score's max is exact in either key type. Contract: BlockAmaxKernel.
+template <typename InT, typename OutT>
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh` modified +55/-37
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/deepseek_v4/block_amax.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44368 - [Doc][AMD] Update v41 amd cookbook 1015

- 链接: https://github.com/sgl-project/sglang/pull/44368
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `4851d182a1a5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+18/-15，可读 patch 107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +3/-1 (4 lines); hunks: -56,7 +56,7 @@ export const config = {; -357,6 +357,7 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-14 (29 lines); hunks: -42,7 +42,7 @@ docker run --gpus all \; -52,7 +52,7 @@ docker run \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +3/-1 (4 lines); hunks: -56,7 +56,7 @@ export const config = {; -357,6 +357,7 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-14 (29 lines); hunks: -42,7 +42,7 @@ docker run --gpus all \; -52,7 +52,7 @@ docker run \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -56,7 +56,7 @@ export const config = {
-    mi355x: "lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261012",
+    mi355x: "lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261013",
@@ -357,6 +357,7 @@ export const config = {
+        "SGLANG_OPT_HIP_FLYDSL_MXFP8=1",
@@ -394,6 +395,7 @@ export const config = {
+        "SGLANG_OPT_HIP_FLYDSL_MXFP8=1",
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -42,7 +42,7 @@ docker run --gpus all \
-docker pull lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261012
+docker pull lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261013
@@ -52,7 +52,7 @@ docker run \
-    lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261012 \
+    lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261013 \
@@ -222,20 +222,20 @@ Only the L2 tier is exposed here. For the storage (L3) tier and the canonical fl
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +3/-1; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-14
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44347 - [Fix] dsv41: Bound MoE routing to live SWA graph-tail rows

- 链接: https://github.com/sgl-project/sglang/pull/44347
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `d4daf5236952`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+21/-10，可读 patch 57 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +21/-10 (31 lines); hunks: -1192,11 +1192,7 @@ def __init__(; -1864,13 +1860,24 @@ def enter_late_layer_tail(self, forward_batch: ForwardBa...; symbols: __init__, enter_late_layer_tail, exit_late_layer_tail，涉及 `__init__, enter_late_layer_tail, exit_late_layer_tail`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +21/-10 (31 lines); hunks: -1192,11 +1192,7 @@ def __init__(; -1864,13 +1860,24 @@ def enter_late_layer_tail(self, forward_batch: ForwardBa...; symbols: __init__, enter_late_layer_tail, exit_late_layer_tail
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1192,11 +1192,7 @@ def __init__(
-        # Prefill CUDA graph tail block (bounded replay inside the graph): row
-        # capacity, persistent index/location buffers, held metadata per block size.
-        self._bcg_tail_capacity: Optional[int] = None
-        self._bcg_tail_buffers: Optional[tuple] = None
-        self._bcg_tail_metadata: Dict[int, DSV4Metadata] = {}
+        self._bcg_tail_num_token_non_padded: Optional[torch.Tensor] = None
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +21/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44555 - [DSv4.1] Fuse request-window KV copies

- 链接: https://github.com/sgl-project/sglang/pull/44555
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `91f6ef23223d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+160/-14，可读 patch 190 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +2/-14 (16 lines); hunks: -4,6 +4,7; -126,20 +127,7 @@ def copy_packed_tokens(src, dst, src_loc, dst_loc, *, page_...; symbols: copy_packed_tokens, _capturing，涉及 `copy_packed_tokens, _capturing`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +2/-14 (16 lines); hunks: -4,6 +4,7; -126,20 +127,7 @@ def copy_packed_tokens(src, dst, src_loc, dst_loc, *, page_...; symbols: copy_packed_tokens, _capturing
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -4,6 +4,7 @@
+from sglang.kernels.ops.attention.dsv4.request_window_copy import copy_packed_rows
@@ -126,20 +127,7 @@ def copy_packed_tokens(src, dst, src_loc, dst_loc, *, page_size, layout=KVLayout
-    src_loc, dst_loc = src_loc.long(), dst_loc.long()
-    for width, base in (
-        (layout.data_bytes, 0),
-        (layout.scale_bytes, page_size * layout.data_bytes),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +2/-14
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/dsv41_request_window.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43922 - [Perf] deepseek-v4.1: Integrate FlashMLA MegaAttention with NVFP4 KV

- 链接: https://github.com/sgl-project/sglang/pull/43922
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` 等 6 个文件；关联提交 `a93f16f0cfcf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+570/-29，可读 patch 830 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +145/-14 (159 lines); hunks: -638,6 +638,25 @@ def _freqs_cis_to_cos_sin(; -755,6 +774,23 @@ def deepseek_v4_attention_with_output(; symbols: _freqs_cis_to_cos_sin, _fp8_wo_a_einsum, _apply_gguf_grouped_wo_a, deepseek_v4_attention_with_output，涉及 `_freqs_cis_to_cos_sin, _fp8_wo_a_einsum, _apply_gguf_grouped_wo_a`；`python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` added +121/-0 (121 lines); hunks: -0,0 +1,121; symbols: interleave_query_rows, pack_query, interleave_output_columns, quantize_wo_a，涉及 `interleave_query_rows, pack_query, interleave_output_columns`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +43/-5 (48 lines); hunks: -993,9 +993,6 @@ class DSV4Metadata:; -1113,6 +1110,7 @@ class DeepseekV4AttnBackend(; symbols: DSV4Metadata, core_metadata, DeepseekV4AttnBackend, shared_read_ends，涉及 `DSV4Metadata, core_metadata, DeepseekV4AttnBackend`；`python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +13/-5 (18 lines); hunks: -18,6 +18,9; -535,15 +538,20 @@ def is_dsv4_trtllm_attn_enabled() -> bool:; symbols: is_dsv4_trtllm_attn_enabled, is_dsv4_mega_attn_enabled, create_deepseek_v4_attn_backend，涉及 `is_dsv4_trtllm_attn_enabled, is_dsv4_mega_attn_enabled, create_deepseek_v4_attn_backend`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +145/-14 (159 lines); hunks: -638,6 +638,25 @@ def _freqs_cis_to_cos_sin(; -755,6 +774,23 @@ def deepseek_v4_attention_with_output(; symbols: _freqs_cis_to_cos_sin, _fp8_wo_a_einsum, _apply_gguf_grouped_wo_a, deepseek_v4_attention_with_output
  - `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` added +121/-0 (121 lines); hunks: -0,0 +1,121; symbols: interleave_query_rows, pack_query, interleave_output_columns, quantize_wo_a
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +43/-5 (48 lines); hunks: -993,9 +993,6 @@ class DSV4Metadata:; -1113,6 +1110,7 @@ class DeepseekV4AttnBackend(; symbols: DSV4Metadata, core_metadata, DeepseekV4AttnBackend, shared_read_ends
  - `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +13/-5 (18 lines); hunks: -18,6 +18,9; -535,15 +538,20 @@ def is_dsv4_trtllm_attn_enabled() -> bool:; symbols: is_dsv4_trtllm_attn_enabled, is_dsv4_mega_attn_enabled, create_deepseek_v4_attn_backend
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +33/-0 (33 lines); hunks: -26,6 +26,23; -48,6 +65,22 @@ def apply_deepseek_v4_defaults(server_args: ServerArgs, model...; symbols: _default_dsv4_attention_backend, apply_deepseek_v4_defaults
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -638,6 +638,25 @@ def _freqs_cis_to_cos_sin(
+def _fp8_wo_a_einsum(
+    o_fp8: torch.Tensor,
+    o_s: torch.Tensor,
+    weight: torch.Tensor,
+    weight_scale: torch.Tensor,
+    recipe: Tuple[int, int, int],
diff -- python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py
@@ -0,0 +1,121 @@
+from __future__ import annotations
+from typing import Optional, Tuple
+import torch
+from sglang.kernels.ops.quantization.fp8_kernel import (
+    sglang_per_token_group_quant_fp8,
+)
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -993,9 +993,6 @@ class DSV4Metadata:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +145/-14; `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` added +121/-0; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +43/-5; `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py` modified +13/-5; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +33/-0; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41303 - [Fix] deepseek-v4.1: Keep the full SWA window for short bounded-replay extends

- 链接: https://github.com/sgl-project/sglang/pull/41303
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；关联提交 `ed8c3139f1f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+115/-28，可读 patch 286 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-2 (3 lines); hunks: -2085,8 +2085,7 @@ def _build_late_layer_tail_metadata(; symbols: _build_late_layer_tail_metadata，涉及 `_build_late_layer_tail_metadata`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +0/-2 (2 lines); hunks: -1625,8 +1625,6 @@ def _build_late_layer_tail_metadata(; symbols: _build_late_layer_tail_metadata，涉及 `_build_late_layer_tail_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-2 (3 lines); hunks: -2085,8 +2085,7 @@ def _build_late_layer_tail_metadata(; symbols: _build_late_layer_tail_metadata
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +0/-2 (2 lines); hunks: -1625,8 +1625,6 @@ def _build_late_layer_tail_metadata(; symbols: _build_late_layer_tail_metadata
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -2085,8 +2085,7 @@ def _build_late_layer_tail_metadata(
-        replay: each request's last SWA_WINDOW extend tokens, whose window is floored at the
-        tail start since no window KV before it is written at those layers."""
+        replay: each request's last SWA_WINDOW extend tokens."""
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1625,8 +1625,6 @@ def _build_late_layer_tail_metadata(
-        # Each request contributes only its last SWA_WINDOW extend tokens, with the
-        # window floored at the tail start: window KV before it is never written here.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-2; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44654 - [Doc] cookbook: Add SemiAnalysis AgentX launches to Muse Spark Open, refresh DeepSeek-V4.1-Flash

- 链接: https://github.com/sgl-project/sglang/pull/44654
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `fd4b75c69600`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+3411/-490，可读 patch 4777 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1021/-371 (1392 lines); hunks: -1,21 +1,36; -58,14 +73,6 @@ export const agentx = {；`docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +24/-9 (33 lines); hunks: -1,21 +1,36。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1021/-371 (1392 lines); hunks: -1,21 +1,36; -58,14 +73,6 @@ export const agentx = {
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +24/-9 (33 lines); hunks: -1,21 +1,36
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx
@@ -1,21 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@6fff051b9f0d plus open PRs #3927, #3953), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@c08eb51d3bd5 plus open PRs #4094, #4111, #4112, #4141, #4146), with SA-specific settings removed.
- "generatedOn": "2026-10-13",
+ "generatedOn": "2026-10-15",
-  "main": "6fff051b9f0dd578b1bd0a11dc84dfc502c31e5d",
+  "main": "c08eb51d3bd536ae3aac8d9b1843b363411611ff",
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx
@@ -1,21 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@6fff051b9f0d plus open PRs #3927, #3953), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@c08eb51d3bd5 plus open PRs #4094, #4111, #4112, #4141, #4146), with SA-specific settings removed.
- "generatedOn": "2026-10-13",
+ "generatedOn": "2026-10-15",
-  "main": "6fff051b9f0dd578b1bd0a11dc84dfc502c31e5d",
+  "main": "c08eb51d3bd536ae3aac8d9b1843b363411611ff",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1021/-371; `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +24/-9
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44131 - [Fix] DSv4.1: Fix BCG image handling and add multimodal bounded replay coverage

- 链接: https://github.com/sgl-project/sglang/pull/44131
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`；关联提交 `06934575b9eb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+177/-20，可读 patch 301 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` added +121/-0 (121 lines); hunks: -0,0 +1,121; symbols: TestDeepseekV41BCGMultimodal, test_replay_uses_prepared_image_ids_without_mutating_scheduler_ids, outer_forward, test_image_engram_mask_does_not_depend_on_capture_batch_mm_metadata，涉及 `TestDeepseekV41BCGMultimodal, test_replay_uses_prepared_image_ids_without_mutating_scheduler_ids, outer_forward`；`python/sglang/srt/models/deepseek_v4.py` modified +0/-3 (3 lines); hunks: -3659,12 +3659,9 @@ def _forward_layers_hc_pre_from_prev(; symbols: _forward_layers_hc_pre_from_prev，涉及 `_forward_layers_hc_pre_from_prev`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` added +121/-0 (121 lines); hunks: -0,0 +1,121; symbols: TestDeepseekV41BCGMultimodal, test_replay_uses_prepared_image_ids_without_mutating_scheduler_ids, outer_forward, test_image_engram_mask_does_not_depend_on_capture_batch_mm_metadata
  - `python/sglang/srt/models/deepseek_v4.py` modified +0/-3 (3 lines); hunks: -3659,12 +3659,9 @@ def _forward_layers_hc_pre_from_prev(; symbols: _forward_layers_hc_pre_from_prev
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py
@@ -0,0 +1,121 @@
+"""Regression tests for multimodal IDs and Engram masking during graph replay."""
+import unittest
+from contextlib import nullcontext
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3659,12 +3659,9 @@ def _forward_layers_hc_pre_from_prev(
-                # Only multimodal placeholders become image_token_id, so a text-only
-                # batch skips this full-residual where.
-                    and forward_batch.contains_mm_inputs()
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` added +121/-0
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +0/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44673 - [Fix] deepseek-v4.1: Keep the DSpark draft SWA out of the radix tree

- 链接: https://github.com/sgl-project/sglang/pull/44673
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py`；关联提交 `fad7d95a7f1a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+365/-71，可读 patch 793 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +43/-4 (47 lines); hunks: -46,7 +46,9; -2311,7 +2313,10 @@ def init_forward_metadata_in_graph(self, forward_batch: F...; symbols: init_forward_metadata_in_graph, make_core_attn_metadata，涉及 `init_forward_metadata_in_graph, make_core_attn_metadata`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +52/-7 (59 lines); hunks: -112,6 +112,18 @@ def get_compress_state_write_pad(compress_ratio: int, ring_...; -1083,13 +1095,14 @@ def __init__(; symbols: get_compress_state_write_pad, uses_draft_swa_ring, get_draft_swa_ring_size, get_swa_ring_size，涉及 `get_compress_state_write_pad, uses_draft_swa_ring, get_draft_swa_ring_size`；`test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py` modified +2/-2 (4 lines); hunks: -121,7 +121,7 @@ def test_dspark_verify_metadata_graph_routing(self):; -130,7 +130,7 @@ def test_build_unified_commit_inject_layout(self):; symbols: test_dspark_verify_metadata_graph_routing, test_build_unified_commit_inject_layout, test_build_ring_commit_inject_layout，涉及 `test_dspark_verify_metadata_graph_routing, test_build_unified_commit_inject_layout, test_build_ring_commit_inject_layout`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +43/-4 (47 lines); hunks: -46,7 +46,9; -2311,7 +2313,10 @@ def init_forward_metadata_in_graph(self, forward_batch: F...; symbols: init_forward_metadata_in_graph, make_core_attn_metadata
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +52/-7 (59 lines); hunks: -112,6 +112,18 @@ def get_compress_state_write_pad(compress_ratio: int, ring_...; -1083,13 +1095,14 @@ def __init__(; symbols: get_compress_state_write_pad, uses_draft_swa_ring, get_draft_swa_ring_size, get_swa_ring_size
  - `test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py` modified +2/-2 (4 lines); hunks: -121,7 +121,7 @@ def test_dspark_verify_metadata_graph_routing(self):; -130,7 +130,7 @@ def test_build_unified_commit_inject_layout(self):; symbols: test_dspark_verify_metadata_graph_routing, test_build_unified_commit_inject_layout, test_build_ring_commit_inject_layout
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -46,7 +46,9 @@
+    BuildDsparkSwaRingIndices,
+    swa_ring_rows,
@@ -2311,7 +2313,10 @@ def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
-            if self.token_to_kv_pool.request_window is None:
+            if (
+                self.token_to_kv_pool.request_window is None
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -112,6 +112,18 @@ def get_compress_state_write_pad(compress_ratio: int, ring_size: int) -> int:
+def uses_draft_swa_ring() -> bool:
+    """Whether the DSpark draft keeps its SWA KV in a per-request ring, so no SWA
+    state is tree-owned under encoder replay. The HIP backend still addresses the
+    draft SWA through the target's paged full-to-SWA mapping."""
+    return get_exec().features.enable_encoder_swa_bounded_replay and not _is_hip
+def get_draft_swa_ring_size(sliding_window: int, max_draft_tokens: int) -> int:
diff -- test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py
@@ -121,7 +121,7 @@ def test_dspark_verify_metadata_graph_routing(self):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +43/-4; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +52/-7
  - tests: `test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44712 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.5 and DeepSeek-V4.1-Flash GB300

- 链接: https://github.com/sgl-project/sglang/pull/44712
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `5e240a200dd0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+827/-1423，可读 patch 3401 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +115/-87 (202 lines); hunks: -1,37 +1,22; -441,9 +426,9 @@ export const agentx = {；`docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +7/-22 (29 lines); hunks: -1,37 +1,22。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +115/-87 (202 lines); hunks: -1,37 +1,22; -441,9 +426,9 @@ export const agentx = {
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +7/-22 (29 lines); hunks: -1,37 +1,22
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx
@@ -1,37 +1,22 @@
-// (SemiAnalysisAI/InferenceX main@c08eb51d3bd5 plus open PRs #4094, #4111, #4112, #4141, #4146), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@12dbddac599f plus open PRs #4033, #4162), with SA-specific settings removed.
- "generatedOn": "2026-10-15",
+ "generatedOn": "2026-10-16",
-  "main": "c08eb51d3bd536ae3aac8d9b1843b363411611ff",
+  "main": "12dbddac599f461400aa6a5542d29bc6e40a497c",
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx
@@ -1,37 +1,22 @@
-// (SemiAnalysisAI/InferenceX main@c08eb51d3bd5 plus open PRs #4094, #4111, #4112, #4141, #4146), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@12dbddac599f plus open PRs #4033, #4162), with SA-specific settings removed.
- "generatedOn": "2026-10-15",
+ "generatedOn": "2026-10-16",
-  "main": "c08eb51d3bd536ae3aac8d9b1843b363411611ff",
+  "main": "12dbddac599f461400aa6a5542d29bc6e40a497c",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +115/-87; `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx` modified +7/-22
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44696 - [CI] [NVIDIA] DSv4.1-Flash: Split GB300 accuracy test into one file per config

- 链接: https://github.com/sgl-project/sglang/pull/44696
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/test/dsv41_flash_common.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`；关联提交 `21791e7023a3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+143/-80，可读 patch 264 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` added +39/-0 (39 lines); hunks: -0,0 +1,39; symbols: TestDSV41FlashTrtllmBoundedBCG，涉及 `TestDSV41FlashTrtllmBoundedBCG`；`python/sglang/test/dsv41_flash_common.py` renamed +9/-80 (89 lines); hunks: -1,30 +1,25; -36,7 +31,7 @@ class DSV41FlashAccuracyMixin(GSM8KMixin):; symbols: DSV41FlashAccuracyMixin, setUpClass, test_mmmu_pro, TestDSV41FlashTP4EP4DSpark，涉及 `DSV41FlashAccuracyMixin, setUpClass, test_mmmu_pro`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` added +39/-0 (39 lines); hunks: -0,0 +1,39; symbols: TestDSV41FlashTrtllmBoundedBCG
  - `python/sglang/test/dsv41_flash_common.py` renamed +9/-80 (89 lines); hunks: -1,30 +1,25; -36,7 +31,7 @@ class DSV41FlashAccuracyMixin(GSM8KMixin):; symbols: DSV41FlashAccuracyMixin, setUpClass, test_mmmu_pro, TestDSV41FlashTP4EP4DSpark
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py
@@ -0,0 +1,39 @@
+"""DeepSeek-V4.1-Flash + DSPARK accuracy on four GB300 GPUs: TRT-LLM bounded BCG.
+TP4 + EP4 with TRT-LLM varlen attention and decoder SWA bounded replay inside
+breakable prefill graphs.
+"""
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
diff -- python/sglang/test/dsv41_flash_common.py
@@ -1,30 +1,25 @@
-"""DeepSeek-V4.1-Flash accuracy with DSPARK on four GB300 GPUs.
+"""Shared DeepSeek-V4.1-Flash + DSPARK accuracy recipe for the GB300 tests.
-Run GSM8K and MMMU-Pro in TP4+EP4 and DP-attention4 + EP4 configurations,
-plus decoder SWA bounded replay inside breakable prefill graphs with the
-default and TRT-LLM attention backends.
-The DP+EP recipe is intentionally exercised rather than skipped: startup or
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` added +39/-0; `python/sglang/test/dsv41_flash_common.py` renamed +9/-80
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`, `python/sglang/test/dsv41_flash_common.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44783 - [Perf] DSv4.1: Skip discarded KV rows during window commit

- 链接: https://github.com/sgl-project/sglang/pull/44783
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `8e3f11b2193d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+171/-11，可读 patch 220 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +8/-10 (18 lines); hunks: -4,7 +4,10; -241,17 +244,12 @@ def buffer(self, layer):; symbols: buffer, commit，涉及 `buffer, commit`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +8/-10 (18 lines); hunks: -4,7 +4,10; -241,17 +244,12 @@ def buffer(self, layer):; symbols: buffer, commit
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -4,7 +4,10 @@
-from sglang.kernels.ops.attention.dsv4.request_window_copy import copy_packed_rows
+from sglang.kernels.ops.attention.dsv4.request_window_copy import (
+    commit_packed_rows,
+    copy_packed_rows,
+)
@@ -241,17 +244,12 @@ def buffer(self, layer):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +8/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/dsv41_request_window.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43813 - [Feat] dsv4.1: Support encoder SWA bounded replay with CUDA DP attention

- 链接: https://github.com/sgl-project/sglang/pull/43813
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `aaf5f397a5a6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+56/-16，可读 patch 185 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +16/-10 (26 lines); hunks: -234,6 +234,22 @@ def validate_deepseek_v4_cp(server_args: ServerArgs) -> None:; -268,7 +284,6 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v4_cp, validate_deepseek_v41_encoder_replay_budget, validate_deepseek_v41_features，涉及 `validate_deepseek_v4_cp, validate_deepseek_v41_encoder_replay_budget, validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +16/-10 (26 lines); hunks: -234,6 +234,22 @@ def validate_deepseek_v4_cp(server_args: ServerArgs) -> None:; -268,7 +284,6 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v4_cp, validate_deepseek_v41_encoder_replay_budget, validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -234,6 +234,22 @@ def validate_deepseek_v4_cp(server_args: ServerArgs) -> None:
+def validate_deepseek_v41_encoder_replay_budget(server_args: ServerArgs) -> None:
+    cfg = resolving_view(server_args)
+    if not cfg.enable_encoder_swa_bounded_replay:
+        return
+    if (
+        cfg.max_running_requests is None
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +16/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44403 - [Perf] DSv4.1: Enable decoder bounded replay by default

- 链接: https://github.com/sgl-project/sglang/pull/44403
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `python/sglang/kernels/jit/csrc/deepseek_v4/candidate_block_table.cuh`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/models/deepseek_v4.py` 等 9 个文件；关联提交 `360382454170`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+163/-99，可读 patch 446 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +3/-6 (9 lines); hunks: -166,9 +166,9 @@ export const config = {; -234,7 +234,6 @@ export const config = {；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +3/-1 (4 lines); hunks: -23,7 +23,9 @@ class TestDSV41FlashTrtllmBoundedBCG(DSV41FlashAccuracyMixin,...; symbols: TestDSV41FlashTrtllmBoundedBCG，涉及 `TestDSV41FlashTrtllmBoundedBCG`；`python/sglang/srt/models/deepseek_v4.py` modified +2/-1 (3 lines); hunks: -3771,7 +3771,8 @@ def _forward_layers_hc_pre_from_prev(; symbols: _forward_layers_hc_pre_from_prev，涉及 `_forward_layers_hc_pre_from_prev`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +41/-29 (70 lines); hunks: -178,7 +178,7 @@ def validate_deepseek_v4_cp(server_args: ServerArgs) -> None:; -373,37 +373,49 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v4_cp, validate_deepseek_v41_features，涉及 `validate_deepseek_v4_cp, validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +3/-6 (9 lines); hunks: -166,9 +166,9 @@ export const config = {; -234,7 +234,6 @@ export const config = {
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +3/-1 (4 lines); hunks: -23,7 +23,9 @@ class TestDSV41FlashTrtllmBoundedBCG(DSV41FlashAccuracyMixin,...; symbols: TestDSV41FlashTrtllmBoundedBCG
  - `python/sglang/srt/models/deepseek_v4.py` modified +2/-1 (3 lines); hunks: -3771,7 +3771,8 @@ def _forward_layers_hc_pre_from_prev(; symbols: _forward_layers_hc_pre_from_prev
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +41/-29 (70 lines); hunks: -178,7 +178,7 @@ def validate_deepseek_v4_cp(server_args: ServerArgs) -> None:; -373,37 +373,49 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v4_cp, validate_deepseek_v41_features
  - `test/registered/kernels/ops/attention/test_dsv41_candidate_table_boundary.py` added +61/-0 (61 lines); hunks: -0,0 +1,61; symbols: TestCandidateTableBoundary, test_speculative_context_boundary
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -166,9 +166,9 @@ export const config = {
-          { id: "off", label: "Off (default)" },
-          { id: "on", label: "On (faster prefill)",
-            flags: ["--enable-decoder-swa-bounded-replay"] },
+          { id: "on", label: "Automatic (default)" },
+          { id: "off", label: "Off (full prefill)",
+            flags: ["--no-enable-decoder-swa-bounded-replay"] },
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py
@@ -23,7 +23,9 @@ class TestDSV41FlashTrtllmBoundedBCG(DSV41FlashAccuracyMixin, CustomTestCase):
-        "--enable-decoder-swa-bounded-replay",
+    ]
+    max_running_requests = "64"
+    graph_args = [
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3771,7 +3771,8 @@ def _forward_layers_hc_pre_from_prev(
-            and (forward_batch.is_extend_in_batch or _is_hip)
+            # The prefill graph's capture batch leaves is_extend_in_batch unset.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +3/-6; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-3
  - tests: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +3/-1; `test/registered/kernels/ops/attention/test_dsv41_candidate_table_boundary.py` added +61/-0; `python/sglang/test/dsv41_flash_common.py` modified +13/-3
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +2/-1; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +41/-29; `python/sglang/kernels/jit/csrc/deepseek_v4/candidate_block_table.cuh` modified +23/-12
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`, `test/registered/kernels/ops/attention/test_dsv41_candidate_table_boundary.py`, `python/sglang/test/dsv41_flash_common.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44848 - [Doc] cookbook: Allow PD with DSpark for DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/44848
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `4cbea9d3c72f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+1/-2，可读 patch 17 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +0/-1 (1 lines); hunks: -98,7 +98,6 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -204,7 +204,7 @@ Prefill/decode disaggregation is validated token-identical a...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +0/-1 (1 lines); hunks: -98,7 +98,6 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -204,7 +204,7 @@ Prefill/decode disaggregation is validated token-identical a...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -98,7 +98,6 @@ export const config = {
-      incompatibleSpeculativeAlgorithms: ["DSPARK"],
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -204,7 +204,7 @@ Prefill/decode disaggregation is validated token-identical against a single serv
-PD and speculative decoding cannot be combined.
+PD runs with DSpark: on a DSpark recipe both Playground roles keep the speculative flags, and the prefill and decode servers must both pass them. The server accepts this with Moon
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +0/-1; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42787 - [Refactor] dsv41: Shard Engram tables on hash-column boundaries

- 链接: https://github.com/sgl-project/sglang/pull/42787
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`；关联提交 `01dc08e23f68`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+53/-6，可读 patch 99 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +3/-1 (4 lines); hunks: -390,7 +390,9 @@ def _engram_table(rows):; symbols: _engram_table，涉及 `_engram_table`；`python/sglang/srt/layers/engram.py` modified +50/-5 (55 lines); hunks: -192,6 +192,15 @@ def from_config(cls, config) -> Optional[EngramLayout]:; -745,22 +754,55 @@ def finish_load(self, label: str):; symbols: from_config, column_bounds, compute_engram_hash_ids, finish_load，涉及 `from_config, column_bounds, compute_engram_hash_ids`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +3/-1 (4 lines); hunks: -390,7 +390,9 @@ def _engram_table(rows):; symbols: _engram_table
  - `python/sglang/srt/layers/engram.py` modified +50/-5 (55 lines); hunks: -192,6 +192,15 @@ def from_config(cls, config) -> Optional[EngramLayout]:; -745,22 +754,55 @@ def finish_load(self, label: str):; symbols: from_config, column_bounds, compute_engram_hash_ids, finish_load
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v4_amd_tp4.py
@@ -390,7 +390,9 @@ def _engram_table(rows):
-        embed = EngramEmbedding(rows, 128, layer_id=1)
+        # One hash column per rank, so TP4 takes the column-aligned split.
+        bounds = tuple(rows * c // 4 for c in range(5))
+        embed = EngramEmbedding(rows, 128, layer_id=1, column_bounds=bounds)
diff -- python/sglang/srt/layers/engram.py
@@ -192,6 +192,15 @@ def from_config(cls, config) -> Optional[EngramLayout]:
+    def column_bounds(self, hash_index: int) -> tuple[int, ...]:
+        """Prefix sums of one layer's column segments, in the hash's (n-gram
+        size, head) column order: hash column c owns rows [bounds[c], bounds[c + 1])."""
+        bounds = [0]
+        for per_ngram in self.primes[hash_index]:
+            for prime in per_ngram:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +3/-1
  - runtime: `python/sglang/srt/layers/engram.py` modified +50/-5
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44857 - [Fix] deepseek-v4.1: Keep the cached KV of folded encoder replay rows

- 链接: https://github.com/sgl-project/sglang/pull/44857
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `ef26f6ad49b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+116/-38，可读 patch 246 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +11/-9 (20 lines); hunks: -2704,6 +2704,16 @@ def _build_sparse_prefill_chunk_cache(; -2804,7 +2814,7 @@ def _build_forward_metadata(; symbols: _build_sparse_prefill_chunk_cache, _compressor_out_loc, _build_forward_metadata, _low_ratio_compress，涉及 `_build_sparse_prefill_chunk_cache, _compressor_out_loc, _build_forward_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +11/-9 (20 lines); hunks: -2704,6 +2704,16 @@ def _build_sparse_prefill_chunk_cache(; -2804,7 +2814,7 @@ def _build_forward_metadata(; symbols: _build_sparse_prefill_chunk_cache, _compressor_out_loc, _build_forward_metadata, _low_ratio_compress
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -2704,6 +2704,16 @@ def _build_sparse_prefill_chunk_cache(
+    @staticmethod
+    def _compressor_out_loc(forward_batch: ForwardBatch) -> torch.Tensor:
+        """Slot 0 for folded replay rows: their main KV, compressed groups and index
+        keys are cached, so the compressors write only the new rows."""
+        loc = forward_batch.out_cache_loc
+        keep = forward_batch.encoder_swa_compress_rows
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +11/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44850 - [Fix] deepseek-v4.1: Serve prompt-logprob requests under decoder SWA bounded replay

- 链接: https://github.com/sgl-project/sglang/pull/44850
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py` 等 6 个文件；关联提交 `a2953d7b7fe9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+376/-25，可读 patch 602 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` added +177/-0 (177 lines); hunks: -0,0 +1,177; symbols: _batch, TestWholeExtendRequests, test_no_prompt_reader_keeps_the_window_tail, test_dspark_capture_reads_the_tail_only，涉及 `_batch, TestWholeExtendRequests, test_no_prompt_reader_keeps_the_window_tail`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +83/-5 (88 lines); hunks: -42,6 +42,7; -107,7 +108,12; symbols: _tail_rows, _late_layer_whole_extend, late_layer_whole_extend, _pad_rows，涉及 `_tail_rows, _late_layer_whole_extend, late_layer_whole_extend`；`python/sglang/srt/models/deepseek_v4.py` modified +27/-11 (38 lines); hunks: -3694,26 +3694,30 @@ def hc_head(; -3758,9 +3762,9 @@ def _forward_layers_hc_pre_from_prev(; symbols: hc_head, _check_late_layer_tail_readers, _forward_layers_hc_pre_from_prev，涉及 `hc_head, _check_late_layer_tail_readers, _forward_layers_hc_pre_from_prev`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +4/-1 (5 lines); hunks: -68,6 +68,7; -2215,7 +2216,8 @@ def _build_late_layer_tail_metadata(; symbols: _build_late_layer_tail_metadata，涉及 `_build_late_layer_tail_metadata`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` added +177/-0 (177 lines); hunks: -0,0 +1,177; symbols: _batch, TestWholeExtendRequests, test_no_prompt_reader_keeps_the_window_tail, test_dspark_capture_reads_the_tail_only
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +83/-5 (88 lines); hunks: -42,6 +42,7; -107,7 +108,12; symbols: _tail_rows, _late_layer_whole_extend, late_layer_whole_extend, _pad_rows
  - `python/sglang/srt/models/deepseek_v4.py` modified +27/-11 (38 lines); hunks: -3694,26 +3694,30 @@ def hc_head(; -3758,9 +3762,9 @@ def _forward_layers_hc_pre_from_prev(; symbols: hc_head, _check_late_layer_tail_readers, _forward_layers_hc_pre_from_prev
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +4/-1 (5 lines); hunks: -68,6 +68,7; -2215,7 +2216,8 @@ def _build_late_layer_tail_metadata(; symbols: _build_late_layer_tail_metadata
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -105,7 +105,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/dee...
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -0,0 +1,177 @@
+"""Decoder SWA bounded replay: requests that read prompt rows (prompt logprobs,
+every hidden state) run their whole extend through the late layers. CPU only."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -42,6 +42,7 @@
+    late_layer_tail_lens,
@@ -107,7 +108,12 @@
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
+from sglang.srt.model_executor.forward_batch_info import (
+    CaptureHiddenMode,
+    ForwardBatch,
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3694,26 +3694,30 @@ def hc_head(
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` added +177/-0
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +83/-5; `python/sglang/srt/models/deepseek_v4.py` modified +27/-11; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +4/-1; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-0
  - docs: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42901 - [Perf] deepseek-v4.1: Skip wasted layer 20 work on earlier prompt tokens under decoder bounded replay

- 链接: https://github.com/sgl-project/sglang/pull/42901
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `05ce0e980f00`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+70/-45，可读 patch 231 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +32/-40 (72 lines); hunks: -259,7 +259,9 @@ def _maybe_precompute_flashmla_sched_meta(; -284,12 +286,12 @@ def put(name, value):; symbols: _maybe_precompute_flashmla_sched_meta, _low_ratio_source_projections, put, init_flashmla_related，涉及 `_maybe_precompute_flashmla_sched_meta, _low_ratio_source_projections, put`；`python/sglang/srt/models/deepseek_v4.py` modified +35/-5 (40 lines); hunks: -3652,16 +3652,38 @@ def __init__(; -3719,7 +3741,7 @@ def hc_head(; symbols: __init__, hc_head, _check_late_layer_tail_readers, _forward_layers_hc_pre_from_prev，涉及 `__init__, hc_head, _check_late_layer_tail_readers`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +3/-0 (3 lines); hunks: -973,6 +973,9 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +32/-40 (72 lines); hunks: -259,7 +259,9 @@ def _maybe_precompute_flashmla_sched_meta(; -284,12 +286,12 @@ def put(name, value):; symbols: _maybe_precompute_flashmla_sched_meta, _low_ratio_source_projections, put, init_flashmla_related
  - `python/sglang/srt/models/deepseek_v4.py` modified +35/-5 (40 lines); hunks: -3652,16 +3652,38 @@ def __init__(; -3719,7 +3741,7 @@ def hc_head(; symbols: __init__, hc_head, _check_late_layer_tail_readers, _forward_layers_hc_pre_from_prev
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +3/-0 (3 lines); hunks: -973,6 +973,9 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -259,7 +259,9 @@ def _maybe_precompute_flashmla_sched_meta(
-def _low_ratio_source_projections(layer, x, q_lora, positions, bufs):
+def _low_ratio_source_projections(
+    layer, x, q_lora, positions, bufs, run_compressor, run_indexer
+):
@@ -284,12 +286,12 @@ def put(name, value):
-    if layer.compressor is not None:
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3652,16 +3652,38 @@ def __init__(
-        # Decoder SWA bounded replay: layers past the last kv_source layer run over
-        # each request's last SWA_WINDOW extend tokens only.
+        # Decoder SWA bounded replay: layers from late_layer_start on run over each
+        # request's last SWA_WINDOW extend tokens only.
+        # The tail starts at the last kv_source layer, whose compressed KV is first
+        # written for every row (DeepseekV4AttnBackend.write_tail_source_kv).
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -973,6 +973,9 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +32/-40; `python/sglang/srt/models/deepseek_v4.py` modified +35/-5; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44934 - [Fix] [AMD] deepseek-v4.1: Reject attention DP with encoder SWA bounded replay on ROCm

- 链接: https://github.com/sgl-project/sglang/pull/44934
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `563cd60345e0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+62/-0，可读 patch 75 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-0 (3 lines); hunks: -285,6 +285,9 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-0 (3 lines); hunks: -285,6 +285,9 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -285,6 +285,9 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
+            # ROCm replays hits in a forward of their own, which only the hitting
+            # attention-DP ranks would enter; CUDA folds them into the extend.
+            ("DP attention on ROCm", get_platform().is_hip and attn_dp_enabled_of(cfg)),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44920 - [Perf] DSv4.1: Reduce BCG metadata memory

- 链接: https://github.com/sgl-project/sglang/pull/44920
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `e4512a5a17ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+42/-0，可读 patch 91 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +29/-0 (29 lines); hunks: -2910,6 +2910,10 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; -2919,6 +2923,8 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; symbols: init_forward_metadata_for_breakable_cuda_graph_capture, _share_bcg_low_ratio_index_buffers, _source_projection_buffers，涉及 `init_forward_metadata_for_breakable_cuda_graph_capture, _share_bcg_low_ratio_index_buffers, _source_projection_buffers`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +29/-0 (29 lines); hunks: -2910,6 +2910,10 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; -2919,6 +2923,8 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; symbols: init_forward_metadata_for_breakable_cuda_graph_capture, _share_bcg_low_ratio_index_buffers, _source_projection_buffers
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -2910,6 +2910,10 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(
+        if self.token_to_kv_pool.request_window is None and self.low_ratios == (1, 2):
+            graph_context_limit = _prefill_graph_max_seq_len()
+            if graph_context_limit is not None:
+                max_seq_len = min(max_seq_len, graph_context_limit)
@@ -2919,6 +2923,8 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(
+        if self.token_to_kv_pool.request_window is None and self.low_ratios == (1, 2):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +29/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44937 - [Doc] cookbook: Add DeepSeek V4.1 Flash 1017 variant

- 链接: https://github.com/sgl-project/sglang/pull/44937
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `3b0a154e6023`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+257/-23，可读 patch 366 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +257/-23 (280 lines); hunks: -19,22 +19,24 @@ export const config = {; -177,7 +179,7 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +257/-23 (280 lines); hunks: -19,22 +19,24 @@ export const config = {; -177,7 +179,7 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -19,22 +19,24 @@ export const config = {
-  // Hardware is the implicit first match dim; Strategy is the only other one.
-  // Declaring matchDims replaces variants / quantizations / nodesOptions
-  // wholesale, which drops three rows that each had exactly one option.
-  matchDims: [
-    {
-      id: "strategy",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +257/-23
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44930 - [Perf] deepseek-v4.1: Run encoder SWA bounded replay in the breakable prefill graph

- 链接: https://github.com/sgl-project/sglang/pull/44930
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `ff73d63121e9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+285/-49，可读 patch 644 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +39/-10 (49 lines); hunks: -698,6 +698,8 @@ def refresh_for_breakable_cuda_graph_replay_(self, other: DS...; -1476,6 +1478,9 @@ def init_forward_metadata_prefill(; symbols: refresh_for_breakable_cuda_graph_replay_, init_forward_metadata_prefill, init_forward_metadata，涉及 `refresh_for_breakable_cuda_graph_replay_, init_forward_metadata_prefill, init_forward_metadata`；`python/sglang/srt/mem_cache/dsv41_request_window.py` modified +37/-0 (37 lines); hunks: -24,6 +24,20 @@ class WindowLayout(msgspec.Struct, frozen=True):; -65,7 +79,10 @@ def window_layout(; symbols: WindowLayout, leading_rows, copy_, window_layout，涉及 `WindowLayout, leading_rows, copy_`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +14/-0 (14 lines); hunks: -39,8 +39,10; -1138,6 +1140,17 @@ def make_window_pool(size, layers):; symbols: make_window_pool，涉及 `make_window_pool`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +9/-2 (11 lines); hunks: -281,8 +281,15 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +39/-10 (49 lines); hunks: -698,6 +698,8 @@ def refresh_for_breakable_cuda_graph_replay_(self, other: DS...; -1476,6 +1478,9 @@ def init_forward_metadata_prefill(; symbols: refresh_for_breakable_cuda_graph_replay_, init_forward_metadata_prefill, init_forward_metadata
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +37/-0 (37 lines); hunks: -24,6 +24,20 @@ class WindowLayout(msgspec.Struct, frozen=True):; -65,7 +79,10 @@ def window_layout(; symbols: WindowLayout, leading_rows, copy_, window_layout
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +14/-0 (14 lines); hunks: -39,8 +39,10; -1138,6 +1140,17 @@ def make_window_pool(size, layers):; symbols: make_window_pool
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +9/-2 (11 lines); hunks: -281,8 +281,15 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -698,6 +698,8 @@ def refresh_for_breakable_cuda_graph_replay_(self, other: DSV4AttnMetadata) -> N
+        if self.request_window_layout is not None:
+            self.request_window_layout.copy_(other.request_window_layout)
@@ -1476,6 +1478,9 @@ def init_forward_metadata_prefill(
+        graph_window = (
+            use_prefill_cuda_graph and self.token_to_kv_pool.request_window is not None
+        )
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -24,6 +24,20 @@ class WindowLayout(msgspec.Struct, frozen=True):
+    def leading_rows(self, num_rows: int) -> "WindowLayout":
+        """The layout of the live queries; a prefill CUDA graph pads the rest."""
+        if num_rows == self.pos.numel():
+            return self
+        return msgspec.structs.replace(
+            self,
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -39,8 +39,10 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +39/-10; `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +37/-0; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +14/-0; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +9/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44948 - [Fix] deepseek-v4.1: Exchange late-layer DP row counts before the forward

- 链接: https://github.com/sgl-project/sglang/pull/44948
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `d20d010574a4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+166/-7，可读 patch 266 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +102/-4 (106 lines); hunks: -1,9 +1,9; -16,8 +16,19; symbols: test_tail_missing_rows_raises, TestLateLayerRowsUnderDpAttention, setUp, _dp_rank，涉及 `test_tail_missing_rows_raises, TestLateLayerRowsUnderDpAttention, setUp`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-0 (20 lines); hunks: -989,6 +989,19 @@ def late_layer_whole_extend(; -1640,6 +1653,13 @@ def can_run_prefill_cuda_graph(self, forward_batch: Forwa...; symbols: late_layer_whole_extend, late_layer_num_tokens, _pad_rows, can_run_prefill_cuda_graph，涉及 `late_layer_whole_extend, late_layer_num_tokens, _pad_rows`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +6/-0 (6 lines); hunks: -68,6 +68,7; -2176,6 +2177,11 @@ def init_forward_metadata(self, forward_batch: ForwardBat...; symbols: init_forward_metadata, late_layer_num_tokens, _init_forward_metadata_prefill_from_batch，涉及 `init_forward_metadata, late_layer_num_tokens, _init_forward_metadata_prefill_from_batch`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +102/-4 (106 lines); hunks: -1,9 +1,9; -16,8 +16,19; symbols: test_tail_missing_rows_raises, TestLateLayerRowsUnderDpAttention, setUp, _dp_rank
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-0 (20 lines); hunks: -989,6 +989,19 @@ def late_layer_whole_extend(; -1640,6 +1653,13 @@ def can_run_prefill_cuda_graph(self, forward_batch: Forwa...; symbols: late_layer_whole_extend, late_layer_num_tokens, _pad_rows, can_run_prefill_cuda_graph
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +6/-0 (6 lines); hunks: -68,6 +68,7; -2176,6 +2177,11 @@ def init_forward_metadata(self, forward_batch: ForwardBat...; symbols: init_forward_metadata, late_layer_num_tokens, _init_forward_metadata_prefill_from_batch
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -1,9 +1,9 @@
-"""Decoder SWA bounded replay: requests that read prompt rows (prompt logprobs,
-every hidden state) run their whole extend through the late layers. CPU only."""
+"""Decoder SWA bounded replay: the rows the late layers run (whole extends for
+requests that read prompt rows) and how DP ranks learn each other's. CPU only."""
-from unittest.mock import patch
+from unittest.mock import MagicMock, patch
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -989,6 +989,19 @@ def late_layer_whole_extend(
+def late_layer_num_tokens(forward_batch: ForwardBatch, *, dspark: bool) -> int:
+    """Rows a rank runs from late_layer_start on: an extend's tail rows, as
+    late_layer_tail_layout picks them, and every row otherwise."""
+    if not forward_batch.forward_mode.is_extend_without_speculative():
+        return forward_batch.input_ids.shape[0]
+    whole_extend = late_layer_whole_extend(forward_batch, dspark=dspark)
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -68,6 +68,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +102/-4
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-0; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +6/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44903 - [Doc] [AMD] dsv41: Update amd cookbook 1016

- 链接: https://github.com/sgl-project/sglang/pull/44903
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `e5dc10e73b0c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+23/-9，可读 patch 104 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +8/-4 (12 lines); hunks: -56,7 +56,7 @@ export const config = {; -356,6 +356,8 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-5 (20 lines); hunks: -39,10 +39,10 @@ docker run --gpus all \; -52,7 +52,7 @@ docker run \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +8/-4 (12 lines); hunks: -56,7 +56,7 @@ export const config = {; -356,6 +356,8 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-5 (20 lines); hunks: -39,10 +39,10 @@ docker run --gpus all \; -52,7 +52,7 @@ docker run \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -56,7 +56,7 @@ export const config = {
-    mi355x: "lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261013",
+    mi355x: "lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261016",
@@ -356,6 +356,8 @@ export const config = {
+        "SGLANG_HIP_FP4_INDEXER_ROWGROUP=1",
+        "SGLANG_HIP_DSV41_INDEX_K_PAGE8=1",
@@ -365,9 +367,9 @@ export const config = {
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -39,10 +39,10 @@ docker run --gpus all \
-**AMD GPUs (ROCm)** — AMD uses the daily-updated `lmsysorg/sglang-rocm` images. You can find the latest images on [Docker Hub](https://hub.docker.com/r/lmsysorg/sglang-rocm/tags).
+**AMD GPUs (ROCm)** — AMD uses the daily-updated `lmsysorg/sglang-rocm` images. You can find the latest images on [Docker Hub](https://hub.docker.com/r/lmsysorg/sglang-rocm/tags).
-docker pull lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261013
+docker pull lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261016
@@ -52,7 +52,7 @@ docker run \
-    lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261013 \
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +8/-4; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-5
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44952 - [Feat] deepseek-v4.1: Run encoder SWA bounded replay on PD prefill workers

- 链接: https://github.com/sgl-project/sglang/pull/44952
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `df966f234504`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+104/-19，可读 patch 245 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +17/-9 (26 lines); hunks: -130,9 +130,12 @@ def uses_draft_swa_ring() -> bool:; -1169,7 +1172,7 @@ def make_window_pool(size, layers):; symbols: uses_draft_swa_ring, get_draft_swa_ring_size, get_swa_ring_size, make_window_pool，涉及 `uses_draft_swa_ring, get_draft_swa_ring_size, get_swa_ring_size`；`python/sglang/srt/mem_cache/dsv41_request_window.py` modified +12/-2 (14 lines); hunks: -213,6 +213,16 @@ def _ensure_workspace(self, rows: int) -> None:; -237,7 +247,7 @@ def activate(self, layout):; symbols: _ensure_workspace, row_loc, page_indices, reset，涉及 `_ensure_workspace, row_loc, page_indices`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +7/-1 (8 lines); hunks: -297,7 +297,13 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +17/-9 (26 lines); hunks: -130,9 +130,12 @@ def uses_draft_swa_ring() -> bool:; -1169,7 +1172,7 @@ def make_window_pool(size, layers):; symbols: uses_draft_swa_ring, get_draft_swa_ring_size, get_swa_ring_size, make_window_pool
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +12/-2 (14 lines); hunks: -213,6 +213,16 @@ def _ensure_workspace(self, rows: int) -> None:; -237,7 +247,7 @@ def activate(self, layout):; symbols: _ensure_workspace, row_loc, page_indices, reset
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +7/-1 (8 lines); hunks: -297,7 +297,13 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -130,9 +130,12 @@ def uses_draft_swa_ring() -> bool:
-def get_draft_swa_ring_size(sliding_window: int, max_draft_tokens: int) -> int:
-    # A draft block and a verify commit write past the committed window.
-    return sliding_window + max_draft_tokens
+def get_draft_swa_ring_size(
+    sliding_window: int, max_draft_tokens: int, page_size: int
+) -> int:
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -213,6 +213,16 @@ def _ensure_workspace(self, rows: int) -> None:
+    def row_loc(self, slots, positions):
+        return slots * self.capacity + positions % self.capacity
+    def page_indices(self, slot: int, start: int, end: int):
+        assert start % self.page_size == 0, (start, self.page_size)
+        positions = torch.arange(start, end, self.page_size)
+        # capacity is whole pages, so a page's rows keep a paged pool's offsets
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -297,7 +297,13 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +17/-9; `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +12/-2; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +7/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44963 - [Perf] DSv4.1: Bound encoder BCG metadata memory

- 链接: https://github.com/sgl-project/sglang/pull/44963
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `3a6e1fcf7758`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-3，可读 patch 27 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-3 (6 lines); hunks: -2951,7 +2951,7 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; -2965,7 +2965,7 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; symbols: init_forward_metadata_for_breakable_cuda_graph_capture, prepare_forward_metadata_for_breakable_cuda_graph_replay，涉及 `init_forward_metadata_for_breakable_cuda_graph_capture, prepare_forward_metadata_for_breakable_cuda_graph_replay`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-3 (6 lines); hunks: -2951,7 +2951,7 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; -2965,7 +2965,7 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; symbols: init_forward_metadata_for_breakable_cuda_graph_capture, prepare_forward_metadata_for_breakable_cuda_graph_replay
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -2951,7 +2951,7 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(
-        if self.token_to_kv_pool.request_window is None and self.low_ratios == (1, 2):
+        if self.low_ratios == (1, 2):
@@ -2965,7 +2965,7 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(
-        if self.token_to_kv_pool.request_window is None and self.low_ratios == (1, 2):
+        if self.low_ratios == (1, 2):
@@ -3041,7 +3041,7 @@ def prepare_forward_metadata_for_breakable_cuda_graph_replay(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45035 - [Perf] deepseek-v4.1: Default decoder SWA bounded replay on for both PD roles on CUDA

- 链接: https://github.com/sgl-project/sglang/pull/45035
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `0f4aedfecc3e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-2，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-1 (3 lines); hunks: -425,7 +425,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -105,7 +105,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/dee...。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-1 (3 lines); hunks: -425,7 +425,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -105,7 +105,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/dee...
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -425,7 +425,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-        and cfg.disaggregation_mode == "null"
+        # Both PD roles run it on CUDA; PD on ROCm has not been run with it.
+        and (cfg.disaggregation_mode == "null" or get_platform().is_cuda)
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -105,7 +105,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx";
-**SWA bounded replay.** Decoder SWA bounded replay runs the early layers over the whole extend and the late layers over only each request’s last 128 tokens, sharing late-layer KV
+**SWA bounded replay.** Decoder SWA bounded replay runs the early layers over the whole extend and the late layers over only each request’s last 128 tokens, sharing late-layer KV
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-1
  - docs: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45037 - [Fix] deepseek-v4.1: Start the PD decode draft SWA window at the prefill draft valid-from

- 链接: https://github.com/sgl-project/sglang/pull/45037
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；关联提交 `fe89a7c89012`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+185/-49，可读 patch 486 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-1 (3 lines); hunks: -4567,7 +4567,7 @@ def get_dspark_swa_page_indices(; -4578,6 +4578,7 @@ def get_dspark_swa_page_indices(; symbols: get_dspark_swa_page_indices，涉及 `get_dspark_swa_page_indices`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +42/-9 (51 lines); hunks: -123,6 +123,16 @@ def get_compress_state_write_pad(compress_ratio: int, ring_...; -1114,8 +1124,10 @@ def __init__(; symbols: get_compress_state_write_pad, is_dspark_spec, uses_draft_swa_ring, __init__，涉及 `get_compress_state_write_pad, is_dspark_spec, uses_draft_swa_ring`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-1 (3 lines); hunks: -4567,7 +4567,7 @@ def get_dspark_swa_page_indices(; -4578,6 +4578,7 @@ def get_dspark_swa_page_indices(; symbols: get_dspark_swa_page_indices
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +42/-9 (51 lines); hunks: -123,6 +123,16 @@ def get_compress_state_write_pad(compress_ratio: int, ring_...; -1114,8 +1124,10 @@ def __init__(; symbols: get_compress_state_write_pad, is_dspark_spec, uses_draft_swa_ring, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -4567,7 +4567,7 @@ def get_dspark_swa_page_indices(
-                valid_from=pool.swa_req_ring_valid_from,
+                valid_from=pool.swa_valid_from,
@@ -4578,6 +4578,7 @@ def get_dspark_swa_page_indices(
+            valid_from=pool.swa_valid_from,
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -123,6 +123,16 @@ def get_compress_state_write_pad(compress_ratio: int, ring_size: int) -> int:
+def is_dspark_spec() -> bool:
+    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
+    spec_algorithm = get_spec().speculative_algorithm
+    return (
+        spec_algorithm is not None
+        and SpeculativeAlgorithm.from_string(spec_algorithm).is_dspark()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-1; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +42/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45051 - [Fix] deepseek-v4.1: Reject encoder replay on a chunk too small for a hit or on other models

- 链接: https://github.com/sgl-project/sglang/pull/45051
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `59fec011ddde`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+26/-2，可读 patch 63 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-2 (8 lines); hunks: -238,15 +238,19 @@ def validate_deepseek_v41_encoder_replay_budget(server_arg...; symbols: validate_deepseek_v41_encoder_replay_budget，涉及 `validate_deepseek_v41_encoder_replay_budget`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-2 (8 lines); hunks: -238,15 +238,19 @@ def validate_deepseek_v41_encoder_replay_budget(server_arg...; symbols: validate_deepseek_v41_encoder_replay_budget
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -238,15 +238,19 @@ def validate_deepseek_v41_encoder_replay_budget(server_args: ServerArgs) -> None
+    # A hit's first chunk also runs up to 128 replay rows and floors its extend to
+    # whole pages, so a smaller chunk leaves the hit no page and it never admits.
+    min_chunk = 128 + (cfg.page_size or 1)
-        or cfg.chunked_prefill_size < 128
+        or cfg.chunked_prefill_size < min_chunk
-            "128 chunked prefill tokens per attention DP rank"
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44690 - [Refactor] kernels/diffusion/tests: Prune dead code and fix tests that never ran

- 链接: https://github.com/sgl-project/sglang/pull/44690
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/c128_online_v2.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh`, `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh`, `python/sglang/test/kernels/deepseek_v4/common.py`, `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` 等 6 个文件；关联提交 `329072d99a7e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 414 个文件，+3701/-26357，可读 patch 39414 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/test/kernels/deepseek_v4/k_cache_reference.py` added +263/-0 (263 lines); hunks: -0,0 +1,263; symbols: _quant_k_cache_fused_kernel, quant_to_nope_fp8_rope_bf16_pack_triton, set_k_and_s_torch, dequantize_k_cache_paged_ref，涉及 `_quant_k_cache_fused_kernel, quant_to_nope_fp8_rope_bf16_pack_triton, set_k_and_s_torch`；`python/sglang/test/kernels/deepseek_v4/common.py` modified +58/-0 (58 lines); hunks: -8,6 +8,7; -197,3 +198,60 @@ def to_seq_extend(; symbols: to_seq_extend, run_compress_prefill, run_compress_decode, ceil_ue8m0_exp_ref，涉及 `to_seq_extend, run_compress_prefill, run_compress_decode`；`python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` modified +57/-1 (58 lines); hunks: -1,9 +1,11; -89,3 +91,57 @@ def dequantize_k_cache_v41_fp4(pages: torch.Tensor, page_size...; symbols: dequantize_k_cache_v41_fp4, ceil_pow2_scale, quantize_k_cache_v41, dequantize_k_cache_v41，涉及 `dequantize_k_cache_v41_fp4, ceil_pow2_scale, quantize_k_cache_v41`；`python/sglang/kernels/jit/csrc/deepseek_v4/c128_online_v2.cuh` modified +2/-2 (4 lines); hunks: -233,8 +233,8 @@ constexpr float kPadScore = -FLT_MAX;。
- 代码 diff 细节:
  - `python/sglang/test/kernels/deepseek_v4/k_cache_reference.py` added +263/-0 (263 lines); hunks: -0,0 +1,263; symbols: _quant_k_cache_fused_kernel, quant_to_nope_fp8_rope_bf16_pack_triton, set_k_and_s_torch, dequantize_k_cache_paged_ref
  - `python/sglang/test/kernels/deepseek_v4/common.py` modified +58/-0 (58 lines); hunks: -8,6 +8,7; -197,3 +198,60 @@ def to_seq_extend(; symbols: to_seq_extend, run_compress_prefill, run_compress_decode, ceil_ue8m0_exp_ref
  - `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` modified +57/-1 (58 lines); hunks: -1,9 +1,11; -89,3 +91,57 @@ def dequantize_k_cache_v41_fp4(pages: torch.Tensor, page_size...; symbols: dequantize_k_cache_v41_fp4, ceil_pow2_scale, quantize_k_cache_v41, dequantize_k_cache_v41
  - `python/sglang/kernels/jit/csrc/deepseek_v4/c128_online_v2.cuh` modified +2/-2 (4 lines); hunks: -233,8 +233,8 @@ constexpr float kPadScore = -FLT_MAX;
  - `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh` modified +1/-1 (2 lines); hunks: -43,7 +43,7 @@ struct MegaMoEPreDispatchParams {
- 关键代码摘录:

```diff
diff -- python/sglang/test/kernels/deepseek_v4/k_cache_reference.py
@@ -0,0 +1,263 @@
+"""References for the DeepSeek-V4 FP8 K cache (V4 layout): quantize, store, dequantize."""
+import torch
+import triton
+import triton.language as tl
+from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
+    DIM_NOPE,
diff -- python/sglang/test/kernels/deepseek_v4/common.py
@@ -8,6 +8,7 @@
+    compress_forward,
@@ -197,3 +198,60 @@ def to_seq_extend(
+def run_compress_prefill(
+    ctx: LegacyContext | PagedContext,
+    pool: torch.Tensor,
+    kv_score_input: torch.Tensor,
diff -- python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py
@@ -1,9 +1,11 @@
```

- 提取文件（未人工审阅）:
  - tests: `python/sglang/test/kernels/deepseek_v4/k_cache_reference.py` added +263/-0; `python/sglang/test/kernels/deepseek_v4/common.py` modified +58/-0; `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` modified +57/-1
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/c128_online_v2.cuh` modified +2/-2; `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh` modified +1/-1; `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `python/sglang/test/kernels/deepseek_v4/k_cache_reference.py`, `python/sglang/test/kernels/deepseek_v4/common.py`, `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45048 - [Fix] DSv4.1: Support CUDA image requests with encoder bounded replay

- 链接: https://github.com/sgl-project/sglang/pull/45048
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`；关联提交 `df078cc72971`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+107/-5，可读 patch 183 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` added +25/-0 (25 lines); hunks: -0,0 +1,25; symbols: TestDSV41FlashEncoderBoundedBCG，涉及 `TestDSV41FlashEncoderBoundedBCG`；`python/sglang/srt/managers/tokenizer_manager.py` modified +7/-2 (9 lines); hunks: -160,6 +160,7; -1324,18 +1325,22 @@ def _validate_one_request(; symbols: _validate_one_request，涉及 `_validate_one_request`；`python/sglang/srt/managers/schedule_batch.py` modified +15/-3 (18 lines); hunks: -6,6 +6,7; -2854,13 +2855,24 @@ def prepare_for_extend(self):; symbols: prepare_for_extend，涉及 `prepare_for_extend`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` added +25/-0 (25 lines); hunks: -0,0 +1,25; symbols: TestDSV41FlashEncoderBoundedBCG
  - `python/sglang/srt/managers/tokenizer_manager.py` modified +7/-2 (9 lines); hunks: -160,6 +160,7; -1324,18 +1325,22 @@ def _validate_one_request(; symbols: _validate_one_request
  - `python/sglang/srt/managers/schedule_batch.py` modified +15/-3 (18 lines); hunks: -6,6 +6,7; -2854,13 +2855,24 @@ def prepare_for_extend(self):; symbols: prepare_for_extend
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py
@@ -0,0 +1,25 @@
+"""DeepSeek-V4.1-Flash + DSPARK accuracy on GB300 with encoder bounded replay.
+Run GSM8K and MMMU-Pro with TP4 + EP4, encoder SWA bounded replay, and
+breakable prefill graphs using the shared accuracy recipe.
+"""
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
diff -- python/sglang/srt/managers/tokenizer_manager.py
@@ -160,6 +160,7 @@
+    get_platform,
@@ -1324,18 +1325,22 @@ def _validate_one_request(
+            if obj.image_data is not None and not get_platform().is_cuda:
+                raise ValueError(
+                    "encoder SWA replay supports image requests only on CUDA"
+                )
diff -- python/sglang/srt/managers/schedule_batch.py
@@ -6,6 +6,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` added +25/-0
  - runtime: `python/sglang/srt/managers/tokenizer_manager.py` modified +7/-2; `python/sglang/srt/managers/schedule_batch.py` modified +15/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45075 - [Perf] deepseek-v4.1: Default PD to MegaAttention, with the KV layout in the PD handshake

- 链接: https://github.com/sgl-project/sglang/pull/45075
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；关联提交 `82c9a8b03729`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+62/-8，可读 patch 247 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-8 (11 lines); hunks: -36,7 +36,6 @@ def _default_dsv4_attention_backend(server_args: ServerArgs) -...; -101,15 +100,11 @@ def apply_deepseek_v4_defaults(server_args: ServerArgs, mo...; symbols: _default_dsv4_attention_backend, apply_deepseek_v4_defaults，涉及 `_default_dsv4_attention_backend, apply_deepseek_v4_defaults`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +10/-0 (10 lines); hunks: -1689,6 +1689,16 @@ def compressed_kv_layout(self, compress_ratio: int) -> KV...; symbols: compressed_kv_layout, pd_kv_layout, _make_indexer_pool，涉及 `compressed_kv_layout, pd_kv_layout, _make_indexer_pool`；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +2/-0 (2 lines); hunks: -202,6 +202,8 @@ What to expect:。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-8 (11 lines); hunks: -36,7 +36,6 @@ def _default_dsv4_attention_backend(server_args: ServerArgs) -...; -101,15 +100,11 @@ def apply_deepseek_v4_defaults(server_args: ServerArgs, mo...; symbols: _default_dsv4_attention_backend, apply_deepseek_v4_defaults
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +10/-0 (10 lines); hunks: -1689,6 +1689,16 @@ def compressed_kv_layout(self, compress_ratio: int) -> KV...; symbols: compressed_kv_layout, pd_kv_layout, _make_indexer_pool
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +2/-0 (2 lines); hunks: -202,6 +202,8 @@ What to expect:
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -36,7 +36,6 @@ def _default_dsv4_attention_backend(server_args: ServerArgs) -> str:
-        or cfg.disaggregation_mode != "null"
@@ -101,15 +100,11 @@ def apply_deepseek_v4_defaults(server_args: ServerArgs, model_arch: str) -> None
-        # The trtllm backend stores KV in a 512-byte uniform-FP8 layout while
-        # FlashMLA uses the 584-byte packed layout; the PD handshake only
-        # compares kv_cache_dtype, so mismatched prefill/decode backends would
-        # pass the check and transfer garbage. Reject until the handshake
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -1689,6 +1689,16 @@ def compressed_kv_layout(self, compress_ratio: int) -> KVLayout:
+    def pd_kv_layout(self) -> str:
+        """The main and compressed KV layouts, which PD peers must share."""
+        if self.uniform_fp8:
+            return KVLayout.UNIFORM_FP8.value
+        compressed = [
+            f"c{ratio}:{self.compressed_kv_layout(ratio).value}"
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -202,6 +202,8 @@ What to expect:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-8; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +10/-0
  - docs: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45059 - [Perf] deepseek-v4.1: Run decoder replay tail layers from CUDA graphs on eager prefill steps

- 链接: https://github.com/sgl-project/sglang/pull/45059
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`；关联提交 `a3330237db9d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+525/-2，可读 patch 600 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_replay_tail.py` added +258/-0 (258 lines); hunks: -0,0 +1,258; symbols: in_replay_tail_graph, _replay_tail_scope, _tail_kv_store, _flatten_state，涉及 `in_replay_tail_graph, _replay_tail_scope, _tail_kv_store`；`python/sglang/srt/models/deepseek_v4.py` modified +36/-1 (37 lines); hunks: -172,6 +172,11; -2305,6 +2310,10 @@ def _forward_prepare(; symbols: _forward_prepare, DeepseekV4PlatformDecoderLayer, DeepseekV4Model, __init__，涉及 `_forward_prepare, DeepseekV4PlatformDecoderLayer, DeepseekV4Model`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1 (8 lines); hunks: -3314,8 +3314,14 @@ def _low_ratio_in_prefill_graph(self) -> bool:; symbols: _low_ratio_in_prefill_graph, _low_ratio_compress_decode，涉及 `_low_ratio_in_prefill_graph, _low_ratio_compress_decode`；`test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +1/-0 (1 lines); hunks: -89,6 +89,7 @@ def __call__(self, residual, *args, **kwargs):; symbols: __call__，涉及 `__call__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_replay_tail.py` added +258/-0 (258 lines); hunks: -0,0 +1,258; symbols: in_replay_tail_graph, _replay_tail_scope, _tail_kv_store, _flatten_state
  - `python/sglang/srt/models/deepseek_v4.py` modified +36/-1 (37 lines); hunks: -172,6 +172,11; -2305,6 +2310,10 @@ def _forward_prepare(; symbols: _forward_prepare, DeepseekV4PlatformDecoderLayer, DeepseekV4Model, __init__
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1 (8 lines); hunks: -3314,8 +3314,14 @@ def _low_ratio_in_prefill_graph(self) -> bool:; symbols: _low_ratio_in_prefill_graph, _low_ratio_compress_decode
  - `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +1/-0 (1 lines); hunks: -89,6 +89,7 @@ def __call__(self, residual, *args, **kwargs):; symbols: __call__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_replay_tail.py
@@ -0,0 +1,258 @@
+"""DeepSeek-V4.1's decoder-replay tail layers (``late_layer_start`` on), replayed
+from `RowBucketGraphRunner` graphs on eager prefill steps. The SWA KV store, the
+attention and the low-ratio sources stay eager breaks of those graphs.
+"""
+from __future__ import annotations
+from contextlib import contextmanager, nullcontext
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -172,6 +172,11 @@
+from sglang.srt.models.deepseek_v4_replay_tail import (
+    DecoderReplayTail,
+    bcg_tail_kv_store,
+    in_replay_tail_graph,
+)
@@ -2305,6 +2310,10 @@ def _forward_prepare(
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -3314,8 +3314,14 @@ def _low_ratio_in_prefill_graph(self) -> bool:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_replay_tail.py` added +258/-0; `python/sglang/srt/models/deepseek_v4.py` modified +36/-1; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1
  - tests: `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43733 - [Perf] deepseek-v4.1: Replay the breakable prefill CUDA graph at any context length

- 链接: https://github.com/sgl-project/sglang/pull/43733
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `8111841103ca`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+389/-92，可读 patch 815 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +174/-52 (226 lines); hunks: -90,6 +90,9; -114,6 +117,14; symbols: _maybe_precompute_flashmla_sched_meta, _low_ratio_source_projections, put, _bcg_low_ratio_source_projections，涉及 `_maybe_precompute_flashmla_sched_meta, _low_ratio_source_projections, put`；`test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +61/-0 (61 lines); hunks: -14,8 +14,10; -271,5 +273,64 @@ def idle_peer(out, local, group):; symbols: idle_peer, _prefill_graph_replay, build_full, build_tail，涉及 `idle_peer, _prefill_graph_replay, build_full`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +9/-4 (13 lines); hunks: -66,7 +66,6; -888,6 +887,13 @@ class DeepseekV4HipRadixBackend(; symbols: DeepseekV4HipRadixBackend, _prefill_metadata_for_batch, _graph_metadata_max_seq_len, init_forward_metadata_for_breakable_cuda_graph_capture，涉及 `DeepseekV4HipRadixBackend, _prefill_metadata_for_batch, _graph_metadata_max_seq_len`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +1/-25 (26 lines); hunks: -16,7 +16,7; -365,30 +365,6 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +174/-52 (226 lines); hunks: -90,6 +90,9; -114,6 +117,14; symbols: _maybe_precompute_flashmla_sched_meta, _low_ratio_source_projections, put, _bcg_low_ratio_source_projections
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +61/-0 (61 lines); hunks: -14,8 +14,10; -271,5 +273,64 @@ def idle_peer(out, local, group):; symbols: idle_peer, _prefill_graph_replay, build_full, build_tail
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +9/-4 (13 lines); hunks: -66,7 +66,6; -888,6 +887,13 @@ class DeepseekV4HipRadixBackend(; symbols: DeepseekV4HipRadixBackend, _prefill_metadata_for_batch, _graph_metadata_max_seq_len, init_forward_metadata_for_breakable_cuda_graph_capture
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +1/-25 (26 lines); hunks: -16,7 +16,7; -365,30 +365,6 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
  - `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +4/-0 (4 lines); hunks: -684,6 +684,9 @@ def test_backend_replay_keeps_captured_metadata_active(self):; -695,6 +698,7 @@ def test_backend_replay_keeps_captured_metadata_active(self):; symbols: test_backend_replay_keeps_captured_metadata_active
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -90,6 +90,9 @@
+from sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table import (
+    SparseTableBackend,
+)
@@ -114,6 +117,14 @@
+from sglang.srt.model_executor.forward_context import get_attn_backend
+from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -14,8 +14,10 @@
+    DSV4Metadata,
+from sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table import SparseTableBackend
@@ -271,5 +273,64 @@ def idle_peer(out, local, group):
+def _prefill_graph_replay(*, any_context, seq_len):
+    """The backend's default replayed-context limit and the widths a replay gives
+    the full-row and tail metadata, for one request of ``seq_len`` tokens."""
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -66,7 +66,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +174/-52; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +9/-4; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +1/-25
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +61/-0; `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45107 - [Perf] deepseek-v4.1: Run decoder replay tail graphs in prefill-graph steps and under DP attention

- 链接: https://github.com/sgl-project/sglang/pull/45107
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py`；关联提交 `f1a2ee763d57`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+564/-48，可读 patch 822 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +458/-20 (478 lines); hunks: -1,30 +1,43; -35,8 +48,12; symbols: _replay_tail_scope, scattered_dp_counts, _tail_kv_store, __init__，涉及 `_replay_tail_scope, scattered_dp_counts, _tail_kv_store`；`python/sglang/srt/models/deepseek_v4.py` modified +62/-8 (70 lines); hunks: -825,7 +825,17 @@ def deepseek_v4_low_ratio_sources(layer, x, q_lora, positio...; -3846,13 +3856,15 @@ def _forward_layers_hc_pre_from_prev(; symbols: deepseek_v4_low_ratio_sources, _low_ratio_sources_capture_stub, deepseek_v4_engram_hash_ids, _forward_layers_hc_pre_from_prev，涉及 `deepseek_v4_low_ratio_sources, _low_ratio_sources_capture_stub, deepseek_v4_engram_hash_ids`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0 (3 lines); hunks: -1279,6 +1279,8 @@ def __init__(; -3081,6 +3083,7 @@ def prepare_forward_metadata_for_breakable_cuda_graph_replay(; symbols: __init__, prepare_forward_metadata_for_breakable_cuda_graph_replay，涉及 `__init__, prepare_forward_metadata_for_breakable_cuda_graph_replay`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +458/-20 (478 lines); hunks: -1,30 +1,43; -35,8 +48,12; symbols: _replay_tail_scope, scattered_dp_counts, _tail_kv_store, __init__
  - `python/sglang/srt/models/deepseek_v4.py` modified +62/-8 (70 lines); hunks: -825,7 +825,17 @@ def deepseek_v4_low_ratio_sources(layer, x, q_lora, positio...; -3846,13 +3856,15 @@ def _forward_layers_hc_pre_from_prev(; symbols: deepseek_v4_low_ratio_sources, _low_ratio_sources_capture_stub, deepseek_v4_engram_hash_ids, _forward_layers_hc_pre_from_prev
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0 (3 lines); hunks: -1279,6 +1279,8 @@ def __init__(; -3081,6 +3083,7 @@ def prepare_forward_metadata_for_breakable_cuda_graph_replay(; symbols: __init__, prepare_forward_metadata_for_breakable_cuda_graph_replay
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_replay_tail.py
@@ -1,30 +1,43 @@
-"""DeepSeek-V4.1's decoder-replay tail layers (``late_layer_start`` on), replayed
-from `RowBucketGraphRunner` graphs on eager prefill steps. The SWA KV store, the
-attention and the low-ratio sources stay eager breaks of those graphs.
+"""DeepSeek-V4.1's decoder-replay tail layers, run from row-bucket graphs.
+Eager prefill steps replay them directly. A prefill-graph shape of at least
+``SGLANG_DSV4_DECODER_TAIL_GRAPH_MIN_PREFILL_TOKENS`` tokens replays them from one
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -825,7 +825,17 @@ def deepseek_v4_low_ratio_sources(layer, x, q_lora, positions) -> None:
-bcg_deepseek_v4_low_ratio_sources = eager_on_graph(True)(deepseek_v4_low_ratio_sources)
+def _low_ratio_sources_capture_stub(layer, x, q_lora, positions) -> None:
+    # A decoder tail graph's capture pass hands the break activations its
+    # segments never computed; the indexer would select candidate blocks from
+    # them and index pages past the live context. Its replay runs the body.
+    if not in_replay_tail_graph():
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1279,6 +1279,8 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +458/-20; `python/sglang/srt/models/deepseek_v4.py` modified +62/-8; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45223 - [Perf] deepseek-v4.1: Check request-window SWA history without per-layer host syncs

- 链接: https://github.com/sgl-project/sglang/pull/45223
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `8b1d1e0d74d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+13/-7，可读 patch 34 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +13/-7 (20 lines); hunks: -9,6 +9,13; -271,13 +278,12 @@ def buffer(self, layer):; symbols: WindowLayout, buffer，涉及 `WindowLayout, buffer`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +13/-7 (20 lines); hunks: -9,6 +9,13; -271,13 +278,12 @@ def buffer(self, layer):; symbols: WindowLayout, buffer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -9,6 +9,13 @@
+from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue, expect
+# A window row the replay expects but no longer holds; that request's attention
+# would read the wrong rows.
+_SWA_HISTORY_PRESENT = Invariant(
+    "dsv41.swa_history_present", Bucket.FATAL_CONTAINABLE, IsTrue()
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +13/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/dsv41_request_window.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45247 - [Perf] deepseek-v4.1: Reset request-window tags without a host sync

- 链接: https://github.com/sgl-project/sglang/pull/45247
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `1238edd954b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-1，可读 patch 10 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +2/-1 (3 lines); hunks: -234,7 +234,8 @@ def reset(self, slots):; symbols: reset, activate，涉及 `reset, activate`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +2/-1 (3 lines); hunks: -234,7 +234,8 @@ def reset(self, slots):; symbols: reset, activate
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -234,7 +234,8 @@ def reset(self, slots):
-        self.tags[:, loc.flatten()] = -1
+        # index_fill_ stays on the device; a scalar index_put waits for the stream.
+        self.tags.index_fill_(1, loc.flatten(), -1)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/dsv41_request_window.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45112 - [Refactor] kernels: Regroup operators by computation and dissolve ops/muse_spark

- 链接: https://github.com/sgl-project/sglang/pull/45112
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/fp4_utils.cuh`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` 等 24 个文件；关联提交 `693d33330647`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 430 个文件，+9232/-8443，可读 patch 22890 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +22/-19 (41 lines); hunks: -19,15 +19,20; -36,14 +41,6; symbols: _forward_prefill_sparse, _prepare_q8kv8_q_and_sink, _forward_prefill_sparse_q8kv8, make_core_attn_metadata，涉及 `_forward_prefill_sparse, _prepare_q8kv8_q_and_sink, _forward_prefill_sparse_q8kv8`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +22/-19 (41 lines); hunks: -28,6 +28,10; -44,7 +48,9; symbols: __init__, init_forward_metadata_prefill, _uses_dspark_draft_window, init_forward_metadata_for_breakable_cuda_graph_capture，涉及 `__init__, init_forward_metadata_prefill, _uses_dspark_draft_window`；`python/sglang/srt/models/deepseek_v4.py` modified +13/-11 (24 lines); hunks: -29,7 +29,6; -39,6 +38,9; symbols: __init__, _normalize_q_lora, _forward_prepare, forward，涉及 `__init__, _normalize_q_lora, _forward_prepare`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +5/-5 (10 lines); hunks: -11,14 +11,14; -931,9 +931,9 @@ def _forward_impl(self, input_ids, positions, forward_batch,...; symbols: _forward_impl, collapse_hc_head，涉及 `_forward_impl, collapse_hc_head`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +22/-19 (41 lines); hunks: -19,15 +19,20; -36,14 +41,6; symbols: _forward_prefill_sparse, _prepare_q8kv8_q_and_sink, _forward_prefill_sparse_q8kv8, make_core_attn_metadata
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +22/-19 (41 lines); hunks: -28,6 +28,10; -44,7 +48,9; symbols: __init__, init_forward_metadata_prefill, _uses_dspark_draft_window, init_forward_metadata_for_breakable_cuda_graph_capture
  - `python/sglang/srt/models/deepseek_v4.py` modified +13/-11 (24 lines); hunks: -29,7 +29,6; -39,6 +38,9; symbols: __init__, _normalize_q_lora, _forward_prepare, forward
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +5/-5 (10 lines); hunks: -11,14 +11,14; -931,9 +931,9 @@ def _forward_impl(self, input_ids, positions, forward_batch,...; symbols: _forward_impl, collapse_hc_head
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +4/-4 (8 lines); hunks: -11,13 +11,13
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -19,15 +19,20 @@
+from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
+    BuildCausalSwaPageIndices,
+    BuildPageTablePositions,
+    ExpandPrefillCausally,
+    late_layer_tail_layout,
+    late_layer_tail_lens,
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -28,6 +28,10 @@
+from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
+    BuildCausalSwaPageIndices,
+    late_layer_tail_layout,
+)
@@ -44,7 +48,9 @@
-from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -29,7 +29,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +22/-19; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +22/-19; `python/sglang/srt/models/deepseek_v4.py` modified +13/-11; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +5/-5; `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +4/-4; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` modified +3/-3
  - tests: `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py` modified +3/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_unified_fp8_q_pair.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45276 - [Perf] deepseek-v4.1: Skip the request-window history check when invariant checks are off

- 链接: https://github.com/sgl-project/sglang/pull/45276
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `ce329c85fa97`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-2，可读 patch 21 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +4/-2 (6 lines); hunks: -8,8 +8,9; -278,7 +279,8 @@ def buffer(self, layer):; symbols: buffer，涉及 `buffer`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +4/-2 (6 lines); hunks: -8,8 +8,9; -278,7 +279,8 @@ def buffer(self, layer):; symbols: buffer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -8,8 +8,9 @@
+from sglang.srt.environ import InvariantCheckLevel
-from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue, expect
+from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue, expect, resolve_level
@@ -278,7 +279,8 @@ def buffer(self, layer):
-            if not in_capture:
+            # Signal-only: skip building the predicate when detection is off.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/dsv41_request_window.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45275 - [Perf] deepseek-v4.1: Drop host syncs from encoder-replay folding and tail metadata

- 链接: https://github.com/sgl-project/sglang/pull/45275
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `5e630fa57126`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+29/-11，可读 patch 123 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-1 (3 lines); hunks: -1836,7 +1836,7 @@ def _build_late_layer_tail_metadata(; -1876,6 +1876,7 @@ def _build_late_layer_tail_metadata(; symbols: _build_late_layer_tail_metadata，涉及 `_build_late_layer_tail_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-1 (3 lines); hunks: -1836,7 +1836,7 @@ def _build_late_layer_tail_metadata(; -1876,6 +1876,7 @@ def _build_late_layer_tail_metadata(; symbols: _build_late_layer_tail_metadata
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1836,7 +1836,7 @@ def _build_late_layer_tail_metadata(
-        tail_lens = torch.tensor(tail_lens_cpu, dtype=torch.int32, device=device)
+        tail_lens = async_h2d(tail_lens_cpu, dtype=torch.int32, device=device)
@@ -1876,6 +1876,7 @@ def _build_late_layer_tail_metadata(
+                output_size=sum(tail_lens_cpu),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43838 - [Perf] DeepSeek-V4.1: Run the small-batch decode fusions at TP2

- 链接: https://github.com/sgl-project/sglang/pull/43838
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `72d886efb8e8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+136/-83，可读 patch 579 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +9/-5 (14 lines); hunks: -32,7 +32,10; -1348,7 +1351,7 @@ def __init__(; symbols: __init__, hc_post, _can_fuse_ffn_mhc, _can_fuse_attn_mhc，涉及 `__init__, hc_post, _can_fuse_ffn_mhc`；`python/sglang/srt/models/deepseek_v4_mhc.py` modified +8/-0 (8 lines); hunks: -45,6 +45,14; symbols: fused_mhc_tp_ok，涉及 `fused_mhc_tp_ok`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1 (2 lines); hunks: -3989,7 +3989,7 @@ def match_num_queries(x, value):; symbols: match_num_queries，涉及 `match_num_queries`；`python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh` modified +39/-32 (71 lines); hunks: -3,12 +3,12; -251,17 +251,19 @@ namespace sglang::wo_a_fused {。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +9/-5 (14 lines); hunks: -32,7 +32,10; -1348,7 +1351,7 @@ def __init__(; symbols: __init__, hc_post, _can_fuse_ffn_mhc, _can_fuse_attn_mhc
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +8/-0 (8 lines); hunks: -45,6 +45,14; symbols: fused_mhc_tp_ok
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1 (2 lines); hunks: -3989,7 +3989,7 @@ def match_num_queries(x, value):; symbols: match_num_queries
  - `python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh` modified +39/-32 (71 lines); hunks: -3,12 +3,12; -251,17 +251,19 @@ namespace sglang::wo_a_fused {
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -32,7 +32,10 @@
-from sglang.kernels.ops.attention.dsv4.wo_a import fused_rope_wo_a_bf16
+from sglang.kernels.ops.attention.dsv4.wo_a import (
+    can_use_fused_wo_a,
+    fused_rope_wo_a_bf16,
+)
@@ -1348,7 +1351,7 @@ def __init__(
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -45,6 +45,14 @@
+# The fused all-reduce epilogues have world-size-templated kernels for TP2 and TP4.
+_FUSED_MHC_TP_SIZES = (2, 4)
+def fused_mhc_tp_ok(tp_size: int) -> bool:
+    return tp_size in _FUSED_MHC_TP_SIZES
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -3989,7 +3989,7 @@ def match_num_queries(x, value):
-                    q[..., :16, :],
+                    q[..., : layer.tp_q_head_num, :],
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +9/-5; `python/sglang/srt/models/deepseek_v4_mhc.py` modified +8/-0; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1; `python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh` modified +39/-32
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45251 - [Perf] deepseek-v4.1: Score a request's verify rows as one request in the full-scan indexer

- 链接: https://github.com/sgl-project/sglang/pull/45251
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `476fe86a1253`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+121/-19，可读 patch 279 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +13/-2 (15 lines); hunks: -1415,6 +1415,7 @@ def init_forward_metadata_indexer(; -1452,6 +1453,7 @@ def init_forward_metadata_indexer(; symbols: init_forward_metadata_indexer, init_forward_metadata_decode, make_forward_metadata_from_raw_verify，涉及 `init_forward_metadata_indexer, init_forward_metadata_decode, make_forward_metadata_from_raw_verify`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +13/-2 (15 lines); hunks: -1415,6 +1415,7 @@ def init_forward_metadata_indexer(; -1452,6 +1453,7 @@ def init_forward_metadata_indexer(; symbols: init_forward_metadata_indexer, init_forward_metadata_decode, make_forward_metadata_from_raw_verify
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1415,6 +1415,7 @@ def init_forward_metadata_indexer(
+        rows_per_request: int = 1,
@@ -1452,6 +1453,7 @@ def init_forward_metadata_indexer(
+            rows_per_request=rows_per_request,
@@ -2243,16 +2245,25 @@ def make_forward_metadata_from_raw_verify(
+        rows_per_request = 1 if is_ragged else num_draft_tokens
-                self.init_forward_metadata_indexer(core_attn_metadata, compress_ratio=1)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +13/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45301 - [Fix] deepseek-v4.1: Keep the padded query buffer inside decoder tail graphs

- 链接: https://github.com/sgl-project/sglang/pull/45301
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `472f0d540bdb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+38/-17，可读 patch 90 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +30/-16 (46 lines); hunks: -1104,6 +1104,34 @@ def _kernel_num_heads(self, num_tokens: int) -> int:; -2543,22 +2571,8 @@ def forward(; symbols: _kernel_num_heads, _zero_padded_q, _wo_a_quant_freqs, forward，涉及 `_kernel_num_heads, _zero_padded_q, _wo_a_quant_freqs`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +6/-1 (7 lines); hunks: -691,6 +691,8 @@ class DSV4Metadata:; -746,7 +748,10 @@ def copy_(self, other: DSV4Metadata):; symbols: DSV4Metadata, copy_, refresh_for_breakable_cuda_graph_replay_，涉及 `DSV4Metadata, copy_, refresh_for_breakable_cuda_graph_replay_`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-0 (2 lines); hunks: -1046,6 +1046,8 @@ class DSV4Metadata:; symbols: DSV4Metadata，涉及 `DSV4Metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +30/-16 (46 lines); hunks: -1104,6 +1104,34 @@ def _kernel_num_heads(self, num_tokens: int) -> int:; -2543,22 +2571,8 @@ def forward(; symbols: _kernel_num_heads, _zero_padded_q, _wo_a_quant_freqs, forward
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +6/-1 (7 lines); hunks: -691,6 +691,8 @@ class DSV4Metadata:; -746,7 +748,10 @@ def copy_(self, other: DSV4Metadata):; symbols: DSV4Metadata, copy_, refresh_for_breakable_cuda_graph_replay_
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-0 (2 lines); hunks: -1046,6 +1046,8 @@ class DSV4Metadata:; symbols: DSV4Metadata
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -1104,6 +1104,34 @@ def _kernel_num_heads(self, num_tokens: int) -> int:
+    def _zero_padded_q(self, x, kernel_num_heads, attn_backend) -> torch.Tensor:
+        # One zeroed buffer per metadata, grown to the most rows it has served; each
+        # call takes a row slice. A graph that keeps the metadata keeps the buffer,
+        # so the buffer must not grow once a graph has captured it.
+        meta = getattr(attn_backend, "forward_metadata", None)
+        buf = getattr(meta, "q_pad_buffer", None)
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -691,6 +691,8 @@ class DSV4Metadata:
+    # Set once a CUDA graph captures q_pad_buffer; it may not grow after that.
+    q_pad_captured: bool = False
@@ -746,7 +748,10 @@ def copy_(self, other: DSV4Metadata):
-    BREAKABLE_CUDA_GRAPH_KEEP_FIELDS: ClassVar[Tuple[str, ...]] = ("q_pad_buffer",)
+    BREAKABLE_CUDA_GRAPH_KEEP_FIELDS: ClassVar[Tuple[str, ...]] = (
+        "q_pad_buffer",
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1046,6 +1046,8 @@ class DSV4Metadata:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +30/-16; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +6/-1; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44623 - [Fix] cache: Support DeepSeek-V4.1 external linker pools

- 链接: https://github.com/sgl-project/sglang/pull/44623
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_dsv41.py`；关联提交 `1ec902e00faf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+493/-83，可读 patch 817 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_dsv41.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _DSV41FlashLinkerServer, setUpClass, _record_cache_result, _run_linker_case，涉及 `_DSV41FlashLinkerServer, setUpClass, _record_cache_result`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +0/-1 (1 lines); hunks: -294,7 +294,6 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_dsv41.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _DSV41FlashLinkerServer, setUpClass, _record_cache_result, _run_linker_case
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +0/-1 (1 lines); hunks: -294,7 +294,6 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_dsv41.py
@@ -0,0 +1,156 @@
+"""DeepSeek-V4.1-Flash UnifiedRadixCache direct-linker load-back KL tests."""
+import json
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.kits.unified_radix_cache_kit import UnifiedRadixTreeTestMixin
+from sglang.test.kl_multiturn_utils import get_input_ids
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -294,7 +294,6 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-            ("external cache linker", cfg.enable_unified_cache_external_linker),
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_dsv41.py` added +156/-0
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +0/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45339 - [Perf] [AMD] dsv41: Skip unneeded layer 20 computation under decoder-bounded-replay

- 链接: https://github.com/sgl-project/sglang/pull/45339
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py`；关联提交 `82ac83a8d0ab`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+40/-56，可读 patch 165 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +11/-51 (62 lines); hunks: -32,10 +32,6; -892,6 +888,7 @@ class DeepseekV4HipRadixBackend(; symbols: DeepseekV4HipRadixBackend, __init__, _build_late_layer_tail_metadata, enter_late_layer_tail，涉及 `DeepseekV4HipRadixBackend, __init__, _build_late_layer_tail_metadata`；`python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +21/-0 (21 lines); hunks: -639,6 +639,27 @@ def forward_layer_fused_boundary(; symbols: forward_layer_fused_boundary, fused_boundary_attn_input, forward_hc_pre_from_prev_fused_boundary，涉及 `forward_layer_fused_boundary, fused_boundary_attn_input, forward_hc_pre_from_prev_fused_boundary`；`python/sglang/srt/models/deepseek_v4.py` modified +8/-5 (13 lines); hunks: -176,6 +176,7; -3716,10 +3717,7 @@ def __init__(; symbols: __init__, _forward_layers_hc_pre_from_prev，涉及 `__init__, _forward_layers_hc_pre_from_prev`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +11/-51 (62 lines); hunks: -32,10 +32,6; -892,6 +888,7 @@ class DeepseekV4HipRadixBackend(; symbols: DeepseekV4HipRadixBackend, __init__, _build_late_layer_tail_metadata, enter_late_layer_tail
  - `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +21/-0 (21 lines); hunks: -639,6 +639,27 @@ def forward_layer_fused_boundary(; symbols: forward_layer_fused_boundary, fused_boundary_attn_input, forward_hc_pre_from_prev_fused_boundary
  - `python/sglang/srt/models/deepseek_v4.py` modified +8/-5 (13 lines); hunks: -176,6 +176,7; -3716,10 +3717,7 @@ def __init__(; symbols: __init__, _forward_layers_hc_pre_from_prev
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -32,10 +32,6 @@
-from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
-    CandidateBlocks,
-    slice_candidate_blocks,
-)
@@ -892,6 +888,7 @@ class DeepseekV4HipRadixBackend(
+    write_tail_source_kv = DeepseekV4AttnBackend.write_tail_source_kv
diff -- python/sglang/srt/models/deepseek_v4_platform_stage.py
@@ -639,6 +639,27 @@ def forward_layer_fused_boundary(
+def fused_boundary_attn_input(layer, state: mhc.HcState) -> torch.Tensor:
+    """
+    Compute the previous layer's mHC post and this layer's attention input for every
+    row, with the kernel that starts forward_hc_pre_from_prev_fused_boundary.
+    """
+    if isinstance(state.streams, mhc.HcPending):
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -176,6 +176,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +11/-51; `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +21/-0; `python/sglang/srt/models/deepseek_v4.py` modified +8/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45480 - [Fix] [AMD] dsv41: Set moe act to fp8 by default

- 链接: https://github.com/sgl-project/sglang/pull/45480
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `bd5a445bf70a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+26/-1，可读 patch 62 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +4/-0 (4 lines); hunks: -3008,6 +3008,10 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +4/-0 (4 lines); hunks: -3008,6 +3008,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3008,6 +3008,10 @@ def __init__(
+        if _use_aiter:
+            # V4.1 runs its FP4 routed experts on MXFP8 activations
+            self.mlp.experts.fp8_activations = config.model_type == "deepseek_v41"
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45628 - [Fix] moe: Apply SGLANG_SIMULATE_* routing on DeepSeek-V4.1 vision-biased gates

- 链接: https://github.com/sgl-project/sglang/pull/45628
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/dsv41/vl_routing.py`；关联提交 `ed268dd32097`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+75/-36，可读 patch 141 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +12/-0 (12 lines); hunks: -10,6 +10,8; -138,6 +140,16 @@ def _finish_vision_topk(; symbols: _finish_vision_topk，涉及 `_finish_vision_topk`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +12/-0 (12 lines); hunks: -10,6 +10,8; -138,6 +140,16 @@ def _finish_vision_topk(; symbols: _finish_vision_topk
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/dsv41/vl_routing.py
@@ -10,6 +10,8 @@
+    apply_routing_simulation,
+    routing_simulation_enabled,
@@ -138,6 +140,16 @@ def _finish_vision_topk(
+    if routing_simulation_enabled():
+        apply_routing_simulation(
+            indices,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +12/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/dsv41/vl_routing.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45630 - [Perf] dsv41: Use tuned MXFP8 tactics at decode sizes

- 链接: https://github.com/sgl-project/sglang/pull/45630
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `028de2c5d485`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-33，可读 patch 57 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +2/-2 (4 lines); hunks: -4578,8 +4578,8 @@ def autotune_prefill_kernels(self, num_tokens: int, *, dty...; symbols: autotune_prefill_kernels，涉及 `autotune_prefill_kernels`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +2/-2 (4 lines); hunks: -4578,8 +4578,8 @@ def autotune_prefill_kernels(self, num_tokens: int, *, dty...; symbols: autotune_prefill_kernels
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4578,8 +4578,8 @@ def autotune_prefill_kernels(self, num_tokens: int, *, dtype: torch.dtype) -> in
-                # Small shapes and deterministic execution keep their pinned tactic.
-                method.mxfp8_prefill_autotune_min_tokens = 4096
+                # Deterministic execution keeps its pinned tactic.
+                method.mxfp8_prefill_autotune_min_tokens = 1
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45575 - [Fix] moe: Keep the DeepSeek V4.1 vision router off the packed-ids path under routing simulation

- 链接: https://github.com/sgl-project/sglang/pull/45575
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/dsv41/vl_routing.py`；关联提交 `620718c8ea67`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +1/-0 (1 lines); hunks: -53,6 +53,7 @@ def vision_topk(; symbols: vision_topk，涉及 `vision_topk`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +1/-0 (1 lines); hunks: -53,6 +53,7 @@ def vision_topk(; symbols: vision_topk
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/dsv41/vl_routing.py
@@ -53,6 +53,7 @@ def vision_topk(
+            and not routing_simulation_enabled()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/dsv41/vl_routing.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/dsv41/vl_routing.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45577 - [Perf] dsv4: Gather V4.1 index-K slots once per forward and cache the prefill index plan

- 链接: https://github.com/sgl-project/sglang/pull/45577
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `bc412213c17c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+140/-33，可读 patch 346 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +57/-1 (58 lines); hunks: -88,6 +88,7; -1042,6 +1043,12 @@ class DSV4Metadata:; symbols: DSV4Metadata, init_forward_metadata, _snapshot_low_ratio_k_slots, _activate_request_window，涉及 `DSV4Metadata, init_forward_metadata, _snapshot_low_ratio_k_slots`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +57/-1 (58 lines); hunks: -88,6 +88,7; -1042,6 +1043,12 @@ class DSV4Metadata:; symbols: DSV4Metadata, init_forward_metadata, _snapshot_low_ratio_k_slots, _activate_request_window
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -88,6 +88,7 @@
+from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import prefill_k_slots
@@ -1042,6 +1043,12 @@ class DSV4Metadata:
+    # Eager extend: each low ratio's index-K slots (scoring.prefill_k_slots),
+    # shared with the late-layer tail metadata.
+    low_ratio_k_slots: Optional[Dict[int, torch.Tensor]] = None
+    # Eager extend: the indexer's batch-only plan per low ratio, filled by its first
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +57/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45579 - [Perf] dsv4: Compute request-window history rows once per batch

- 链接: https://github.com/sgl-project/sglang/pull/45579
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py`；关联提交 `f7d4f06242b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+27/-11，可读 patch 143 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-0 (1 lines); hunks: -4589,6 +4589,7 @@ def make_core_attn_metadata(; symbols: make_core_attn_metadata，涉及 `make_core_attn_metadata`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-0 (1 lines); hunks: -3556,6 +3556,7 @@ def make_core_attn_metadata(; symbols: make_core_attn_metadata，涉及 `make_core_attn_metadata`；`python/sglang/srt/mem_cache/dsv41_request_window.py` modified +10/-8 (18 lines); hunks: -29,6 +29,9 @@ class WindowLayout(msgspec.Struct, frozen=True):; -59,6 +62,7 @@ def copy_(self, other: "WindowLayout") -> None:; symbols: WindowLayout, copy_, window_layout，涉及 `WindowLayout, copy_, window_layout`；`test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py` modified +7/-1 (8 lines); hunks: -140,7 +140,13 @@ def metadata(lengths, shift):; symbols: metadata，涉及 `metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-0 (1 lines); hunks: -4589,6 +4589,7 @@ def make_core_attn_metadata(; symbols: make_core_attn_metadata
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-0 (1 lines); hunks: -3556,6 +3556,7 @@ def make_core_attn_metadata(; symbols: make_core_attn_metadata
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +10/-8 (18 lines); hunks: -29,6 +29,9 @@ class WindowLayout(msgspec.Struct, frozen=True):; -59,6 +62,7 @@ def copy_(self, other: "WindowLayout") -> None:; symbols: WindowLayout, copy_, window_layout
  - `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py` modified +7/-1 (8 lines); hunks: -140,7 +140,13 @@ def metadata(lengths, shift):; symbols: metadata
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -4589,6 +4589,7 @@ def make_core_attn_metadata(
+                zero_row=self.token_to_kv_pool.request_window.zero_row,
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -3556,6 +3556,7 @@ def make_core_attn_metadata(
+                zero_row=window.zero_row,
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -29,6 +29,9 @@ class WindowLayout(msgspec.Struct, frozen=True):
+    # Window row each history slot copies from (zero_row when invalid); every
+    # layer reads the same rows, so the layout computes them once.
+    history_src: torch.Tensor
@@ -59,6 +62,7 @@ def copy_(self, other: "WindowLayout") -> None:
+        self.history_src.copy_(other.history_src)
@@ -83,6 +87,7 @@ def window_layout(
diff -- test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py
@@ -140,7 +140,13 @@ def metadata(lengths, shift):
-            return window_layout(req, pos, capacity=capacity, num_groups=len(lengths))
+            return window_layout(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-0; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +1/-0; `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +10/-8
  - tests: `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py` modified +7/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45586 - [Fix] dsv4: Write idle SWA stores to an idle request-window layout

- 链接: https://github.com/sgl-project/sglang/pull/45586
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `99cf403c9e84`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+26/-2，可读 patch 51 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-2 (9 lines); hunks: -3948,10 +3948,15 @@ def _prefill_graph_full_topk_break(self, layer, x, q_lor...; symbols: _prefill_graph_full_topk_break, get_swa_out_cache_loc，涉及 `_prefill_graph_full_topk_break, get_swa_out_cache_loc`；`python/sglang/srt/mem_cache/dsv41_request_window.py` modified +19/-0 (19 lines); hunks: -222,6 +222,7 @@ def __init__(; -262,6 +263,24 @@ def activate(self, layout):; symbols: __init__, _ensure_workspace, activate, activate_idle，涉及 `__init__, _ensure_workspace, activate`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-2 (9 lines); hunks: -3948,10 +3948,15 @@ def _prefill_graph_full_topk_break(self, layer, x, q_lor...; symbols: _prefill_graph_full_topk_break, get_swa_out_cache_loc
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +19/-0 (19 lines); hunks: -222,6 +222,7 @@ def __init__(; -262,6 +263,24 @@ def activate(self, layout):; symbols: __init__, _ensure_workspace, activate, activate_idle
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -3948,10 +3948,15 @@ def _prefill_graph_full_topk_break(self, layer, x, q_lora, pos, forward_batch):
-        """Idle always re-translates at store time: its metadata may be stale, and
-        translating the zero-padded out_cache_loc writes to the dummy slot."""
+        """Idle never trusts its metadata, which may be stale or unset: it writes
+        the request window's idle layout, or translates the zero-padded
+        out_cache_loc to the dummy slot."""
+            if forward_batch.forward_mode.is_idle():
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -222,6 +222,7 @@ def __init__(
+        self._idle_layout = None
@@ -262,6 +263,24 @@ def activate(self, layout):
+    def activate_idle(self, num_rows: int) -> torch.Tensor:
+        """Activate a layout for an idle forward, whose attention metadata is
+        stale or unset. Its rows write the workspace past an empty history, and
+        an idle forward never commits them."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-2; `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +19/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45582 - [Perf] dsv4: Publish prefill read-done under the request window and on V4.1

- 链接: https://github.com/sgl-project/sglang/pull/45582
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`；关联提交 `da7b97a737aa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+14/-21，可读 patch 73 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-8 (15 lines); hunks: -2791,14 +2791,12 @@ def _snapshot_prefill_shared_reads(; -2807,8 +2805,9 @@ def _snapshot_prefill_shared_reads(; symbols: _snapshot_prefill_shared_reads, _build_sparse_prefill_chunk_cache，涉及 `_snapshot_prefill_shared_reads, _build_sparse_prefill_chunk_cache`；`test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +7/-13 (20 lines); hunks: -511,15 +511,13 @@ def test_bcg_is_explicit_and_dsv4_backend_opt_in_only(self):; -583,18 +581,14 @@ def test_prefill_snapshot_skips_layers_reading_live_tables...; symbols: test_bcg_is_explicit_and_dsv4_backend_opt_in_only, _make_prefill_backend, test_prefill_snapshot_skips_layers_reading_live_tables, test_refresh_replay_metadata_preserves_captured_tensor_storage，涉及 `test_bcg_is_explicit_and_dsv4_backend_opt_in_only, _make_prefill_backend, test_prefill_snapshot_skips_layers_reading_live_tables`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-8 (15 lines); hunks: -2791,14 +2791,12 @@ def _snapshot_prefill_shared_reads(; -2807,8 +2805,9 @@ def _snapshot_prefill_shared_reads(; symbols: _snapshot_prefill_shared_reads, _build_sparse_prefill_chunk_cache
  - `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +7/-13 (20 lines); hunks: -511,15 +511,13 @@ def test_bcg_is_explicit_and_dsv4_backend_opt_in_only(self):; -583,18 +581,14 @@ def test_prefill_snapshot_skips_layers_reading_live_tables...; symbols: test_bcg_is_explicit_and_dsv4_backend_opt_in_only, _make_prefill_backend, test_prefill_snapshot_skips_layers_reading_live_tables, test_refresh_replay_metadata_preserves_captured_tensor_storage
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -2791,14 +2791,12 @@ def _snapshot_prefill_shared_reads(
-        # assumes; request-window layouts are not covered by the snapshot.
-        if self.token_to_kv_pool.request_window is not None:
-            return SharedReadEnds.UNKNOWN
+        # assumes.
-        # The V4.1 low-ratio indexer reads req_to_token and HiSparse translates
-        # through full_to_hisparse in every layer, after any snapshot.
diff -- test/registered/attention/unittests/dsv4/test_deepseek_v4.py
@@ -511,15 +511,13 @@ def test_bcg_is_explicit_and_dsv4_backend_opt_in_only(self):
-    def _make_prefill_backend(self, *, is_dsv41=False, hisparse_coordinator=None):
+    def _make_prefill_backend(self, *, hisparse_coordinator=None):
-        backend.token_to_kv_pool = SimpleNamespace(request_window=None)
-        backend.is_dsv41 = is_dsv41
@@ -583,18 +581,14 @@ def test_prefill_snapshot_skips_layers_reading_live_tables(self):
-        for is_dsv41, hisparse_coordinator in ((True, None), (False, object())):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-8
  - tests: `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +7/-13
- 验证与风险: 选中的变更文件包含测试 `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45633 - [Perf] dsv41: Fuse the q_norm MXFP8 quantize for wq_b at every row count

- 链接: https://github.com/sgl-project/sglang/pull/45633
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `ed89693c4ac3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+14/-10，可读 patch 67 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +1/-1 (2 lines); hunks: -1581,7 +1581,7 @@ def _normalize_q_lora(; symbols: _normalize_q_lora，涉及 `_normalize_q_lora`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +1/-1 (2 lines); hunks: -1581,7 +1581,7 @@ def _normalize_q_lora(; symbols: _normalize_q_lora
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -1581,7 +1581,7 @@ def _normalize_q_lora(
-            and 0 < q.shape[0] <= 8
+            and q.shape[0] > 0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45632 - [Perf] dsv41: Mega-mHC and the wo_a einsum write MXFP8 for wqkv_a and wo_b

- 链接: https://github.com/sgl-project/sglang/pull/45632
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_boundary.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py`；关联提交 `aa10927271f0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+176/-33，可读 patch 439 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +43/-12 (55 lines); hunks: -665,17 +665,20 @@ def _fp8_wo_a_einsum(; -1395,6 +1398,12 @@ def __init__(; symbols: _fp8_wo_a_einsum, _apply_gguf_grouped_wo_a, __init__, setup_mega_attention，涉及 `_fp8_wo_a_einsum, _apply_gguf_grouped_wo_a, __init__`；`python/sglang/srt/models/deepseek_v4_mhc.py` modified +48/-6 (54 lines); hunks: -30,14 +30,17; -47,6 +50,31; symbols: fused_mxfp8_rows, empty_deepgemm_mxfp8_pair, fused_mhc_tp_ok, HcNormed，涉及 `fused_mxfp8_rows, empty_deepgemm_mxfp8_pair, fused_mhc_tp_ok`；`python/sglang/srt/models/deepseek_v4_boundary.py` modified +2/-0 (2 lines); hunks: -186,6 +186,8 @@ def next_boundary(self):; symbols: next_boundary, _after_post，涉及 `next_boundary, _after_post`；`python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +1/-0 (1 lines); hunks: -224,6 +224,7 @@ def _init_boundaries(self) -> None:; symbols: _init_boundaries, forward，涉及 `_init_boundaries, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +43/-12 (55 lines); hunks: -665,17 +665,20 @@ def _fp8_wo_a_einsum(; -1395,6 +1398,12 @@ def __init__(; symbols: _fp8_wo_a_einsum, _apply_gguf_grouped_wo_a, __init__, setup_mega_attention
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +48/-6 (54 lines); hunks: -30,14 +30,17; -47,6 +50,31; symbols: fused_mxfp8_rows, empty_deepgemm_mxfp8_pair, fused_mhc_tp_ok, HcNormed
  - `python/sglang/srt/models/deepseek_v4_boundary.py` modified +2/-0 (2 lines); hunks: -186,6 +186,8 @@ def next_boundary(self):; symbols: next_boundary, _after_post
  - `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +1/-0 (1 lines); hunks: -224,6 +224,7 @@ def _init_boundaries(self) -> None:; symbols: _init_boundaries, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -665,17 +665,20 @@ def _fp8_wo_a_einsum(
-) -> torch.Tensor:
+    out: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]] = None,
+) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
+    """``out`` is a bf16 tensor or an (fp8, DeepGEMM-packed scale) pair."""
-    groups, rank = weight.shape[:2]
-    output = torch.empty(
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -30,14 +30,17 @@
+from sglang.kernels.ops.quantization.fp8_kernel import (
+    create_per_token_group_quant_fp8_output_scale,
+)
-from sglang.srt.runtime_context import get_parallel, get_platform
+from sglang.srt.runtime_context import get_forward, get_parallel, get_platform
@@ -47,6 +50,31 @@
diff -- python/sglang/srt/models/deepseek_v4_boundary.py
@@ -186,6 +186,8 @@ def next_boundary(self):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +43/-12; `python/sglang/srt/models/deepseek_v4_mhc.py` modified +48/-6; `python/sglang/srt/models/deepseek_v4_boundary.py` modified +2/-0; `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_boundary.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45294 - [CI] [NVIDIA] gb300: Run DSV4.1-Flash tests on 2 GPUs with engram host tables

- 链接: https://github.com/sgl-project/sglang/pull/45294
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/test/dsv41_flash_common.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`；关联提交 `3d508d614f28`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+30/-21，可读 patch 174 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` renamed +5/-5 (10 lines); hunks: -1,4 +1,4; -10,20 +10,20; symbols: TestDSV41FlashDP4EP4DSpark, TestDSV41FlashDP2EP2DSpark，涉及 `TestDSV41FlashDP4EP4DSpark, TestDSV41FlashDP2EP2DSpark`；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +4/-4 (8 lines); hunks: -1,20 +1,20; symbols: TestDSV41FlashEncoderBoundedBCG，涉及 `TestDSV41FlashEncoderBoundedBCG`；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +4/-4 (8 lines); hunks: -1,6 +1,6; -10,7 +10,7; symbols: TestDSV41FlashTrtllmBoundedBCG，涉及 `TestDSV41FlashTrtllmBoundedBCG`；`python/sglang/test/dsv41_flash_common.py` modified +9/-3 (12 lines); hunks: -4,6 +4,11; -19,7 +24,7; symbols: DSV41FlashAccuracyMixin, setUpClass，涉及 `DSV41FlashAccuracyMixin, setUpClass`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` renamed +5/-5 (10 lines); hunks: -1,4 +1,4; -10,20 +10,20; symbols: TestDSV41FlashDP4EP4DSpark, TestDSV41FlashDP2EP2DSpark
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +4/-4 (8 lines); hunks: -1,20 +1,20; symbols: TestDSV41FlashEncoderBoundedBCG
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +4/-4 (8 lines); hunks: -1,6 +1,6; -10,7 +10,7; symbols: TestDSV41FlashTrtllmBoundedBCG
  - `python/sglang/test/dsv41_flash_common.py` modified +9/-3 (12 lines); hunks: -4,6 +4,11; -19,7 +24,7; symbols: DSV41FlashAccuracyMixin, setUpClass
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py
@@ -1,4 +1,4 @@
-"""DeepSeek-V4.1-Flash + DSPARK accuracy on four GB300 GPUs: DP-attention4 + EP4.
+"""DeepSeek-V4.1-Flash + DSPARK accuracy on two GB300 GPUs: DP-attention2 + EP2.
@@ -10,20 +10,20 @@
-register_cuda_ci(est_time=600, stage="base-c", runner_config="4-gpu-gb300")
+register_cuda_ci(est_time=600, stage="base-c", runner_config="2-gpu-gb300")
-class TestDSV41FlashDP4EP4DSpark(DSV41FlashAccuracyMixin, CustomTestCase):
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py
@@ -1,20 +1,20 @@
-Run GSM8K and MMMU-Pro with TP4 + EP4, encoder SWA bounded replay, and
+Run GSM8K and MMMU-Pro with TP2 + EP2, encoder SWA bounded replay, and
-from sglang.test.dsv41_flash_common import TP4_EP4_ARGS, DSV41FlashAccuracyMixin
+from sglang.test.dsv41_flash_common import TP2_EP2_ARGS, DSV41FlashAccuracyMixin
-register_cuda_ci(est_time=600, stage="base-c", runner_config="4-gpu-gb300")
+register_cuda_ci(est_time=600, stage="base-c", runner_config="2-gpu-gb300")
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` renamed +5/-5; `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +4/-4; `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +4/-4; `python/sglang/test/dsv41_flash_common.py` modified +9/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`, `python/sglang/test/dsv41_flash_common.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45693 - [Doc] [AMD] dsv41: Update amd cookbook 1021

- 链接: https://github.com/sgl-project/sglang/pull/45693
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `9ee985880568`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+17/-22，可读 patch 172 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +6/-12 (18 lines); hunks: -58,7 +58,7 @@ export const config = {; -349,17 +349,13 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +11/-10 (21 lines); hunks: -42,7 +42,7 @@ docker run --gpus all \; -52,7 +52,7 @@ docker run \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +6/-12 (18 lines); hunks: -58,7 +58,7 @@ export const config = {; -349,17 +349,13 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +11/-10 (21 lines); hunks: -42,7 +42,7 @@ docker run --gpus all \; -52,7 +52,7 @@ docker run \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -58,7 +58,7 @@ export const config = {
-    mi355x: "lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261016",
+    mi355x: "lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261021",
@@ -349,17 +349,13 @@ export const config = {
-        // Required until ROCm/aiter#5802 is in the aiter pin: below 256 tokens aiter
-        // routes these fp4 experts to a bf16-activation MoE path the pin cannot run.
-        "AITER_BF16_FP8_MOE_BOUND=0",
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -42,7 +42,7 @@ docker run --gpus all \
-docker pull lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261016
+docker pull lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261021
@@ -52,7 +52,7 @@ docker run \
-    lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261016 \
+    lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261021 \
@@ -224,14 +224,14 @@ Only the L2 tier is exposed here. For the storage (L3) tier and the canonical fl
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +6/-12; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +11/-10
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45741 - [Perf] dsv4: Gather V4.1 index-K slots once per prefill graph replay

- 链接: https://github.com/sgl-project/sglang/pull/45741
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `82f7249ce6c1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+28/-19，可读 patch 120 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +24/-16 (40 lines); hunks: -1043,11 +1043,11 @@ class DSV4Metadata:; -1115,6 +1115,8 @@ def refresh_for_breakable_cuda_graph_replay_(; symbols: DSV4Metadata, refresh_for_breakable_cuda_graph_replay_, _build_late_layer_tail_metadata, _late_layer_tail_cp_layout，涉及 `DSV4Metadata, refresh_for_breakable_cuda_graph_replay_, _build_late_layer_tail_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +24/-16 (40 lines); hunks: -1043,11 +1043,11 @@ class DSV4Metadata:; -1115,6 +1115,8 @@ def refresh_for_breakable_cuda_graph_replay_(; symbols: DSV4Metadata, refresh_for_breakable_cuda_graph_replay_, _build_late_layer_tail_metadata, _late_layer_tail_cp_layout
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1043,11 +1043,11 @@ class DSV4Metadata:
-    # Eager extend: each low ratio's index-K slots (scoring.prefill_k_slots),
-    # shared with the late-layer tail metadata.
+    # Each low ratio's index-K slots (scoring.prefill_k_slots), gathered once by the
+    # extend's metadata builder; the late-layer tail's metadata reads the same dict.
-    # Eager extend: the indexer's batch-only plan per low ratio, filled by its first
-    # layer (scoring.prefill_index_plan); one per metadata, as the rows differ.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +24/-16
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45726 - [Perf] dsv41: Fuse request-window layout construction

- 链接: https://github.com/sgl-project/sglang/pull/45726
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/kvcache/dsv41_window_layout.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `9d5386fd13f7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+240/-0，可读 patch 269 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/kvcache/dsv41_window_layout.py` added +207/-0 (207 lines); hunks: -0,0 +1,207; symbols: _window_layout_queries, _window_layout_history, build_window_layout, empty，涉及 `_window_layout_queries, _window_layout_history, build_window_layout`；`python/sglang/srt/mem_cache/dsv41_request_window.py` modified +32/-0 (32 lines); hunks: -10,13 +10,20; -99,6 +106,31 @@ def window_layout(; symbols: WindowLayout, window_layout，涉及 `WindowLayout, window_layout`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/kvcache/dsv41_window_layout.py` added +207/-0 (207 lines); hunks: -0,0 +1,207; symbols: _window_layout_queries, _window_layout_history, build_window_layout, empty
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +32/-0 (32 lines); hunks: -10,13 +10,20; -99,6 +106,31 @@ def window_layout(; symbols: WindowLayout, window_layout
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/kvcache/dsv41_window_layout.py
@@ -0,0 +1,207 @@
+"""Build query and history metadata after request-window group scans."""
+import torch
+import triton
+import triton.language as tl
+@triton.jit
+def _window_layout_queries(
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -10,13 +10,20 @@
+from sglang.srt.utils import is_hip
+_is_hip = is_hip()
+# More contiguous request runs than num_groups: the runs past it get no history.
+_WINDOW_GROUPS_FIT = Invariant(
+    "dsv41.window_groups_fit", Bucket.FATAL_CONTAINABLE, IsTrue()
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/kvcache/dsv41_window_layout.py` added +207/-0; `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +32/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/kvcache/dsv41_window_layout.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45507 - [Test] [AMD] deepseek-v4.1: Fix the HIP breakable-graph unit tests for the default prefill context limit and the DSpark draft ring

- 链接: https://github.com/sgl-project/sglang/pull/45507
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py`；关联提交 `0a87f163dc60`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+13/-6，可读 patch 58 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py` modified +10/-6 (16 lines); hunks: -141,6 +141,9 @@ def attention(forward_batch):; -152,9 +155,9 @@ def attention(forward_batch):; symbols: attention，涉及 `attention`。
- 代码 diff 细节:
  - `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py` modified +10/-6 (16 lines); hunks: -141,6 +141,9 @@ def attention(forward_batch):; -152,9 +155,9 @@ def attention(forward_batch):; symbols: attention
- 关键代码摘录:

```diff
diff -- test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py
@@ -141,6 +141,9 @@ def attention(forward_batch):
+        # capture and replay build at this context length: the explicit size, else the
+        # backend's default limit (DeepSeek-V4.1's captured indexer width)
+        context_limit = backend._graph_metadata_max_seq_len(capture_batch)
@@ -152,9 +155,9 @@ def attention(forward_batch):
-            if max_context_size is not None:
+            if context_limit is not None:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py` modified +10/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45495 - [Doc] Cookbook: update GB300 DSV4.1 disagg AgentX launches from InferenceX #4303

- 链接: https://github.com/sgl-project/sglang/pull/45495
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `96f013b45202`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+459/-360，可读 patch 1060 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +456/-358 (814 lines); hunks: -24,9 +24,9 @@ export const agentx = {; -1102,28 +1102,26 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +456/-358 (814 lines); hunks: -24,9 +24,9 @@ export const agentx = {; -1102,28 +1102,26 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx
@@ -24,9 +24,9 @@ export const agentx = {
-    "run": null,
+    "run": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/39695060576",
-    "status": "in-progress"
+    "status": "verified-pr"
@@ -1102,28 +1102,26 @@ export const agentx = {
-   "setup": [],
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +456/-358
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45783 - [Refactor] dsv4: Keep only the two-level V4.1 indexer in the prefill graph

- 链接: https://github.com/sgl-project/sglang/pull/45783
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；关联提交 `0d6b283d7e6a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+29/-231，可读 patch 466 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-117 (137 lines); hunks: -83,7 +83,6; -1012,13 +1011,8 @@ def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch...; symbols: _pad_rows, copy_, refresh_for_breakable_cuda_graph_replay_, create，涉及 `_pad_rows, copy_, refresh_for_breakable_cuda_graph_replay_`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +2/-6 (8 lines); hunks: -889,7 +889,8 @@ class DeepseekV4HipRadixBackend(; -3491,11 +3492,6 @@ def _low_ratio_index_topk(; symbols: DeepseekV4HipRadixBackend, _low_ratio_index_topk，涉及 `DeepseekV4HipRadixBackend, _low_ratio_index_topk`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-117 (137 lines); hunks: -83,7 +83,6; -1012,13 +1011,8 @@ def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch...; symbols: _pad_rows, copy_, refresh_for_breakable_cuda_graph_replay_, create
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +2/-6 (8 lines); hunks: -889,7 +889,8 @@ class DeepseekV4HipRadixBackend(; -3491,11 +3492,6 @@ def _low_ratio_index_topk(; symbols: DeepseekV4HipRadixBackend, _low_ratio_index_topk
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -83,7 +83,6 @@
-    has_dense_fp4_indexer,
@@ -1012,13 +1011,8 @@ def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch.Tensor:
-# Rows per logits chunk of the ratio-1/2 indexer metadata under the prefill CUDA
-# graph; its width is _prefill_graph_context_width.
-_PREFILL_GRAPH_INDEXER_ROW_CHUNK = 2048
-# The candidate window (2,048 blocks of 8 tokens): inside it the captured full
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -889,7 +889,8 @@ class DeepseekV4HipRadixBackend(
-    low_ratio_prefill_graph = DeepseekV4AttnBackend.low_ratio_prefill_graph
+    # No two-level candidates on HIP: the ratio-1/2 sources stay one eager break.
+    low_ratio_prefill_graph = False
@@ -3491,11 +3492,6 @@ def _low_ratio_index_topk(
-            if envs.SGLANG_DSV41_TORCH_PREFILL_INDEXER.get():
-                raise NotImplementedError(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-117; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +2/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45880 - [Perf] dsv4: Score the V4.1 index logits in bf16 on SM100

- 链接: https://github.com/sgl-project/sglang/pull/45880
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`；关联提交 `840a6313c957`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+107/-23，可读 patch 260 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +57/-7 (64 lines); hunks: -49,6 +49,11 @@ def make_case(rows, ctx, seed) -> Case:; -72,15 +77,17 @@ def make_case(rows, ctx, seed) -> Case:; symbols: make_case, logits_of, block_scores, picks，涉及 `make_case, logits_of, block_scores`；`python/sglang/kernels/ops/attention/dsv4/index_logits.py` modified +39/-13 (52 lines); hunks: -4,6 +4,7; -17,10 +18,34; symbols: _is_sm100, index_logits_dtype, index_weights_dtype, flat_index_logits_rows_per_tile，涉及 `_is_sm100, index_logits_dtype, index_weights_dtype`；`python/sglang/srt/environ.py` modified +2/-1 (3 lines); hunks: -1748,7 +1748,8 @@ class Envs:; symbols: Envs，涉及 `Envs`。
- 代码 diff 细节:
  - `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +57/-7 (64 lines); hunks: -49,6 +49,11 @@ def make_case(rows, ctx, seed) -> Case:; -72,15 +77,17 @@ def make_case(rows, ctx, seed) -> Case:; symbols: make_case, logits_of, block_scores, picks
  - `python/sglang/kernels/ops/attention/dsv4/index_logits.py` modified +39/-13 (52 lines); hunks: -4,6 +4,7; -17,10 +18,34; symbols: _is_sm100, index_logits_dtype, index_weights_dtype, flat_index_logits_rows_per_tile
  - `python/sglang/srt/environ.py` modified +2/-1 (3 lines); hunks: -1748,7 +1748,8 @@ class Envs:; symbols: Envs
- 关键代码摘录:

```diff
diff -- test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py
@@ -49,6 +49,11 @@ def make_case(rows, ctx, seed) -> Case:
+    from sglang.kernels.ops.attention.dsv4.index_logits import (
+        index_logits_dtype,
+        index_weights_dtype,
+    )
@@ -72,15 +77,17 @@ def make_case(rows, ctx, seed) -> Case:
+    # Score in the dtypes the indexer uses on this GPU, so the reference matches.
diff -- python/sglang/kernels/ops/attention/dsv4/index_logits.py
@@ -4,6 +4,7 @@
+import functools
@@ -17,10 +18,34 @@
-_LOGITS_DTYPE = (
-    torch.bfloat16 if envs.SGLANG_OPT_DSV41_BF16_INDEX_LOGITS.get() else torch.float32
-)
-_LOGITS_DTYPE_BYTES = _LOGITS_DTYPE.itemsize
diff -- python/sglang/srt/environ.py
@@ -1748,7 +1748,8 @@ class Envs:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +57/-7
  - runtime: `python/sglang/kernels/ops/attention/dsv4/index_logits.py` modified +39/-13; `python/sglang/srt/environ.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45904 - [Perf] dsv4: Keep V4.1 image rows inside the Engram gate kernel

- 链接: https://github.com/sgl-project/sglang/pull/45904
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`；关联提交 `ae4258715cd1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+63/-24，可读 patch 241 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +10/-15 (25 lines); hunks: -858,6 +858,13 @@ def deepseek_v4_engram_hash_ids(hasher, input_ids: torch.Te...; -3095,6 +3102,7 @@ def __init__(; symbols: deepseek_v4_engram_hash_ids, _engram_image_token_id, deepseek_v4_enter_late_layer_tail, __init__，涉及 `deepseek_v4_engram_hash_ids, _engram_image_token_id, deepseek_v4_enter_late_layer_tail`；`test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +9/-3 (12 lines); hunks: -8,6 +8,7; -73,12 +74,16 @@ def test_image_engram_mask_does_not_depend_on_capture_batch_...; symbols: test_image_engram_mask_does_not_depend_on_capture_batch_mm_metadata, Engram, __call__，涉及 `test_image_engram_mask_does_not_depend_on_capture_batch_mm_metadata, Engram, __call__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +10/-15 (25 lines); hunks: -858,6 +858,13 @@ def deepseek_v4_engram_hash_ids(hasher, input_ids: torch.Te...; -3095,6 +3102,7 @@ def __init__(; symbols: deepseek_v4_engram_hash_ids, _engram_image_token_id, deepseek_v4_enter_late_layer_tail, __init__
  - `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +9/-3 (12 lines); hunks: -8,6 +8,7; -73,12 +74,16 @@ def test_image_engram_mask_does_not_depend_on_capture_batch_...; symbols: test_image_engram_mask_does_not_depend_on_capture_batch_mm_metadata, Engram, __call__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -858,6 +858,13 @@ def deepseek_v4_engram_hash_ids(hasher, input_ids: torch.Tensor) -> torch.Tensor
+def _engram_image_token_id(config) -> Optional[int]:
+    """The image token Engram hashes as blocked and leaves ungated (V4.1 vision)."""
+    if config.model_type == "deepseek_v41" and config.vision_n_layers > 0:
+        return config.image_token_id
+    return None
@@ -3095,6 +3102,7 @@ def __init__(
diff -- test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py
@@ -8,6 +8,7 @@
+from sglang.srt.layers.engram import engram_gate
@@ -73,12 +74,16 @@ def test_image_engram_mask_does_not_depend_on_capture_batch_mm_metadata(self):
+        kv = torch.ones(3, 4)
+        weight = torch.ones(1, 2)
-            def __call__(self, residual, *args, **kwargs):
-                return residual + 10
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +10/-15
  - tests: `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +9/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45407 - [Fix] [NVIDIA] deepseek-v4.1: Fix the breakable prefill CUDA graph in the late-layer tail on SM90

- 链接: https://github.com/sgl-project/sglang/pull/45407
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `26396bf56696`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+111/-38，可读 patch 192 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +40/-14 (54 lines); hunks: -849,6 +849,34 @@ def _low_ratio_sources_capture_stub(layer, x, q_lora, posit...; -2418,14 +2446,7 @@ def _forward_prepare(; symbols: _low_ratio_sources_capture_stub, _low_ratio_sources_break, deepseek_v4_write_tail_source_kv, deepseek_v4_engram_hash_ids，涉及 `_low_ratio_sources_capture_stub, _low_ratio_sources_break, deepseek_v4_write_tail_source_kv`；`test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +51/-0 (51 lines); hunks: -332,5 +332,56 @@ def test_limit_and_metadata_width(self):; symbols: test_limit_and_metadata_width, TestDSV4LateLayerTailLowRatioRows, _run, test_tail_break_uses_live_prefix_of_hoisted_rows，涉及 `test_limit_and_metadata_width, TestDSV4LateLayerTailLowRatioRows, _run`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-24 (44 lines); hunks: -1950,15 +1950,16 @@ def write_tail_source_kv(; -3210,23 +3211,18 @@ def forward_low_ratio_sources(; symbols: write_tail_source_kv, enter_late_layer_tail, forward_low_ratio_sources，涉及 `write_tail_source_kv, enter_late_layer_tail, forward_low_ratio_sources`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +40/-14 (54 lines); hunks: -849,6 +849,34 @@ def _low_ratio_sources_capture_stub(layer, x, q_lora, posit...; -2418,14 +2446,7 @@ def _forward_prepare(; symbols: _low_ratio_sources_capture_stub, _low_ratio_sources_break, deepseek_v4_write_tail_source_kv, deepseek_v4_engram_hash_ids
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +51/-0 (51 lines); hunks: -332,5 +332,56 @@ def test_limit_and_metadata_width(self):; symbols: test_limit_and_metadata_width, TestDSV4LateLayerTailLowRatioRows, _run, test_tail_break_uses_live_prefix_of_hoisted_rows
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-24 (44 lines); hunks: -1950,15 +1950,16 @@ def write_tail_source_kv(; -3210,23 +3211,18 @@ def forward_low_ratio_sources(; symbols: write_tail_source_kv, enter_late_layer_tail, forward_low_ratio_sources
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -849,6 +849,34 @@ def _low_ratio_sources_capture_stub(layer, x, q_lora, positions) -> None:
+def _low_ratio_sources_break(attn_backend, forward_batch) -> bool:
+    """Whether the ratio-1/2 sources run as an eager break: inside a breakable graph
+    without the in-graph low-ratio path, or in a decoder tail graph."""
+    return (
+        forward_batch.forward_mode.is_extend()
+        and is_in_breakable_cuda_graph()
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -332,5 +332,56 @@ def test_limit_and_metadata_width(self):
+class TestDSV4LateLayerTailLowRatioRows(CustomTestCase):
+    """An eager low-ratio break inside the prefill graph's late-layer tail must read
+    the hoisted rows of the tail, not rows rebuilt from the whole extend."""
+    def _run(self, hoisted_req, hoisted_pos, positions):
+        backend = object.__new__(deepseek_v4_backend.DeepseekV4AttnBackend)
+        backend.tail_source_kv_layer_id = None
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1950,15 +1950,16 @@ def write_tail_source_kv(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +40/-14; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-24
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +51/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45450 - [Perf] [NVIDIA] dspark: Move the host work between DSv4.1 decode graphs into the graphs for the megakernel path

- 链接: https://github.com/sgl-project/sglang/pull/45450
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`, `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py`；关联提交 `c82f7141ad66`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 45 个文件，+5638/-208，可读 patch 7151 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +165/-2 (167 lines); hunks: -6,6 +6,7; -91,6 +92,7; symbols: copy_, _replan_topk_in_graph, _GraphBucket, of，涉及 `copy_, _replan_topk_in_graph, _GraphBucket`；`test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: _backend, _parallel, TestHostFreeDraftPrep, test_the_audited_setup_accepts_and_glues，涉及 `_backend, _parallel, TestHostFreeDraftPrep`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +19/-2 (21 lines); hunks: -851,9 +851,16 @@ def write_target_hidden_kv(; -863,6 +870,16 @@ def write_target_hidden_kv(; symbols: write_target_hidden_kv, project_commit_kv, store_commit_kv，涉及 `write_target_hidden_kv, project_commit_kv, store_commit_kv`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +165/-2 (167 lines); hunks: -6,6 +6,7; -91,6 +92,7; symbols: copy_, _replan_topk_in_graph, _GraphBucket, of
  - `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: _backend, _parallel, TestHostFreeDraftPrep, test_the_audited_setup_accepts_and_glues
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +19/-2 (21 lines); hunks: -851,9 +851,16 @@ def write_target_hidden_kv(; -863,6 +870,16 @@ def write_target_hidden_kv(; symbols: write_target_hidden_kv, project_commit_kv, store_commit_kv
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -6,6 +6,7 @@
+    Callable,
@@ -91,6 +92,7 @@
+from sglang.srt.layers.attention.graph_variants import DSV41_EARLY_VERIFY_VARIANTS
@@ -123,6 +125,9 @@
+from sglang.srt.model_executor.runner_utils.forked_metadata_prep import (
+    join_in_graph_metadata_prep,
diff -- test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py
@@ -0,0 +1,130 @@
+"""The DSpark draft runner's metadata prep through the glue graph. Only a backend that declares its prep host-free accepts it
+(the DSV4 backend, then taking the draft block's extend lengths from device
+constants), and the runner hands the graph the registry's out_cache_loc slot instead
+of the step's own tensor."""
+import unittest
+from types import SimpleNamespace
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -851,9 +851,16 @@ def write_target_hidden_kv(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +165/-2; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +19/-2
  - tests: `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py` added +130/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43262 - [Perf] dsv41: Integrate DeepGEMM MegaGate routing

- 链接: https://github.com/sgl-project/sglang/pull/43262
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh`；关联提交 `e5dc0c363a1e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+779/-34，可读 patch 1058 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh` modified +16/-14 (30 lines); hunks: -47,7 +47,7 @@ struct MegaMoEPreDispatchParams {; -135,7 +135,7 @@ __global__ __launch_bounds__(kMaxBlockThreads, 2) void //。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh` modified +16/-14 (30 lines); hunks: -47,7 +47,7 @@ struct MegaMoEPreDispatchParams {; -135,7 +135,7 @@ __global__ __launch_bounds__(kMaxBlockThreads, 2) void //
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh
@@ -47,7 +47,7 @@ struct MegaMoEPreDispatchParams {
-template <uint32_t kGroupSize, bool kUsePDL, bool kMultiChunk, bool kWriteSharedSF>
+template <uint32_t kGroupSize, bool kUsePDL, bool kMultiChunk, bool kWriteSharedSF, bool kCopyTopk>
@@ -135,7 +135,7 @@ __global__ __launch_bounds__(kMaxBlockThreads, 2) void  //
-    if (tid < params.top_k) {
+    if (kCopyTopk && tid < params.top_k) {
@@ -158,13 +158,13 @@ __global__ __launch_bounds__(kMaxBlockThreads, 2) void  //
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh` modified +16/-14
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45934 - [Perf] dsv4: Write V4.1 K rows with one warp per token in the fused k-norm-rope store

- 链接: https://github.com/sgl-project/sglang/pull/45934
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh`；关联提交 `a4838160b350`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+141/-4，可读 patch 195 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +134/-3 (137 lines); hunks: -286,6 +286,11 @@ struct FusedKNormRopeFlashMLAParams {; -335,7 +340,7 @@ K_KERNEL void fused_k_norm_rope_flashmla(const __grid_consta...。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +134/-3 (137 lines); hunks: -286,6 +286,11 @@ struct FusedKNormRopeFlashMLAParams {; -335,7 +340,7 @@ K_KERNEL void fused_k_norm_rope_flashmla(const __grid_consta...
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh
@@ -286,6 +286,11 @@ struct FusedKNormRopeFlashMLAParams {
+// The V4.1 K RoPE with its fma pinned, so the two K kernels below round it the same way.
+SGL_DEVICE fp32x2_t v41_rope_pair(float x_real, float x_imag, float freq_real, float freq_imag) {
+  return {fmaf(x_real, freq_real, -(x_imag * freq_imag)), fmaf(x_real, freq_imag, x_imag * freq_real)};
+}
@@ -335,7 +340,7 @@ K_KERNEL void fused_k_norm_rope_flashmla(const __grid_constant__ FusedKNormRopeF
-      sum_of_squares += x * x;
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +134/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45893 - [Perf] dsv41: Serve token-interleaved V4.1 KV caches with sgl-flash-mla

- 链接: https://github.com/sgl-project/sglang/pull/45893
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/c1.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh`, `python/sglang/kernels/jit/csrc/deepseek_v4/store.cuh`, `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` 等 14 个文件；关联提交 `e83f585ae66b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+967/-253，可读 patch 2043 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +35/-9 (44 lines); hunks: -141,8 +141,7; -205,9 +204,9 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGN...; symbols: _pad_last_dim, _create_flashmla_metadata, _maybe_precompute_flashmla_sched_meta, _flashmla_v41_splits_kv，涉及 `_pad_last_dim, _create_flashmla_metadata, _maybe_precompute_flashmla_sched_meta`；`python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` modified +6/-4 (10 lines); hunks: -78,9 +78,9 @@ def _forward_mega_decode(; -92,6 +92,7 @@ def _forward_mega_decode(; symbols: _forward_mega_decode, _forward_mega_prefill，涉及 `_forward_mega_decode, _forward_mega_prefill`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +3/-4 (7 lines); hunks: -116,15 +116,14; -244,9 +243,9 @@ def _create_flashmla_metadata():; symbols: _create_flashmla_metadata, _create_dummy_paged_compress_data，涉及 `_create_flashmla_metadata, _create_dummy_paged_compress_data`；`python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` modified +43/-14 (57 lines); hunks: -16,8 +16,8; -26,16 +26,27; symbols: KVLayout，涉及 `KVLayout`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +35/-9 (44 lines); hunks: -141,8 +141,7; -205,9 +204,9 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGN...; symbols: _pad_last_dim, _create_flashmla_metadata, _maybe_precompute_flashmla_sched_meta, _flashmla_v41_splits_kv
  - `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` modified +6/-4 (10 lines); hunks: -78,9 +78,9 @@ def _forward_mega_decode(; -92,6 +92,7 @@ def _forward_mega_decode(; symbols: _forward_mega_decode, _forward_mega_prefill
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +3/-4 (7 lines); hunks: -116,15 +116,14; -244,9 +243,9 @@ def _create_flashmla_metadata():; symbols: _create_flashmla_metadata, _create_dummy_paged_compress_data
  - `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` modified +43/-14 (57 lines); hunks: -16,8 +16,8; -26,16 +26,27; symbols: KVLayout
  - `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` modified +36/-0 (36 lines); hunks: -145,3 +145,39 @@ def dequantize_k_cache_v41(pages: torch.Tensor, page_size:...; symbols: dequantize_k_cache_v41, interleave_pages, deinterleave_pages
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -141,8 +141,7 @@
-    from sgl_kernel.flash_mla import FlashMLASchedMeta
+    from sglang.kernels.ops.attention.flash_mla_interface import FlashMLASchedMeta
@@ -205,9 +204,9 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGNED_SIZE) -> T:
-    import sgl_kernel.flash_mla as flash_mla
+    from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata
-    return flash_mla.get_mla_metadata()[0]
diff -- python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py
@@ -78,9 +78,9 @@ def _forward_mega_decode(
-        from sgl_kernel.flash_mla_mega import flash_mla_mega_decode
+        from sglang.kernels.ops.attention import flash_mla_interface
-        data, scale, _ = flash_mla_mega_decode(
+        data, scale, _ = flash_mla_interface.flash_mla_mega_decode(
@@ -92,6 +92,7 @@ def _forward_mega_decode(
+            use_legacy=not self._swa_interleaved,
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -116,15 +116,14 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +35/-9; `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` modified +6/-4; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +3/-4; `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` modified +43/-14; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +12/-12; `python/sglang/kernels/jit/csrc/deepseek_v4/flashmla_sched_meta.cuh` modified +4/-6
  - tests: `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` modified +36/-0; `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py` modified +8/-4
- 验证与风险: 选中的变更文件包含测试 `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py`, `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45941 - [Perf] dsv4: Replay the V4.1 prefill graph past 16K contexts on SM90

- 链接: https://github.com/sgl-project/sglang/pull/45941
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `6c844eb12ee2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+25/-55，可读 patch 165 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +12/-25 (37 lines); hunks: -17,7 +17,6; -273,7 +272,7 @@ def idle_peer(out, local, group):; symbols: idle_peer, _prefill_graph_replay, build_tail，涉及 `idle_peer, _prefill_graph_replay, build_tail`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-24 (27 lines); hunks: -1016,11 +1016,6 @@ def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch...; -3150,8 +3145,9 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; symbols: _pad_rows, _prefill_graph_max_seq_len, init_forward_metadata_for_breakable_cuda_graph_capture, _prefill_graph_context_width，涉及 `_pad_rows, _prefill_graph_max_seq_len, init_forward_metadata_for_breakable_cuda_graph_capture`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +9/-6 (15 lines); hunks: -158,6 +158,9 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGN...; -894,12 +897,6 @@ class DeepseekV4HipRadixBackend(; symbols: _pad_last_dim, DeepseekV4HipRadixBackend, _prefill_metadata_for_batch, prefill_cuda_graph_default_max_seq_len，涉及 `_pad_last_dim, DeepseekV4HipRadixBackend, _prefill_metadata_for_batch`；`test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +1/-0 (1 lines); hunks: -669,6 +669,7 @@ def test_backend_replay_keeps_captured_metadata_active(self):; symbols: test_backend_replay_keeps_captured_metadata_active, fake_build_forward_metadata，涉及 `test_backend_replay_keeps_captured_metadata_active, fake_build_forward_metadata`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +12/-25 (37 lines); hunks: -17,7 +17,6; -273,7 +272,7 @@ def idle_peer(out, local, group):; symbols: idle_peer, _prefill_graph_replay, build_tail
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-24 (27 lines); hunks: -1016,11 +1016,6 @@ def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch...; -3150,8 +3145,9 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; symbols: _pad_rows, _prefill_graph_max_seq_len, init_forward_metadata_for_breakable_cuda_graph_capture, _prefill_graph_context_width
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +9/-6 (15 lines); hunks: -158,6 +158,9 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGN...; -894,12 +897,6 @@ class DeepseekV4HipRadixBackend(; symbols: _pad_last_dim, DeepseekV4HipRadixBackend, _prefill_metadata_for_batch, prefill_cuda_graph_default_max_seq_len
  - `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +1/-0 (1 lines); hunks: -669,6 +669,7 @@ def test_backend_replay_keeps_captured_metadata_active(self):; symbols: test_backend_replay_keeps_captured_metadata_active, fake_build_forward_metadata
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -17,7 +17,6 @@
-from sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table import SparseTableBackend
@@ -273,7 +272,7 @@ def idle_peer(out, local, group):
-def _prefill_graph_replay(*, any_context, seq_len):
+def _prefill_graph_replay(*, ratios, seq_len):
@@ -286,25 +285,15 @@ def build_tail(forward_batch, max_seq_len):
-    backend.low_ratios = (1, 2)
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1016,11 +1016,6 @@ def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch.Tensor:
-# The replayed context limit when the prefill graph's metadata is built at a fixed
-# width (no two-level candidates); the candidate window, 2,048 blocks of 8 tokens.
-_PREFILL_GRAPH_DEFAULT_MAX_SEQ_LEN = 16 * 1024
@@ -3150,8 +3145,9 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(
-        """One context width for the full rows' and the late-layer tail's metadata."""
-        if self._prefill_graph_replays_any_context():
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -158,6 +158,9 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGNED_SIZE) -> T:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +12/-25; `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +1/-0
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-24; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +9/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46071 - [Perf] dsv41: Build the MegaGate row masks once per forward

- 链接: https://github.com/sgl-project/sglang/pull/46071
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`；关联提交 `5f7542d7627f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+83/-15，可读 patch 154 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +6/-3 (9 lines); hunks: -4293,10 +4293,13 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +6/-1 (7 lines); hunks: -922,8 +922,13 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +6/-3 (9 lines); hunks: -4293,10 +4293,13 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +6/-1 (7 lines); hunks: -922,8 +922,13 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4293,10 +4293,13 @@ def forward(
+        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope
-            return self._forward_impl(
-                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
-            )
+            with mega_gate_forward_scope(forward_batch):
+                return self._forward_impl(
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -922,8 +922,13 @@ def forward(
+        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope
-            return self._forward_impl(input_ids, positions, forward_batch, input_embeds)
+            with mega_gate_forward_scope(forward_batch):
+                return self._forward_impl(
+                    input_ids, positions, forward_batch, input_embeds
+                )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +6/-3; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46176 - [Perf] dsv41: Trim per-step DSpark decode overhead

- 链接: https://github.com/sgl-project/sglang/pull/46176
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `test/registered/unit/models/test_deepseek_v4_boundary.py`；关联提交 `79e5c4bb9b43`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+201/-37，可读 patch 410 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +48/-19 (67 lines); hunks: -72,6 +72,7; -461,6 +462,17 @@ def _fused_wo_a_arch_supported() -> bool:; symbols: _fused_wo_a_arch_supported, _wo_a_bf16_bmm_token_major, _apply_wo_a_bf16_matmul, _forward_layers_hc_pre_from_prev，涉及 `_fused_wo_a_arch_supported, _wo_a_bf16_bmm_token_major, _apply_wo_a_bf16_matmul`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +11/-7 (18 lines); hunks: -468,6 +468,17 @@ def configure_tp_shard(self, *, lm_head: nn.Module) -> None:; -477,13 +488,6 @@ def configure_tp_shard(self, *, lm_head: nn.Module) -> None:; symbols: configure_tp_shard，涉及 `configure_tp_shard`；`test/registered/unit/models/test_deepseek_v4_boundary.py` modified +3/-2 (5 lines); hunks: -20,6 +20,7; -58,7 +59,7 @@ def forward(self, hidden_states, forward_batch, **kwargs):; symbols: TestHcConsumer, test_dspark_tap_hands_materialized_stream_to_next_layer, forward，涉及 `TestHcConsumer, test_dspark_tap_hands_materialized_stream_to_next_layer, forward`；`python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +3/-1 (4 lines); hunks: -587,8 +587,10 @@ def _layer_stack(; symbols: _layer_stack，涉及 `_layer_stack`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +48/-19 (67 lines); hunks: -72,6 +72,7; -461,6 +462,17 @@ def _fused_wo_a_arch_supported() -> bool:; symbols: _fused_wo_a_arch_supported, _wo_a_bf16_bmm_token_major, _apply_wo_a_bf16_matmul, _forward_layers_hc_pre_from_prev
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +11/-7 (18 lines); hunks: -468,6 +468,17 @@ def configure_tp_shard(self, *, lm_head: nn.Module) -> None:; -477,13 +488,6 @@ def configure_tp_shard(self, *, lm_head: nn.Module) -> None:; symbols: configure_tp_shard
  - `test/registered/unit/models/test_deepseek_v4_boundary.py` modified +3/-2 (5 lines); hunks: -20,6 +20,7; -58,7 +59,7 @@ def forward(self, hidden_states, forward_batch, **kwargs):; symbols: TestHcConsumer, test_dspark_tap_hands_materialized_stream_to_next_layer, forward
  - `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +3/-1 (4 lines); hunks: -587,8 +587,10 @@ def _layer_stack(; symbols: _layer_stack
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -72,6 +72,7 @@
+from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
@@ -461,6 +462,17 @@ def _fused_wo_a_arch_supported() -> bool:
+def _wo_a_bf16_bmm_token_major(o: torch.Tensor, wo_a: torch.Tensor) -> torch.Tensor:
+    result = torch.empty(
+        (o.shape[0], wo_a.shape[0], wo_a.shape[1]), dtype=o.dtype, device=o.device
+    )
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -468,6 +468,17 @@ def configure_tp_shard(self, *, lm_head: nn.Module) -> None:
+        self._tp_shard = MarkovW2ShardGeometry(
+            tp_size=tp_size,
+            org_vocab_start=int(lm_head.shard_indices.org_vocab_start_index),
+            org_vocab_end=int(lm_head.shard_indices.org_vocab_end_index),
+            num_embeddings_per_partition=per_partition,
+            num_embeddings_padded=num_padded,
diff -- test/registered/unit/models/test_deepseek_v4_boundary.py
@@ -20,6 +20,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +48/-19; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +11/-7; `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +3/-1
  - tests: `test/registered/unit/models/test_deepseek_v4_boundary.py` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_boundary.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46163 - [Perf] dsv41: Let Mega-mHC write the MegaMoE input under MegaGate

- 链接: https://github.com/sgl-project/sglang/pull/46163
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4_boundary.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `ee2dd727a347`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+119/-17，可读 patch 237 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +23/-1 (24 lines); hunks: -22,6 +22,7; -239,6 +240,7 @@ class HcNextBoundary(NamedTuple):; symbols: HcNextBoundary, is_deferred_finalize, mega_moe_input_of, make_boundary，涉及 `HcNextBoundary, is_deferred_finalize, mega_moe_input_of`；`python/sglang/srt/models/deepseek_v4_boundary.py` modified +5/-0 (5 lines); hunks: -188,6 +188,11 @@ def next_boundary(self):; symbols: next_boundary, _after_post，涉及 `next_boundary, _after_post`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +23/-1 (24 lines); hunks: -22,6 +22,7; -239,6 +240,7 @@ class HcNextBoundary(NamedTuple):; symbols: HcNextBoundary, is_deferred_finalize, mega_moe_input_of, make_boundary
  - `python/sglang/srt/models/deepseek_v4_boundary.py` modified +5/-0 (5 lines); hunks: -188,6 +188,11 @@ def next_boundary(self):; symbols: next_boundary, _after_post
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -22,6 +22,7 @@
+from functools import partial
@@ -239,6 +240,7 @@ class HcNextBoundary(NamedTuple):
+    mega_moe_input: Optional[Callable[[torch.Tensor], Any]] = None
@@ -250,12 +252,26 @@ def is_deferred_finalize(routed) -> bool:
+def mega_moe_input_of(
+    layer, forward_batch: Optional[ForwardBatch]
diff -- python/sglang/srt/models/deepseek_v4_boundary.py
@@ -188,6 +188,11 @@ def next_boundary(self):
+            mega_moe_input=(
+                None
+                if self.attention
+                else mhc.mega_moe_input_of(self.layer, self.batch)
+            ),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +23/-1; `python/sglang/srt/models/deepseek_v4_boundary.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_boundary.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45315 - [Feat] openai: Render DeepSeek-V4/V4.1 chat prompts with deepseek-recipe

- 链接: https://github.com/sgl-project/sglang/pull/45315
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/function_call/test_deepseekv41_detector.py`；关联提交 `e22a53085994`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 25 个文件，+1106/-2493，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` added +298/-0 (298 lines)；`test/registered/unit/function_call/test_deepseekv41_detector.py` modified +61/-44 (105 lines)；`python/sglang/srt/entrypoints/openai/encoding_dsv4.py` deleted +0/-884 (884 lines)；`python/sglang/srt/entrypoints/openai/encoding_dsv41.py` deleted +0/-719 (719 lines)。
- 代码 diff 细节:
  - `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` added +298/-0 (298 lines)
  - `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +61/-44 (105 lines)
  - `python/sglang/srt/entrypoints/openai/encoding_dsv4.py` deleted +0/-884 (884 lines)
  - `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` deleted +0/-719 (719 lines)
  - `python/sglang/srt/entrypoints/openai/chat_encoding.py` modified +17/-166 (183 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` added +298/-0; `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +61/-44
  - runtime: `python/sglang/srt/entrypoints/openai/encoding_dsv4.py` deleted +0/-884; `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` deleted +0/-719; `python/sglang/srt/entrypoints/openai/chat_encoding.py` modified +17/-166; `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +43/-130; `python/sglang/srt/entrypoints/openai/serving_deepseek_recipe.py` added +127/-0; `python/sglang/srt/entrypoints/openai/chat_encoding_adapters.py` modified +39/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/function_call/test_deepseekv41_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46219 - [Feat] openai: Parse DeepSeek text for the native endpoints through deepseek-recipe

- 链接: https://github.com/sgl-project/sglang/pull/46219
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/deepseekv41_detector.py`, `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/function_call/test_deepseekv41_detector.py`；关联提交 `17d92ea671b4`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 11 个文件，+187/-453，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +1/-91 (92 lines)；`test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +27/-0 (27 lines)；`python/sglang/srt/function_call/deepseekv41_detector.py` modified +0/-6 (6 lines)。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +1/-91 (92 lines)
  - `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +27/-0 (27 lines)
  - `python/sglang/srt/function_call/deepseekv41_detector.py` modified +0/-6 (6 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +1/-91; `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +27/-0
  - runtime: `python/sglang/srt/function_call/deepseekv41_detector.py` modified +0/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_deepseekv41_detector.py`, `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46151 - [Fix] [AMD] dsv4.1: Fix decode graph capture with quantized low-ratio activations

- 链接: https://github.com/sgl-project/sglang/pull/46151
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `55f23a8b5913`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+29/-5，可读 patch 81 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +14/-3 (17 lines); hunks: -326,6 +326,16 @@ def _prefill_graph_full_topk(layer, x, q_lora, pos):; -3393,9 +3403,10 @@ def forward_low_ratio_sources(; symbols: _prefill_graph_full_topk, _first_rows, _as_int_list, forward_low_ratio_sources，涉及 `_prefill_graph_full_topk, _first_rows, _as_int_list`；`test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +15/-2 (17 lines); hunks: -10,6 +10,7; -323,7 +324,7 @@ class TestDSV4LateLayerTailLowRatioRows(CustomTestCase):; symbols: TestDSV4LateLayerTailLowRatioRows, _run, test_tail_break_uses_live_prefix_of_hoisted_rows，涉及 `TestDSV4LateLayerTailLowRatioRows, _run, test_tail_break_uses_live_prefix_of_hoisted_rows`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +14/-3 (17 lines); hunks: -326,6 +326,16 @@ def _prefill_graph_full_topk(layer, x, q_lora, pos):; -3393,9 +3403,10 @@ def forward_low_ratio_sources(; symbols: _prefill_graph_full_topk, _first_rows, _as_int_list, forward_low_ratio_sources
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +15/-2 (17 lines); hunks: -10,6 +10,7; -323,7 +324,7 @@ class TestDSV4LateLayerTailLowRatioRows(CustomTestCase):; symbols: TestDSV4LateLayerTailLowRatioRows, _run, test_tail_break_uses_live_prefix_of_hoisted_rows
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -326,6 +326,16 @@ def _prefill_graph_full_topk(layer, x, q_lora, pos):
+def _first_rows(act, n: int):
+    """First ``n`` rows of ``act``, cut field by field for HIP's quantized activations
+    (``Mxfp8Activation``, ``Fp8GridActivation``), which refuse a slice."""
+    if isinstance(act, msgspec.Struct):
+        return msgspec.structs.replace(
+            act, **{k: getattr(act, k)[:n] for k in act.__struct_fields__}
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -10,6 +10,7 @@
+from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Mxfp8Activation
@@ -323,7 +324,7 @@ class TestDSV4LateLayerTailLowRatioRows(CustomTestCase):
-    def _run(self, hoisted_req, hoisted_pos, positions):
+    def _run(self, hoisted_req, hoisted_pos, positions, q_lora=None):
@@ -350,12 +351,13 @@ def _run(self, hoisted_req, hoisted_pos, positions):
-                q_lora=torch.zeros(positions.shape[0], 4),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +14/-3
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +15/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46231 - [Perf] dsv41: Feed wo_b the fused MXFP8 attention output in the prefill graph

- 链接: https://github.com/sgl-project/sglang/pull/46231
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `564aec61c8b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+63/-15，可读 patch 136 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +52/-8 (60 lines); hunks: -201,6 +201,7; -833,6 +834,38 @@ def deepseek_v4_mega_attention_with_output(layer, query, ou...; symbols: deepseek_v4_mega_attention_with_output, deepseek_v4_mega_attention_with_mxfp8_output, deepseek_v4_low_ratio_sources, _forward_mega，涉及 `deepseek_v4_mega_attention_with_output, deepseek_v4_mega_attention_with_mxfp8_output, deepseek_v4_low_ratio_sources`；`python/sglang/srt/models/deepseek_v4_mhc.py` modified +11/-7 (18 lines); hunks: -68,20 +68,24 @@ def fused_mxfp8_rows(rows: int) -> bool:; symbols: fused_mxfp8_rows, empty_deepgemm_mxfp8_pair, empty_deepgemm_mxfp8_scales, fused_mhc_tp_ok，涉及 `fused_mxfp8_rows, empty_deepgemm_mxfp8_pair, empty_deepgemm_mxfp8_scales`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +52/-8 (60 lines); hunks: -201,6 +201,7; -833,6 +834,38 @@ def deepseek_v4_mega_attention_with_output(layer, query, ou...; symbols: deepseek_v4_mega_attention_with_output, deepseek_v4_mega_attention_with_mxfp8_output, deepseek_v4_low_ratio_sources, _forward_mega
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +11/-7 (18 lines); hunks: -68,20 +68,24 @@ def fused_mxfp8_rows(rows: int) -> bool:; symbols: fused_mxfp8_rows, empty_deepgemm_mxfp8_pair, empty_deepgemm_mxfp8_scales, fused_mhc_tp_ok
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -201,6 +201,7 @@
+    ceil_align,
@@ -833,6 +834,38 @@ def deepseek_v4_mega_attention_with_output(layer, query, output, attn_sink) -> N
+def deepseek_v4_mega_attention_with_mxfp8_output(
+    layer, query, data, scale, attn_sink
+) -> None:
+    forward_batch = get_tc_piecewise_forward_context().forward_batch
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -68,20 +68,24 @@ def fused_mxfp8_rows(rows: int) -> bool:
-def empty_deepgemm_mxfp8_pair(
-    rows: int, cols: int, device
-) -> Tuple[torch.Tensor, torch.Tensor]:
-    """Empty fp8 rows and DeepGEMM-packed UE8M0 scales for a producer to fill."""
-    data = torch.empty((rows, cols), device=device, dtype=torch.float8_e4m3fn)
-    scales = create_per_token_group_quant_fp8_output_scale(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +52/-8; `python/sglang/srt/models/deepseek_v4_mhc.py` modified +11/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46229 - [Perf] dsv41: Translate SWA locations once per prefill graph step

- 链接: https://github.com/sgl-project/sglang/pull/46229
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `54df642fe663`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+41/-4，可读 patch 114 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-0 (20 lines); hunks: -3151,6 +3151,13 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; -3171,6 +3178,13 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; symbols: init_forward_metadata_for_breakable_cuda_graph_capture, _prefill_graph_translates_swa_loc, _prefill_graph_context_width, prepare_forward_metadata_for_breakable_cuda_graph_replay，涉及 `init_forward_metadata_for_breakable_cuda_graph_capture, _prefill_graph_translates_swa_loc, _prefill_graph_context_width`；`python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +3/-2 (5 lines); hunks: -497,7 +497,9 @@ def run_in_prefill_graph(; -515,7 +517,6 @@ def _bridge_outputs(; symbols: run_in_prefill_graph, _bridge_outputs，涉及 `run_in_prefill_graph, _bridge_outputs`；`test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +1/-0 (1 lines); hunks: -290,6 +290,7 @@ def build_tail(forward_batch, max_seq_len):; symbols: build_tail，涉及 `build_tail`；`test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +17/-2 (19 lines); hunks: -653,13 +653,19 @@ def test_backend_replay_keeps_captured_metadata_active(self):; -672,7 +678,11 @@ def fake_build_forward_metadata(; symbols: test_backend_replay_keeps_captured_metadata_active, fake_build_forward_metadata，涉及 `test_backend_replay_keeps_captured_metadata_active, fake_build_forward_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-0 (20 lines); hunks: -3151,6 +3151,13 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; -3171,6 +3178,13 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(; symbols: init_forward_metadata_for_breakable_cuda_graph_capture, _prefill_graph_translates_swa_loc, _prefill_graph_context_width, prepare_forward_metadata_for_breakable_cuda_graph_replay
  - `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +3/-2 (5 lines); hunks: -497,7 +497,9 @@ def run_in_prefill_graph(; -515,7 +517,6 @@ def _bridge_outputs(; symbols: run_in_prefill_graph, _bridge_outputs
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +1/-0 (1 lines); hunks: -290,6 +290,7 @@ def build_tail(forward_batch, max_seq_len):; symbols: build_tail
  - `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +17/-2 (19 lines); hunks: -653,13 +653,19 @@ def test_backend_replay_keeps_captured_metadata_active(self):; -672,7 +678,11 @@ def fake_build_forward_metadata(; symbols: test_backend_replay_keeps_captured_metadata_active, fake_build_forward_metadata
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -3151,6 +3151,13 @@ def init_forward_metadata_for_breakable_cuda_graph_capture(
+        if self._prefill_graph_translates_swa_loc(self.forward_metadata):
+            # Every layer's store reads this buffer; replay refreshes it in place.
+            self.forward_metadata.core_attn_metadata.swa_out_cache_loc = (
+                self.token_to_kv_pool.translate_loc_from_full_to_swa(
+                    forward_batch.out_cache_loc
+                ).to(torch.int32)
diff -- python/sglang/srt/models/deepseek_v4_replay_tail.py
@@ -497,7 +497,9 @@ def run_in_prefill_graph(
-        """Block-sized bridge views of the tail rows; rows past the tail are zero."""
+        """Block-sized bridge views of the tail rows. Rows past the tail hold stale
+        values, which reach only rows that _scatter_tail_rows and the
+        real_rows_count cut drop."""
@@ -515,7 +517,6 @@ def _bridge_outputs(
-            view[t.shape[0] :].zero_()
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -290,6 +290,7 @@ def build_tail(forward_batch, max_seq_len):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-0; `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +3/-2
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +1/-0; `test/registered/attention/unittests/dsv4/test_deepseek_v4.py` modified +17/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46230 - [Perf] dsv41: Use the fused ratio-2 compressor in the prefill graph

- 链接: https://github.com/sgl-project/sglang/pull/46230
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `7d996300b98e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+51/-17，可读 patch 141 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +51/-17 (68 lines); hunks: -63,6 +63,7; -303,10 +304,13 @@ def put(name, value):; symbols: put, DSV4Metadata, refresh_for_breakable_cuda_graph_replay_, create，涉及 `put, DSV4Metadata, refresh_for_breakable_cuda_graph_replay_`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +51/-17 (68 lines); hunks: -63,6 +63,7; -303,10 +304,13 @@ def put(name, value):; symbols: put, DSV4Metadata, refresh_for_breakable_cuda_graph_replay_, create
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -63,6 +63,7 @@
+    fused_low_ratio_compress_supported,
@@ -303,10 +304,13 @@ def put(name, value):
-        kv, score = layer.compressor.project(x[:real])
-        put("kv", kv)
-        if score is not None:
-            put("score", score)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +51/-17
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46243 - [Feat] rust: Render DeepSeek-V4/V4.1 prompts with deepseek-recipe in sglang-processor and sgl-router

- 链接: https://github.com/sgl-project/sglang/pull/46243
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-processor/src/render/models/deepseek_v4.rs`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json`, `rust/sglang-processor/tests/fixtures/parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/parity/deepseek-v4.1-flash.json`；关联提交 `1406ffda099f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 34 个文件，+1897/-1394，可读 patch 4620 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +398/-451 (849 lines); hunks: -1,112 +1,194; -125,421 +207,286 @@ pub(crate) fn thinking(request: &Value, defaults: &HashM...；`rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +203/-136 (339 lines); hunks: -1538,7 +1538,15; -1620,7 +1628,15；`rust/sglang-processor/tests/fixtures/parity/deepseek-v4-flash-0731.json` modified +29/-28 (57 lines); hunks: -1,43 +1,44；`rust/sglang-processor/tests/fixtures/parity/deepseek-v4.1-flash.json` modified +22/-21 (43 lines); hunks: -3,21 +3,21; -27,14 +27,14。
- 代码 diff 细节:
  - `rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +398/-451 (849 lines); hunks: -1,112 +1,194; -125,421 +207,286 @@ pub(crate) fn thinking(request: &Value, defaults: &HashM...
  - `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +203/-136 (339 lines); hunks: -1538,7 +1538,15; -1620,7 +1628,15
  - `rust/sglang-processor/tests/fixtures/parity/deepseek-v4-flash-0731.json` modified +29/-28 (57 lines); hunks: -1,43 +1,44
  - `rust/sglang-processor/tests/fixtures/parity/deepseek-v4.1-flash.json` modified +22/-21 (43 lines); hunks: -3,21 +3,21; -27,14 +27,14
  - `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` modified +6/-2 (8 lines); hunks: -1288,7 +1288,7; -1344,7 +1344,11
- 关键代码摘录:

```diff
diff -- rust/sglang-processor/src/render/models/deepseek_v4.rs
@@ -1,112 +1,194 @@
-//! DeepSeek-V4 prompts as SGLang's `serving_chat.py` builds them, on Dynamo's V4 encoder.
+//! DeepSeek-V4 and V4.1 prompts through deepseek-recipe, as SGLang's
+//! `serving_deepseek_recipe.py` and `parser/deepseek_recipe_renderer.py` build them.
+use std::ops::Range;
-use dynamo_renderer::deepseek::v4::{self, ReasoningEffort, ThinkingMode};
-use serde::de::IgnoredAny;
diff -- rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json
@@ -1538,7 +1538,15 @@
-        "input_ids": [0, 128803, 3085, 344, 223, 1002, 982, 223, 1349, 33, 9361, 24752, 16, 128804, 128821],
+        "input_ids": [
+          0, 77666, 288, 9504, 482, 28, 65174, 8173, 418, 1119, 102810, 23463, 603, 3476, 74366,
+          366, 1855, 15146, 295, 782, 6892, 305, 98919, 107029, 270, 3295, 304, 19727, 270, 4798,
+          4776, 14, 127468, 5505, 30181, 288, 782, 14188, 2765, 710, 3283, 20829, 14, 9449, 4599,
+          14, 305, 101818, 21805, 603, 2700, 19894, 367, 5085, 798, 782, 5221, 111618, 1699, 14,
diff -- rust/sglang-processor/tests/fixtures/parity/deepseek-v4-flash-0731.json
@@ -1,43 +1,44 @@
```

- 提取文件（未人工审阅）:
  - runtime: `rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +398/-451
  - tests: `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +203/-136; `rust/sglang-processor/tests/fixtures/parity/deepseek-v4-flash-0731.json` modified +29/-28; `rust/sglang-processor/tests/fixtures/parity/deepseek-v4.1-flash.json` modified +22/-21; `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` modified +6/-2
- 验证与风险: 选中的变更文件包含测试 `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/parity/deepseek-v4.1-flash.json`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46236 - [Fix] [AMD] dsv4.1: Fix the V4.1 k-norm-rope store build on ROCm 10

- 链接: https://github.com/sgl-project/sglang/pull/46236
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh`；关联提交 `5b0be031e7a4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+14/-4，可读 patch 46 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +11/-2 (13 lines); hunks: -444,6 +444,15 @@ constexpr uint32_t kFusedKV41WarpsPerCTA = 4;; -510,7 +519,7 @@ __global__ __launch_bounds__(kFusedKV41WarpsPerCTA* device::...。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +11/-2 (13 lines); hunks: -444,6 +444,15 @@ constexpr uint32_t kFusedKV41WarpsPerCTA = 4;; -510,7 +519,7 @@ __global__ __launch_bounds__(kFusedKV41WarpsPerCTA* device::...
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh
@@ -444,6 +444,15 @@ constexpr uint32_t kFusedKV41WarpsPerCTA = 4;
+// HIP's __shfl_xor_sync traps if a masked lane has returned, and a returned warp idles half a wave64
+SGL_DEVICE float shfl_xor_in_warp(float value, uint32_t lane_mask) {
+#ifndef USE_ROCM
+  return __shfl_xor_sync(0xffffffffu, value, lane_mask);
+#else
+  return __shfl_xor(value, lane_mask);
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh` modified +11/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46399 - [Refactor] dsv41: Write the candidate table into caller-held prefill graph buffers

- 链接: https://github.com/sgl-project/sglang/pull/46399
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `e8019014b078`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+54/-41，可读 patch 176 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-14 (34 lines); hunks: -121,7 +121,6; -319,10 +318,10 @@ def put(name, value):; symbols: put, _prefill_graph_full_topk, forward_low_ratio_sources, _prefill_graph_seq_limit，涉及 `put, _prefill_graph_full_topk, forward_low_ratio_sources`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-14 (34 lines); hunks: -121,7 +121,6; -319,10 +318,10 @@ def put(name, value):; symbols: put, _prefill_graph_full_topk, forward_low_ratio_sources, _prefill_graph_seq_limit
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -121,7 +121,6 @@
-    is_capturing,
@@ -319,10 +318,10 @@ def put(name, value):
-def _prefill_graph_full_topk(layer, x, q_lora, pos):
+def _prefill_graph_full_topk(layer, x, q_lora, pos, table):
-    return get_attn_backend()._prefill_graph_full_topk_break(
-        layer, x, q_lora, pos, forward_batch
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +20/-14
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46263 - [Perf] [NVIDIA] deepseek-v4.1: Default aggregated servers to MegaAttention only when each rank holds 64 query heads

- 链接: https://github.com/sgl-project/sglang/pull/46263
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `655c2cdd6411`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+23/-3，可读 patch 61 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +19/-1 (20 lines); hunks: -17,7 +17,11; -26,6 +30,18; symbols: _attention_is_tensor_parallel, _default_dsv4_attention_backend，涉及 `_attention_is_tensor_parallel, _default_dsv4_attention_backend`；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -202,7 +202,7 @@ What to expect:。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +19/-1 (20 lines); hunks: -17,7 +17,11; -26,6 +30,18; symbols: _attention_is_tensor_parallel, _default_dsv4_attention_backend
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -202,7 +202,7 @@ What to expect:
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -17,7 +17,11 @@
-from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
+from sglang.srt.runtime_context import (
+    attn_dp_enabled_of,
+    derive_attn_tp_size,
+    get_platform,
+)
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -202,7 +202,7 @@ What to expect:
-Both roles run MegaAttention (`--dsv4-attn-backend flashmla_mega`) by default on SM100/SM103, as a single server does. Prefill and decode must store KV in the same layout, so they
+Both roles run MegaAttention (`--dsv4-attn-backend flashmla_mega`) by default on SM100/SM103, whatever their attention TP size. Prefill and decode must store KV in the same layout
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +19/-1
  - docs: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46530 - [Refactor] dsv41: Write engram hash ids and embeddings into caller-allocated prefill graph outputs

- 链接: https://github.com/sgl-project/sglang/pull/46530
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `52a6f7049f99`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+28/-21，可读 patch 134 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +6/-5 (11 lines); hunks: -926,10 +926,12 @@ def deepseek_v4_write_tail_source_kv(layer, x, positions)...; -3971,9 +3973,8 @@ def _forward_layers_hc_pre_from_prev(; symbols: deepseek_v4_write_tail_source_kv, deepseek_v4_engram_hash_ids, _forward_layers_hc_pre_from_prev，涉及 `deepseek_v4_write_tail_source_kv, deepseek_v4_engram_hash_ids, _forward_layers_hc_pre_from_prev`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +6/-5 (11 lines); hunks: -926,10 +926,12 @@ def deepseek_v4_write_tail_source_kv(layer, x, positions)...; -3971,9 +3973,8 @@ def _forward_layers_hc_pre_from_prev(; symbols: deepseek_v4_write_tail_source_kv, deepseek_v4_engram_hash_ids, _forward_layers_hc_pre_from_prev
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -926,10 +926,12 @@ def deepseek_v4_write_tail_source_kv(layer, x, positions) -> None:
-def deepseek_v4_engram_hash_ids(hasher, input_ids: torch.Tensor) -> torch.Tensor:
+def deepseek_v4_engram_hash_ids(
+    hasher, input_ids: torch.Tensor, out: torch.Tensor
+) -> None:
-    return hasher(input_ids, forward_batch)
+    out.copy_(hasher(input_ids, forward_batch))
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +6/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46481 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/46481
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`, `test/registered/cp/test_deepseek_v4_flash_fp4_b200_cp.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_h200.py` 等 16 个文件；关联提交 `fb40bdcff3b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1142 个文件，+1170/-1170，可读 patch 10330 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7；`test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py` modified +1/-1 (2 lines); hunks: -19,7 +19,7；`test/registered/e2e/models/test_deepseek_v4_flash_fp4_h200.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7; symbols: _flashinfer_has_sm90_cutlass_mxfp4，涉及 `_flashinfer_has_sm90_cutlass_mxfp4`；`test/registered/e2e/models/test_deepseek_v4_flash_fp4_megamoe_b200.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7
  - `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py` modified +1/-1 (2 lines); hunks: -19,7 +19,7
  - `test/registered/e2e/models/test_deepseek_v4_flash_fp4_h200.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7; symbols: _flashinfer_has_sm90_cutlass_mxfp4
  - `test/registered/e2e/models/test_deepseek_v4_flash_fp4_megamoe_b200.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7
  - `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +1/-1 (2 lines); hunks: -20,7 +20,7
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py
@@ -22,7 +22,7 @@
-register_cuda_ci(est_time=624, stage="base-c", runner_config="4-gpu-b200")
+register_cuda_ci(est_time=472, stage="base-c", runner_config="4-gpu-b200")
diff -- test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py
@@ -19,7 +19,7 @@
-register_cuda_ci(est_time=500, stage="base-c", runner_config="4-gpu-b200")
+register_cuda_ci(est_time=184, stage="base-c", runner_config="4-gpu-b200")
diff -- test/registered/e2e/models/test_deepseek_v4_flash_fp4_h200.py
@@ -24,7 +24,7 @@
-register_cuda_ci(est_time=722, stage="base-c", runner_config="8-gpu-h200")
+register_cuda_ci(est_time=389, stage="base-c", runner_config="8-gpu-h200")
diff -- test/registered/e2e/models/test_deepseek_v4_flash_fp4_megamoe_b200.py
@@ -21,7 +21,7 @@
-register_cuda_ci(est_time=283, stage="extra-b", runner_config="4-gpu-b200")
+register_cuda_ci(est_time=265, stage="extra-b", runner_config="4-gpu-b200")
diff -- test/registered/unit/function_call/test_deepseekv41_detector.py
@@ -20,7 +20,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v4_flash_fp4_h200.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v4_flash_fp4_megamoe_b200.py` modified +1/-1; `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +1/-1; `test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_h200.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_megamoe_b200.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46893 - [Feat] dsv41: Choose where Engram tables live with `--engram-config`

- 链接: https://github.com/sgl-project/sglang/pull/46893
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/test/dsv41_flash_common.py`, `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`；关联提交 `90a733941999`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+278/-65，可读 patch 584 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +1/-4 (5 lines); hunks: -388,10 +388,7 @@ def _engram_table(rows):; symbols: _engram_table，涉及 `_engram_table`；`python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +66/-0 (66 lines); hunks: -1,8 +1,16; -60,6 +68,63 @@ def _default_dsv4_attention_backend(server_args: ServerArgs)...; symbols: _default_dsv4_attention_backend, _engram_config_from_env, _resolve_engram_config, apply_deepseek_v4_defaults，涉及 `_default_dsv4_attention_backend, _engram_config_from_env, _resolve_engram_config`；`python/sglang/test/dsv41_flash_common.py` modified +5/-4 (9 lines); hunks: -6,7 +6,7; -54,8 +54,6 @@ class DSV41FlashAccuracyMixin(GSM8KMixin):; symbols: DSV41FlashAccuracyMixin, setUpClass，涉及 `DSV41FlashAccuracyMixin, setUpClass`；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +3/-5 (8 lines); hunks: -103,7 +103,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/dee...; -247,8 +247,6 @@ The braced values in the command follow concurrency:。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +1/-4 (5 lines); hunks: -388,10 +388,7 @@ def _engram_table(rows):; symbols: _engram_table
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +66/-0 (66 lines); hunks: -1,8 +1,16; -60,6 +68,63 @@ def _default_dsv4_attention_backend(server_args: ServerArgs)...; symbols: _default_dsv4_attention_backend, _engram_config_from_env, _resolve_engram_config, apply_deepseek_v4_defaults
  - `python/sglang/test/dsv41_flash_common.py` modified +5/-4 (9 lines); hunks: -6,7 +6,7; -54,8 +54,6 @@ class DSV41FlashAccuracyMixin(GSM8KMixin):; symbols: DSV41FlashAccuracyMixin, setUpClass
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +3/-5 (8 lines); hunks: -103,7 +103,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/dee...; -247,8 +247,6 @@ The braced values in the command follow concurrency:
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v4_amd_tp4.py
@@ -388,10 +388,7 @@ def _engram_table(rows):
-    with (
-        envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.override(False),
-        torch.device("cuda"),
-    ):
+    with torch.device("cuda"):
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -1,8 +1,16 @@
+import dataclasses
+import json
+from sglang.srt.arg_groups.engram_config import (
+    EngramConfig,
+    EngramLookup,
+    EngramPlacement,
diff -- python/sglang/test/dsv41_flash_common.py
@@ -6,7 +6,7 @@
-(SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE). The two engram tables are ~189 GiB in FP8
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +1/-4; `python/sglang/test/dsv41_flash_common.py` modified +5/-4
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +66/-0
  - docs: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +3/-5
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`, `python/sglang/test/dsv41_flash_common.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46917 - [Perf] dsv41: Pick the Engram DP lookup collective automatically

- 链接: https://github.com/sgl-project/sglang/pull/46917
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `e35b5bc42931`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+143/-13，可读 patch 267 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +15/-0 (15 lines); hunks: -10,6 +10,7; -116,6 +117,20 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; symbols: _resolve_engram_config，涉及 `_resolve_engram_config`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +15/-0 (15 lines); hunks: -10,6 +10,7; -116,6 +117,20 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; symbols: _resolve_engram_config
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -10,6 +10,7 @@
+    cols_per_rank,
@@ -116,6 +117,20 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:
+    if config.lookup in (EngramLookup.REDUCE_SCATTER, EngramLookup.ALL_TO_ALL) and (
+        cfg.attn_dp_size <= 1 or not get_platform().is_cuda
+    ):
+        raise ValueError(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +15/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42457 - [Feat] [AMD] mori: Allow MoRI for DeepSeek-V4.1 DSpark PD

- 链接: https://github.com/sgl-project/sglang/pull/42457
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `b85d6a8893d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-3，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-3 (6 lines); hunks: -297,16 +297,16 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-3 (6 lines); hunks: -297,16 +297,16 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -297,16 +297,16 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-            or cfg.disaggregation_transfer_backend not in ("mooncake", "nixl")
+            or cfg.disaggregation_transfer_backend not in ("mooncake", "nixl", "mori")
-                "DeepSeek-V4.1 DSpark PD requires static verify, Mooncake or NIXL, "
-                "DCP=1, and CP=1 on decode. Prefill CP requires "
+                "DeepSeek-V4.1 DSpark PD requires static verify, Mooncake, NIXL, "
+                "or MoRI, DCP=1, and CP=1 on decode. Prefill CP requires "
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46955 - [Perf] dsv41: Use the Engram all-to-all lookup for decode and CUDA graphs

- 链接: https://github.com/sgl-project/sglang/pull/46955
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `1825a09dbb25`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+116/-53，可读 patch 250 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-1 (4 lines); hunks: -95,7 +95,9 @@ def _engram_config_from_env(cfg) -> EngramConfig:; symbols: _engram_config_from_env, _resolve_engram_config，涉及 `_engram_config_from_env, _resolve_engram_config`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-1 (4 lines); hunks: -95,7 +95,9 @@ def _engram_config_from_env(cfg) -> EngramConfig:; symbols: _engram_config_from_env, _resolve_engram_config
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -95,7 +95,9 @@ def _engram_config_from_env(cfg) -> EngramConfig:
-    """The only producer of the engram_config the Engram layers read."""
+    """Validate --engram-config and declare it. A `lookup` of `auto` stays as is:
+    the layers resolve it at model construction (`resolve_engram_config`), once the
+    parallel layout and the GPUs are known."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44465 - [Perf] [AMD] dsv41: Drop the per-step whole-vocab gather of draft logits via sharded accept

- 链接: https://github.com/sgl-project/sglang/pull/44465
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4_dspark.py`；关联提交 `bd1eb0bb899b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+418/-24，可读 patch 725 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_dspark.py` modified +3/-1 (4 lines); hunks: -490,7 +490,9 @@ def configure_tp_shard(self, *, lm_head: nn.Module) -> None:; symbols: configure_tp_shard, get_prev_embeddings，涉及 `configure_tp_shard, get_prev_embeddings`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +3/-1 (4 lines); hunks: -490,7 +490,9 @@ def configure_tp_shard(self, *, lm_head: nn.Module) -> None:; symbols: configure_tp_shard, get_prev_embeddings
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -490,7 +490,9 @@ def configure_tp_shard(self, *, lm_head: nn.Module) -> None:
-            start=self._tp_shard.org_vocab_start, gather=vocab_gather
+            start=self._tp_shard.org_vocab_start,
+            width=self._tp_shard.org_vocab_end - self._tp_shard.org_vocab_start,
+            gather=vocab_gather,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_dspark.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46780 - [Feat] rust: Parse DeepSeek-V4/V4.1 output with deepseek-recipe

- 链接: https://github.com/sgl-project/sglang/pull/46780
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-processor/src/render/models/deepseek_v4.rs`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json`；关联提交 `3abe1c85273e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 35 个文件，+1837/-2532，可读 patch 5317 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/sglang-processor/src/tool_call/models/deepseek_v4.rs` deleted +0/-288 (288 lines); hunks: -1,288 +0,0；`rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +126/-43 (169 lines); hunks: -3,9 +3,10; -14,7 +15,7 @@ use dynamo_renderer::{RenderedPrompt, RenderedSegment};；`rust/sglang-processor/src/think/models/deepseek_v4.rs` deleted +0/-18 (18 lines); hunks: -1,18 +0,0；`rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` modified +120/-67 (187 lines); hunks: -1311,12 +1311,12; -1459,7 +1459,7。
- 代码 diff 细节:
  - `rust/sglang-processor/src/tool_call/models/deepseek_v4.rs` deleted +0/-288 (288 lines); hunks: -1,288 +0,0
  - `rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +126/-43 (169 lines); hunks: -3,9 +3,10; -14,7 +15,7 @@ use dynamo_renderer::{RenderedPrompt, RenderedSegment};
  - `rust/sglang-processor/src/think/models/deepseek_v4.rs` deleted +0/-18 (18 lines); hunks: -1,18 +0,0
  - `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` modified +120/-67 (187 lines); hunks: -1311,12 +1311,12; -1459,7 +1459,7
  - `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +106/-59 (165 lines); hunks: -2455,7 +2455,7; -2658,16 +2658,15
- 关键代码摘录:

```diff
diff -- rust/sglang-processor/src/tool_call/models/deepseek_v4.rs
@@ -1,288 +0,0 @@
-//! DeepSeek-V4 and V4.1 (`DeepSeekV4Detector` and `DeepSeekV41Detector` in
-//! `function_call/deepseekv4_detector.py` and `deepseekv41_detector.py`):
-//! SGLang's DSML detector (`deepseekv32_detector.py`), with
-//! `FunctionCallParser`'s wrapping.
-//!
-//! Arguments JSON round-trips as Python's would, except integers beyond 64 bits,
diff -- rust/sglang-processor/src/render/models/deepseek_v4.rs
@@ -3,9 +3,10 @@
+use std::sync::Arc;
-use deepseek_recipe::request::{ConversionOptions, ProtocolRequest};
+use deepseek_recipe::request::{ConversationRequest, ConversionOptions, ProtocolRequest};
@@ -14,7 +15,7 @@ use dynamo_renderer::{RenderedPrompt, RenderedSegment};
-use super::pydantic_dump::{function_dump, pydantic_bool};
+use super::pydantic_dump::{continues_final_message, function_dump, pydantic_bool};
diff -- rust/sglang-processor/src/think/models/deepseek_v4.rs
@@ -1,18 +0,0 @@
```

- 提取文件（未人工审阅）:
  - runtime: `rust/sglang-processor/src/tool_call/models/deepseek_v4.rs` deleted +0/-288; `rust/sglang-processor/src/render/models/deepseek_v4.rs` modified +126/-43; `rust/sglang-processor/src/think/models/deepseek_v4.rs` deleted +0/-18
  - tests: `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` modified +120/-67; `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +106/-59
- 验证与风险: 选中的变更文件包含测试 `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46677 - [Perf] [AMD] dsv4.1: Wire up 32x32-block fp8 wo_a GEMM

- 链接: https://github.com/sgl-project/sglang/pull/46677
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py`；关联提交 `2b11736be172`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+283/-42，可读 patch 512 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py` modified +107/-34 (141 lines); hunks: -13,14 +13,20; -42,8 +48,10; symbols: is_wo_a_fp8_mxscale_supported, is_wo_a_fp8_block32_supported, is_wo_a_fp8_fused_invrope_supported, wo_a_fp8_block，涉及 `is_wo_a_fp8_mxscale_supported, is_wo_a_fp8_block32_supported, is_wo_a_fp8_fused_invrope_supported`；`test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py` added +141/-0 (141 lines); hunks: -0,0 +1,141; symbols: _block_fp8, _dequant, TestWoAFp8Gfx950, setUpClass，涉及 `_block_fp8, _dequant, TestWoAFp8Gfx950`；`python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +21/-0 (21 lines); hunks: -22,6 +22,11; -45,6 +50,11 @@ def init_mqa_layer(attn, quant_config) -> None:; symbols: init_mqa_layer, wo_a_emits_fp8_grid, wo_a_split_k_allowed, wo_a_fp8_block32_enabled，涉及 `init_mqa_layer, wo_a_emits_fp8_grid, wo_a_split_k_allowed`；`python/sglang/srt/models/deepseek_v4.py` modified +10/-7 (17 lines); hunks: -279,11 +279,13 @@ def get_mhc_ops() -> MhcOps:; -993,8 +995,9 @@ def deepseek_v4_exit_late_layer_tail() -> None:; symbols: get_mhc_ops, wo_a_fp8_gemm_enabled, deepseek_v4_exit_late_layer_tail, MqaAttentionBase，涉及 `get_mhc_ops, wo_a_fp8_gemm_enabled, deepseek_v4_exit_late_layer_tail`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py` modified +107/-34 (141 lines); hunks: -13,14 +13,20; -42,8 +48,10; symbols: is_wo_a_fp8_mxscale_supported, is_wo_a_fp8_block32_supported, is_wo_a_fp8_fused_invrope_supported, wo_a_fp8_block
  - `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py` added +141/-0 (141 lines); hunks: -0,0 +1,141; symbols: _block_fp8, _dequant, TestWoAFp8Gfx950, setUpClass
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +21/-0 (21 lines); hunks: -22,6 +22,11; -45,6 +50,11 @@ def init_mqa_layer(attn, quant_config) -> None:; symbols: init_mqa_layer, wo_a_emits_fp8_grid, wo_a_split_k_allowed, wo_a_fp8_block32_enabled
  - `python/sglang/srt/models/deepseek_v4.py` modified +10/-7 (17 lines); hunks: -279,11 +279,13 @@ def get_mhc_ops() -> MhcOps:; -993,8 +995,9 @@ def deepseek_v4_exit_late_layer_tail() -> None:; symbols: get_mhc_ops, wo_a_fp8_gemm_enabled, deepseek_v4_exit_late_layer_tail, MqaAttentionBase
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +4/-1 (5 lines); hunks: -1021,7 +1021,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py
@@ -13,14 +13,20 @@
-Shapes per attention-TP rank, with ``G`` local o-groups and 128-wide blocks::
+Shapes per attention-TP rank, with ``G`` local o-groups and ``B``-wide blocks, ``B`` the
+checkpoint's weight block (128 for DeepSeek-V4, 32 for V4.1)::
-    act scale   o_s     [T, G, D/128]     uint8 e8m0 (per token-group)
+    act scale   o_s     [T, G, D/B]       uint8 e8m0 (per token-group)
-    wgt scale   wo_a_s  [G, R/128, D/128] uint8 e8m0
diff -- test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py
@@ -0,0 +1,141 @@
+"""DeepSeek-V4 / V4.1 fp8 wo_a on gfx950: the 32x32-block (V4.1) weight keeps its checkpoint fp8
+codes in the preshuffled layout, its GEMM matches an fp64 product of the quantized operands, the
+fused inverse-RoPE front end agrees with the standalone one, and the 128x128 weight stays row-major."""
+import unittest
+import torch
+from sglang.srt.utils import is_gfx95_supported, is_hip
diff -- python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py
@@ -22,6 +22,11 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py` modified +107/-34; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +21/-0; `python/sglang/srt/models/deepseek_v4.py` modified +10/-7; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +4/-1
  - tests: `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py` added +141/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47619 - [CI] ci: Re-tier CUDA tests across base, extra, nightly, and weekly by importance

- 链接: https://github.com/sgl-project/sglang/pull/47619
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`；关联提交 `fa5580f6d0e9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 136 个文件，+211/-260，可读 patch 1479 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashDP2EP2DSpark，涉及 `TestDSV41FlashDP2EP2DSpark`；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashEncoderBoundedBCG，涉及 `TestDSV41FlashEncoderBoundedBCG`；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashTrtllmBoundedBCG，涉及 `TestDSV41FlashTrtllmBoundedBCG`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashDP2EP2DSpark
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashEncoderBoundedBCG
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashTrtllmBoundedBCG
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py
@@ -10,7 +10,7 @@
-register_cuda_ci(est_time=600, stage="base-c", runner_config="2-gpu-gb300")
+register_cuda_ci(est_time=600, stage="extra-b", runner_config="2-gpu-gb300")
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py
@@ -10,7 +10,7 @@
-register_cuda_ci(est_time=600, stage="base-c", runner_config="2-gpu-gb300")
+register_cuda_ci(est_time=600, stage="extra-b", runner_config="2-gpu-gb300")
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py
@@ -10,7 +10,7 @@
-register_cuda_ci(est_time=600, stage="base-c", runner_config="2-gpu-gb300")
+register_cuda_ci(est_time=600, stage="extra-b", runner_config="2-gpu-gb300")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46088 - [Perf] dsv41: Fuse decode mHC post, combine and RMSNorm into one kernel

- 链接: https://github.com/sgl-project/sglang/pull/46088
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh`, `python/sglang/srt/models/deepseek_v4_boundary.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `b0debe0a7aa8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+535/-0，可读 patch 605 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +51/-0 (51 lines); hunks: -30,10 +30,17; -245,6 +252,14 @@ class HcNextBoundary(NamedTuple):; symbols: HcNextBoundary, is_local_extend, is_deferred_finalize, make_boundary，涉及 `HcNextBoundary, is_local_extend, is_deferred_finalize`；`python/sglang/srt/models/deepseek_v4_boundary.py` modified +1/-0 (1 lines); hunks: -196,6 +196,7 @@ def next_boundary(self):; symbols: next_boundary, _after_post，涉及 `next_boundary, _after_post`；`python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` added +250/-0 (250 lines); hunks: -0,0 +1,250。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +51/-0 (51 lines); hunks: -30,10 +30,17; -245,6 +252,14 @@ class HcNextBoundary(NamedTuple):; symbols: HcNextBoundary, is_local_extend, is_deferred_finalize, make_boundary
  - `python/sglang/srt/models/deepseek_v4_boundary.py` modified +1/-0 (1 lines); hunks: -196,6 +196,7 @@ def next_boundary(self):; symbols: next_boundary, _after_post
  - `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` added +250/-0 (250 lines); hunks: -0,0 +1,250
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -30,10 +30,17 @@
+from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
+    MAX_ROWS as DECODE_POST_COMBINE_MAX_ROWS,
+)
+from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
+    mhc_post_combine_norm_decode,
+)
diff -- python/sglang/srt/models/deepseek_v4_boundary.py
@@ -196,6 +196,7 @@ def next_boundary(self):
+            extend=mhc.is_local_extend(self.batch),
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh
@@ -0,0 +1,250 @@
+// Decode/verify mHC post + next combine + RMSNorm (+ optional MXFP8 of the normed row).
+// One CTA per row; each thread owns kVPT 8-element vectors of the 5120 hidden columns.
+#pragma once
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.h>
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +51/-0; `python/sglang/srt/models/deepseek_v4_boundary.py` modified +1/-0; `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` added +250/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_boundary.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42968 - [Perf] DeepSeek-V4.1: Support indexer TP shard

- 链接: https://github.com/sgl-project/sglang/pull/42968
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`, `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py`；关联提交 `e33cd0c3a104`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+561/-29，可读 patch 856 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py` added +178/-0 (178 lines); hunks: -0,0 +1,178; symbols: IndexerInputSink, topk_prefill, publish_prefill, publish_prefill_graph，涉及 `IndexerInputSink, topk_prefill, publish_prefill`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +46/-1 (47 lines); hunks: -35,6 +35,9; -85,6 +88,7; symbols: _pad_rows, _prefill_graph_max_seq_len, _low_ratio_index_topk, _make_low_ratio_prefill_indexer_inputs，涉及 `_pad_rows, _prefill_graph_max_seq_len, _low_ratio_index_topk`；`python/sglang/srt/models/deepseek_v4.py` modified +4/-0 (4 lines); hunks: -1992,6 +1992,10 @@ def _forward_prepare_low_ratio_multi_stream(; symbols: _forward_prepare_low_ratio_multi_stream，涉及 `_forward_prepare_low_ratio_multi_stream`；`test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +170/-1 (171 lines); hunks: -1,7 +1,9; -10,6 +12,10; symbols: reference_blocks, publish_sparse, _CaptureShares，涉及 `reference_blocks, publish_sparse, _CaptureShares`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py` added +178/-0 (178 lines); hunks: -0,0 +1,178; symbols: IndexerInputSink, topk_prefill, publish_prefill, publish_prefill_graph
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +46/-1 (47 lines); hunks: -35,6 +35,9; -85,6 +88,7; symbols: _pad_rows, _prefill_graph_max_seq_len, _low_ratio_index_topk, _make_low_ratio_prefill_indexer_inputs
  - `python/sglang/srt/models/deepseek_v4.py` modified +4/-0 (4 lines); hunks: -1992,6 +1992,10 @@ def _forward_prepare_low_ratio_multi_stream(; symbols: _forward_prepare_low_ratio_multi_stream
  - `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +170/-1 (171 lines); hunks: -1,7 +1,9; -10,6 +12,10; symbols: reference_blocks, publish_sparse, _CaptureShares
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_dsv41_indexer_tp_shard.py
@@ -0,0 +1,178 @@
+"""Eager-only TP row sharding and query views for the V4.1 prefill indexer."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
+from sglang.kernels.ops.attention.dsv4.index_logits import (
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -35,6 +35,9 @@
+from sglang.kernels.ops.attention.dsv4.index_logits import (
+    flat_index_logits_row_alignment,
+)
@@ -85,6 +88,7 @@
+    RowShard,
@@ -1037,6 +1041,11 @@ def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch.Tensor:
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -1992,6 +1992,10 @@ def _forward_prepare_low_ratio_multi_stream(
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py` added +178/-0; `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +170/-1
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +46/-1; `python/sglang/srt/models/deepseek_v4.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47949 - [Perf] [NVIDIA] dsv41: Split small-batch decode mHC post-combine-norm rows over a CTA cluster

- 链接: https://github.com/sgl-project/sglang/pull/47949
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh`；关联提交 `e152f531d955`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+135/-50，可读 patch 346 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` modified +105/-41 (146 lines); hunks: -1,10 +1,12; -15,6 +17,33。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` modified +105/-41 (146 lines); hunks: -1,10 +1,12; -15,6 +17,33
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh
@@ -1,10 +1,12 @@
-// One CTA per row; each thread owns kVPT 8-element vectors of the 5120 hidden columns.
+// A row is split over a cluster of Split CTAs (blockIdx.x is the rank, blockIdx.y the row; Split 1 uses blockIdx.x);
+// each thread owns kVPT 8-element vectors of the 5120 hidden columns.
+#include <sgl_kernel/mbarrier.cuh>
@@ -15,6 +17,33 @@
+namespace device::ptx {
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` modified +105/-41
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- 链接: https://github.com/sgl-project/sglang/pull/47731
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py` 等 15 个文件；关联提交 `efdcb420c75e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 597 个文件，+1964/-2096，可读 patch 9318 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +4/-5 (9 lines); hunks: -113,21 +113,20；`python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +2/-5 (7 lines); hunks: -7,11 +7,7; -20,6 +16,7；`test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +2/-5 (7 lines); hunks: -20,11 +20,8；`test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +2/-2 (4 lines); hunks: -175,7 +175,7 @@ def _replay_fused_and_unfused(group, run, check, *, residual...; -264,7 +264,7 @@ def gate(x, *args, **kwargs):; symbols: _replay_fused_and_unfused, test_model_handoff_and_graph_replay, gate, test_moe_model_handoff，涉及 `_replay_fused_and_unfused, test_model_handoff_and_graph_replay, gate`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +4/-5 (9 lines); hunks: -113,21 +113,20
  - `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +2/-5 (7 lines); hunks: -7,11 +7,7; -20,6 +16,7
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +2/-5 (7 lines); hunks: -20,11 +20,8
  - `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +2/-2 (4 lines); hunks: -175,7 +175,7 @@ def _replay_fused_and_unfused(group, run, check, *, residual...; -264,7 +264,7 @@ def gate(x, *args, **kwargs):; symbols: _replay_fused_and_unfused, test_model_handoff_and_graph_replay, gate, test_moe_model_handoff
  - `test/registered/unit/models/test_deepseek_v4_boundary.py` modified +2/-2 (4 lines); hunks: -22,7 +22,7 @@ class TestHcConsumer(unittest.TestCase):; -108,7 +108,7 @@ class TestAttentionCompletion(unittest.TestCase):; symbols: TestHcConsumer, test_dspark_tap_hands_materialized_stream_to_next_layer, Layer, TestAttentionCompletion
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -113,21 +113,20 @@
-from sglang.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE, MultimodalInputs
+from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE
+from sglang.srt.managers.schedule_batch import MultimodalInputs
-from sglang.srt.model_executor.forward_batch_info import (
-    CaptureHiddenMode,
-    PPProxyTensors,
diff -- python/sglang/srt/multimodal/processors/deepseek_v41.py
@@ -7,11 +7,7 @@
-from sglang.srt.managers.schedule_batch import (
-    Modality,
-    MultimodalDataItem,
-    MultimodalProcessorOutput,
-)
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -20,11 +20,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +4/-5; `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +2/-5; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-2; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +2/-1; `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +1/-1
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +2/-5; `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +2/-2; `test/registered/unit/models/test_deepseek_v4_boundary.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`, `test/registered/unit/models/test_deepseek_v4_boundary.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48004 - [Refactor] mem_cache: Own state and fixed payloads in the KV storage plan and size from them

- 链接: https://github.com/sgl-project/sglang/pull/48004
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py`；关联提交 `18a879f847d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 96 个文件，+7932/-1648，可读 patch 13762 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +137/-37 (174 lines); hunks: -223,46 +223,148 @@ def _capturing() -> bool:; -284,16 +386,14 @@ def reset(self, slots):; symbols: _capturing, RequestWindow, __init__, PackedWindowView，涉及 `_capturing, RequestWindow, __init__`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +21/-36 (57 lines); hunks: -46,10 +46,8; -1194,6 +1192,7 @@ def __init__(; symbols: __init__, make_window_pool，涉及 `__init__, make_window_pool`；`test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py` modified +6/-19 (25 lines); hunks: -1,16 +1,16; -110,29 +110,16 @@ def test_commit_graph_refreshes_metadata(self):; symbols: test_commit_graph_refreshes_metadata, _check_commit, factory, metadata，涉及 `test_commit_graph_refreshes_metadata, _check_commit, factory`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +137/-37 (174 lines); hunks: -223,46 +223,148 @@ def _capturing() -> bool:; -284,16 +386,14 @@ def reset(self, slots):; symbols: _capturing, RequestWindow, __init__, PackedWindowView
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +21/-36 (57 lines); hunks: -46,10 +46,8; -1194,6 +1192,7 @@ def __init__(; symbols: __init__, make_window_pool
  - `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py` modified +6/-19 (25 lines); hunks: -1,16 +1,16; -110,29 +110,16 @@ def test_commit_graph_refreshes_metadata(self):; symbols: test_commit_graph_refreshes_metadata, _check_commit, factory, metadata
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -223,46 +223,148 @@ def _capturing() -> bool:
-class RequestWindow:
-    def __init__(
-        self,
-        pool_factory,
-        *,
-        num_slots,
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -46,10 +46,8 @@
-from sglang.srt.model_executor.cuda_graph_config import Backend
-from sglang.srt.utils.common import get_cuda_graph_max_batch_size
@@ -1194,6 +1192,7 @@ def __init__(
+        self.request_window_memory = None
@@ -1207,49 +1206,35 @@ def __init__(
-            from sglang.srt.mem_cache.dsv41_request_window import RequestWindow
diff -- test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py
@@ -1,16 +1,16 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +137/-37; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +21/-36
  - tests: `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py` modified +6/-19
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41294 - [Perf] [NVIDIA] dsv41: Use the fused low-ratio compressor on Hopper

- 链接: https://github.com/sgl-project/sglang/pull/41294
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py`；关联提交 `5481134403e0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+11/-13，可读 patch 89 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +4/-4 (8 lines); hunks: -99,14 +99,14 @@ def rope_tail(; symbols: rope_tail, fused_low_ratio_compress_supported, DeepseekV41Compressor，涉及 `rope_tail, fused_low_ratio_compress_supported, DeepseekV41Compressor`；`test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py` modified +2/-5 (7 lines); hunks: -8,11 +8,11; -319,7 +319,6 @@ def test_matches_the_unfused_chain(self):; symbols: test_matches_the_unfused_chain, test_pair_state_survives_the_next_decode_step, test_padded_rows_publish_nothing，涉及 `test_matches_the_unfused_chain, test_pair_state_survives_the_next_decode_step, test_padded_rows_publish_nothing`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +4/-4 (8 lines); hunks: -99,14 +99,14 @@ def rope_tail(; symbols: rope_tail, fused_low_ratio_compress_supported, DeepseekV41Compressor
  - `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py` modified +2/-5 (7 lines); hunks: -8,11 +8,11; -319,7 +319,6 @@ def test_matches_the_unfused_chain(self):; symbols: test_matches_the_unfused_chain, test_pair_state_survives_the_next_decode_step, test_padded_rows_publish_nothing
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -99,14 +99,14 @@ def rope_tail(
-    """The fused c1 / c2 / index-K decode kernels need sm100+ on CUDA (they pack fp4
-    with `cvt.rn.satfinite.e2m1x2`) or gfx950 on ROCm; the answer also fixes the
-    ratio-2 weight layout (`wkv_gate`, or `wkv` plus `wgate`)."""
+    """The fused c1 / c2 / index-K decode kernels need sm90+ on CUDA or gfx950 on
+    ROCm; the answer also fixes the ratio-2 weight layout (`wkv_gate`, or `wkv`
+    plus `wgate`)."""
diff -- test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py
@@ -8,11 +8,11 @@
-from sglang.srt.utils import is_hip
-from sglang.test.ci.ci_register import register_amd_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
+register_cuda_ci(est_time=25, stage="base-b", runner_config="1-gpu-large")
@@ -319,7 +319,6 @@ def test_matches_the_unfused_chain(self):
-    @unittest.skipUnless(is_hip(), "HIP fused pair-state writer")
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +4/-4
  - tests: `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py` modified +2/-5
- 验证与风险: 选中的变更文件包含测试 `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47683 - [Perf] [NVIDIA] gemm: Tiny GEMM as SIMT + mma.sync templates with batch-size dispatch

- 链接: https://github.com/sgl-project/sglang/pull/47683
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py`；关联提交 `b09bda75c89a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+1106/-867，可读 patch 2233 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +19/-19 (38 lines); hunks: -13,6 +13,7; -172,13 +173,21 @@ def pool_pairs(kv2: torch.Tensor, score2: torch.Tensor) ->...; symbols: pool_pairs, _small_weights_proj_max_m, _tiny_gemm_max_m, DeepseekV41Indexer，涉及 `pool_pairs, _small_weights_proj_max_m, _tiny_gemm_max_m`；`test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py` modified +4/-2 (6 lines); hunks: -123,9 +123,11 @@ def _build(n: int, ratio: int, seed: int):; symbols: _build, forward_wk，涉及 `_build, forward_wk`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +19/-19 (38 lines); hunks: -13,6 +13,7; -172,13 +173,21 @@ def pool_pairs(kv2: torch.Tensor, score2: torch.Tensor) ->...; symbols: pool_pairs, _small_weights_proj_max_m, _tiny_gemm_max_m, DeepseekV41Indexer
  - `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py` modified +4/-2 (6 lines); hunks: -123,9 +123,11 @@ def _build(n: int, ratio: int, seed: int):; symbols: _build, forward_wk
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -13,6 +13,7 @@
+from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
@@ -172,13 +173,21 @@ def pool_pairs(kv2: torch.Tensor, score2: torch.Tensor) -> torch.Tensor:
-def _small_weights_proj_max_m(n_heads: int, hidden_size: int) -> int:
+# Decode batches up to 32 rows take the tiny GEMM for the two shapes it was measured
+# on: weights_proj (32 heads x 5120) and wk (128 x 512).
+_TINY_GEMM_SHAPES = ((32, 5120), (128, 512))
diff -- test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py
@@ -123,9 +123,11 @@ def _build(n: int, ratio: int, seed: int):
+        # ROCm never takes the tiny GEMM for wk (_tiny_gemm_max_m returns -1).
+        wk_small_max_m=-1,
-    # The real method, bound to the stand-in: it reads only wk and
-    # index_head_dim, and it is what decides whether the in-tree GEMM serves wk.
+    # The real method, bound to the stand-in: it reads only wk, index_head_dim
+    # and wk_small_max_m, and it is what decides whether the in-tree GEMM serves wk.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +19/-19
  - tests: `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py` modified +4/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40421 - [Perf] [NVIDIA] deepseek-v4.1: Reuse dequantized compressed KV in PD CP prefill (7/N)

- 链接: https://github.com/sgl-project/sglang/pull/40421
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_shared_prefill_kv.py`；关联提交 `06c60f412ac3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+429/-41，可读 patch 580 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +82/-37 (119 lines); hunks: -1432,6 +1432,10 @@ def __init__(; -2989,17 +2993,30 @@ def _activate_request_window(self) -> None:; symbols: __init__, _activate_request_window, _use_sparse_prefill, _build_sparse_prefill_chunk_cache，涉及 `__init__, _activate_request_window, _use_sparse_prefill`；`test/registered/kernels/ops/attention/test_dsv41_shared_prefill_kv.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: test_shared_compressed_dequant_lifetime, dequant, make_cache, forward，涉及 `test_shared_compressed_dequant_lifetime, dequant, make_cache`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +82/-37 (119 lines); hunks: -1432,6 +1432,10 @@ def __init__(; -2989,17 +2993,30 @@ def _activate_request_window(self) -> None:; symbols: __init__, _activate_request_window, _use_sparse_prefill, _build_sparse_prefill_chunk_cache
  - `test/registered/kernels/ops/attention/test_dsv41_shared_prefill_kv.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: test_shared_compressed_dequant_lifetime, dequant, make_cache, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1432,6 +1432,10 @@ def __init__(
+        # Keep CP low-ratio prefixes intact across interleaved ratio/SWA layers.
+        self.shared_compressed_prefill_workspaces = {
+            ratio: SparsePrefillKVBuffer(self.device) for ratio in (1, 2)
+        }
@@ -2989,17 +2993,30 @@ def _activate_request_window(self) -> None:
-        # Shared with the snapshot hook, so no forward builds the cache after read-done.
diff -- test/registered/kernels/ops/attention/test_dsv41_shared_prefill_kv.py
@@ -0,0 +1,326 @@
+"""Shared compressed-KV workspace validity across layers and forwards."""
+import sys
+from types import SimpleNamespace as NS
+from unittest.mock import Mock, patch
+import pytest
+import torch
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +82/-37
  - tests: `test/registered/kernels/ops/attention/test_dsv41_shared_prefill_kv.py` added +326/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_dsv41_shared_prefill_kv.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48622 - [Perf] deepseek_v4: call the current DeepGEMM paged MQA API for DSv4.1 decode

- 链接: https://github.com/sgl-project/sglang/pull/48622
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `a99c1a851e6e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+153/-30，可读 patch 421 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0 (3 lines); hunks: -36,6 +36,7; -1614,6 +1615,8 @@ def init_forward_metadata_indexer(; symbols: init_forward_metadata_indexer, init_forward_metadata_decode，涉及 `init_forward_metadata_indexer, init_forward_metadata_decode`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0 (3 lines); hunks: -36,6 +36,7; -1614,6 +1615,8 @@ def init_forward_metadata_indexer(; symbols: init_forward_metadata_indexer, init_forward_metadata_decode
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -36,6 +36,7 @@
+    deep_gemm_paged_varlen,
@@ -1614,6 +1615,8 @@ def init_forward_metadata_indexer(
+            # The dsv41 low-ratio indexers call deep_gemm_fp4_paged_mqa_logits.
+            deep_gemm_varlen=compress_ratio != 4 and deep_gemm_paged_varlen(),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42718 - [Fix] dsv41: Run DSpark compact verify by mapping packed verify tokens to their requests

- 链接: https://github.com/sgl-project/sglang/pull/42718
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `test/registered/kernels/ops/attention/dsv4/test_dsv41_compact_verify.py`；关联提交 `32b7b66572d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+298/-13，可读 patch 401 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +10/-0 (10 lines); hunks: -20,6 +20,7; -75,6 +76,15 @@ def token_req_indices(forward_batch, *, num_tokens=None) -> t...; symbols: token_req_indices，涉及 `token_req_indices`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +4/-4 (8 lines); hunks: -2616,10 +2616,10 @@ def init_forward_metadata_in_graph(self, forward_batch:...; symbols: init_forward_metadata_in_graph，涉及 `init_forward_metadata_in_graph`；`test/registered/kernels/ops/attention/dsv4/test_dsv41_compact_verify.py` added +232/-0 (232 lines); hunks: -0,0 +1,232; symbols: make_hasher, verify_batch, packed_layout, packed_inputs，涉及 `make_hasher, verify_batch, packed_layout`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +10/-0 (10 lines); hunks: -20,6 +20,7; -75,6 +76,15 @@ def token_req_indices(forward_batch, *, num_tokens=None) -> t...; symbols: token_req_indices
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +4/-4 (8 lines); hunks: -2616,10 +2616,10 @@ def init_forward_metadata_in_graph(self, forward_batch:...; symbols: init_forward_metadata_in_graph
  - `test/registered/kernels/ops/attention/dsv4/test_dsv41_compact_verify.py` added +232/-0 (232 lines); hunks: -0,0 +1,232; symbols: make_hasher, verify_batch, packed_layout, packed_inputs
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -20,6 +20,7 @@
+from sglang.srt.speculative.ragged_verify import ragged_verify_token_rows
@@ -75,6 +76,15 @@ def token_req_indices(forward_batch, *, num_tokens=None) -> torch.Tensor:
+        layout = forward_batch.ragged_verify_layout
+        if layout is not None:
+            # Tokens past qo_indptr[-1] take pool slot 0, like the padded rows of
+            # a dense verify graph.
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -2616,10 +2616,10 @@ def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
-            # Refresh low-ratio source metadata from the live decode inputs.
-            if (
-                metadata.core_metadata.low_ratios
-                and forward_batch.forward_mode.is_decode()
+            # Refresh low-ratio source metadata from the live decode or verify inputs.
+            if metadata.core_metadata.low_ratios and (
diff -- test/registered/kernels/ops/attention/dsv4/test_dsv41_compact_verify.py
@@ -0,0 +1,232 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +10/-0; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +4/-4
  - tests: `test/registered/kernels/ops/attention/dsv4/test_dsv41_compact_verify.py` added +232/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/dsv4/test_dsv41_compact_verify.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` 等 10 个文件；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +2/-2 (4 lines); hunks: -120,6 +120,8; -208,14 +210,12；`python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +2/-1 (3 lines); hunks: -21,8 +21,9; symbols: _fused_dsv41_kernels，涉及 `_fused_dsv41_kernels`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +2/-1 (3 lines); hunks: -33,6 +33,7; -76,7 +77,7；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1 (2 lines); hunks: -152,7 +152,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +2/-2 (4 lines); hunks: -120,6 +120,8; -208,14 +210,12
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +2/-1 (3 lines); hunks: -21,8 +21,9; symbols: _fused_dsv41_kernels
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +2/-1 (3 lines); hunks: -33,6 +33,7; -76,7 +77,7
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1 (2 lines); hunks: -152,7 +152,7
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -120,6 +120,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_pp_layers
@@ -208,14 +210,12 @@
-    add_prefix,
-    make_pp_layers,
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -21,8 +21,9 @@
+from sglang.srt.layers.utils.common import add_prefix
-from sglang.srt.utils import add_prefix, is_gfx95_supported
+from sglang.srt.utils import is_gfx95_supported
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -33,6 +33,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -76,7 +77,7 @@
-from sglang.srt.utils import add_prefix, is_npu
+from sglang.srt.utils import is_npu
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +2/-2; `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +2/-1; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +2/-1; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-1; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +1/-1; `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` modified +1/-1
  - tests: `test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48733 - [Perf] [NVIDIA] dsv41: Index-Q RoPE + fp4 pack runs one thread per fp4 block for prefill-sized calls

- 链接: https://github.com/sgl-project/sglang/pull/48733
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh`；关联提交 `085b0f879d46`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+245/-2，可读 patch 297 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` modified +168/-2 (170 lines); hunks: -2,6 +2,7; -106,9 +107,10 @@ SGL_DEVICE IndexPacked index_rope_quant_pack(fp32x2_t head,...。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` modified +168/-2 (170 lines); hunks: -2,6 +2,7; -106,9 +107,10 @@ SGL_DEVICE IndexPacked index_rope_quant_pack(fp32x2_t head,...
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh
@@ -2,6 +2,7 @@
+#include <sgl_kernel/runtime.cuh>
@@ -106,9 +107,10 @@ SGL_DEVICE IndexPacked index_rope_quant_pack(fp32x2_t head, fp32x2_t tail, fp32x
+  // The contraction is spelled out so `index_q_block_kernel` matches it bit for bit;
-  const auto rotated =
-      cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{tail.x * freq.x - tail.y * freq.y, tail.x * freq.y + tail.y * freq.x}));
+  const auto rotated = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh` modified +168/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/deepseek_v4/fp4_indexer_rope.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48980 - [Fix] deepseek-v4.1: Run attention on the real rows of an MLP-sync-padded extend

- 链接: https://github.com/sgl-project/sglang/pull/48980
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `c84071884945`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+122/-43，可读 patch 353 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +38/-7 (45 lines); hunks: -3,6 +3,7; -99,6 +100,10; symbols: _tail_rows, DSV4Metadata, core_metadata, init_forward_metadata_prefill，涉及 `_tail_rows, DSV4Metadata, core_metadata`；`python/sglang/srt/models/deepseek_v4.py` modified +41/-1 (42 lines); hunks: -65,6 +65,7; -74,6 +75,10; symbols: _forward_prepare, _forward_real_rows, forward, _scatter_tail_rows，涉及 `_forward_prepare, _forward_real_rows, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +38/-7 (45 lines); hunks: -3,6 +3,7; -99,6 +100,10; symbols: _tail_rows, DSV4Metadata, core_metadata, init_forward_metadata_prefill
  - `python/sglang/srt/models/deepseek_v4.py` modified +41/-1 (42 lines); hunks: -65,6 +65,7; -74,6 +75,10; symbols: _forward_prepare, _forward_real_rows, forward, _scatter_tail_rows
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -3,6 +3,7 @@
+from contextlib import nullcontext
@@ -99,6 +100,10 @@
+from sglang.srt.layers.attention.graph_utils import (
+    padded_extend_real_tokens,
+    real_rows_scope,
+)
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -65,6 +65,7 @@
+from sglang.srt.layers.attention.deepseek_v4_backend import DSV4Metadata
@@ -74,6 +75,10 @@
+from sglang.srt.layers.attention.graph_utils import (
+    pad_with_zero_rows,
+    real_rows_scope,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +38/-7; `python/sglang/srt/models/deepseek_v4.py` modified +41/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45534 - [Fix] [NVIDIA] DeepSeek-v4.1: scatter the replay tail before the prefill CP gather with DSpark

- 链接: https://github.com/sgl-project/sglang/pull/45534
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v4_cp_tail_scatter.py`；关联提交 `6de2991ceca9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+144/-8，可读 patch 188 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v4_cp_tail_scatter.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: _tail, TestScatterTailRows, test_zero_fills_rows_outside_the_tail, test_zero_fills_rows_before_a_contiguous_tail，涉及 `_tail, TestScatterTailRows, test_zero_fills_rows_outside_the_tail`；`python/sglang/srt/models/deepseek_v4.py` modified +52/-8 (60 lines); hunks: -3588,8 +3588,16 @@ def _gather_late_layer_ids(; -3598,14 +3606,39 @@ def _scatter_tail_rows(; symbols: _gather_late_layer_ids, _needs_cp_tail_scatter, _scatter_tail_rows, _finalize_dspark_aux，涉及 `_gather_late_layer_ids, _needs_cp_tail_scatter, _scatter_tail_rows`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v4_cp_tail_scatter.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: _tail, TestScatterTailRows, test_zero_fills_rows_outside_the_tail, test_zero_fills_rows_before_a_contiguous_tail
  - `python/sglang/srt/models/deepseek_v4.py` modified +52/-8 (60 lines); hunks: -3588,8 +3588,16 @@ def _gather_late_layer_ids(; -3598,14 +3606,39 @@ def _scatter_tail_rows(; symbols: _gather_late_layer_ids, _needs_cp_tail_scatter, _scatter_tail_rows, _finalize_dspark_aux
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v4_cp_tail_scatter.py
@@ -0,0 +1,92 @@
+import unittest
+from unittest import mock
+import torch
+from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
+from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
+from sglang.srt.models import deepseek_v4
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3588,8 +3588,16 @@ def _gather_late_layer_ids(
+def _needs_cp_tail_scatter(
+    tail: Optional[LateLayerTail], forward_batch: ForwardBatch
+) -> bool:
+    """CUDA prefill CP with a replay tail: the CP gather reads this rank's full
+    layout, so the tail rows go back even when DSpark captures."""
+    return _is_cuda and tail is not None and is_cp_active(forward_batch)
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v4_cp_tail_scatter.py` added +92/-0
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +52/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_cp_tail_scatter.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45807 - [Perf] [NVIDIA] deepseek-v4.1: Fuse BF16 prefill indexer score epilogue

- 链接: https://github.com/sgl-project/sglang/pull/45807
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`；关联提交 `94dc5bbf7779`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+312/-2，可读 patch 327 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +2/-2 (4 lines); hunks: -11,6 +11,7; -298,5 +299,4 @@ def scores(; symbols: scores，涉及 `scores`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +2/-2 (4 lines); hunks: -11,6 +11,7; -298,5 +299,4 @@ def scores(; symbols: scores
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -11,6 +11,7 @@
+from sglang.kernels.ops.attention.dsv4.index_score_reduce import reduce_head_scores
@@ -298,5 +299,4 @@ def scores(
-        s = (s.relu() * weights.unsqueeze(-1)).sum(dim=1)
-        return s.float()
+        return reduce_head_scores(s, weights)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47406 - [Fix] deepseek-v4.1: Fix bounded replay with CP and DSpark

- 链接: https://github.com/sgl-project/sglang/pull/47406
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_nextn.py`, `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`；关联提交 `656ac7b1d422`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+445/-13，可读 patch 527 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` added +372/-0 (372 lines); hunks: -0,0 +1,372; symbols: make_model, make_batch, make_tail, TestCpBoundedReplayOutput，涉及 `make_model, make_batch, make_tail`；`python/sglang/srt/models/deepseek_v4.py` modified +58/-13 (71 lines); hunks: -82,6 +82,7; -5043,26 +5044,74 @@ def forward(; symbols: forward, _get_dspark_prefill_tail, postprocess_cp_output, _postprocess_output，涉及 `forward, _get_dspark_prefill_tail, postprocess_cp_output`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0 (3 lines); hunks: -1004,6 +1004,8 @@ class LateLayerTail(msgspec.Struct, frozen=True):; -2085,6 +2087,7 @@ def _build_late_layer_tail_metadata(; symbols: LateLayerTail, _build_late_layer_tail_metadata，涉及 `LateLayerTail, _build_late_layer_tail_metadata`；`python/sglang/srt/models/deepseek_v4_nextn.py` modified +1/-0 (1 lines); hunks: -283,6 +283,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` added +372/-0 (372 lines); hunks: -0,0 +1,372; symbols: make_model, make_batch, make_tail, TestCpBoundedReplayOutput
  - `python/sglang/srt/models/deepseek_v4.py` modified +58/-13 (71 lines); hunks: -82,6 +82,7; -5043,26 +5044,74 @@ def forward(; symbols: forward, _get_dspark_prefill_tail, postprocess_cp_output, _postprocess_output
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0 (3 lines); hunks: -1004,6 +1004,8 @@ class LateLayerTail(msgspec.Struct, frozen=True):; -2085,6 +2087,7 @@ def _build_late_layer_tail_metadata(; symbols: LateLayerTail, _build_late_layer_tail_metadata
  - `python/sglang/srt/models/deepseek_v4_nextn.py` modified +1/-0 (1 lines); hunks: -283,6 +283,7 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +5/-0 (5 lines); hunks: -465,6 +465,11 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py
@@ -0,0 +1,372 @@
+"""CP bounded replay preserves compact global rows through logits and DSpark."""
+import contextlib
+import unittest
+from types import SimpleNamespace
+from unittest import mock
+import torch
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -82,6 +82,7 @@
+    cp_gather_after_forward,
@@ -5043,26 +5044,74 @@ def forward(
-        aux_hidden_states = None
-        if self.capture_aux_hidden_states:
-            hidden_states, aux_hidden_states = hidden_states
-        hidden_states, pre_hc_head = hidden_states
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1004,6 +1004,8 @@ class LateLayerTail(msgspec.Struct, frozen=True):
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` added +372/-0
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +58/-13; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +3/-0; `python/sglang/srt/models/deepseek_v4_nextn.py` modified +1/-0; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46062 - [Perf] [NVIDIA] deepseek-v4.1: Keep one zeroed MegaAttention packed-query buffer instead of zeroing it per layer

- 链接: https://github.com/sgl-project/sglang/pull/46062
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `480dcf4ec852`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+379/-8，可读 patch 448 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` modified +57/-5 (62 lines); hunks: -1,14 +1,20; -17,11 +23,30 @@ def interleave_query_rows(x: torch.Tensor, num_heads: int) -...; symbols: interleave_query_rows, pack_query, max_packed_query_rows, interleave_output_columns，涉及 `interleave_query_rows, pack_query, max_packed_query_rows`；`python/sglang/srt/models/deepseek_v4.py` modified +4/-1 (5 lines); hunks: -1637,7 +1637,10 @@ def _forward_mega(; symbols: _forward_mega，涉及 `_forward_mega`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` modified +57/-5 (62 lines); hunks: -1,14 +1,20; -17,11 +23,30 @@ def interleave_query_rows(x: torch.Tensor, num_heads: int) -...; symbols: interleave_query_rows, pack_query, max_packed_query_rows, interleave_output_columns
  - `python/sglang/srt/models/deepseek_v4.py` modified +4/-1 (5 lines); hunks: -1637,7 +1637,10 @@ def _forward_mega(; symbols: _forward_mega
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py
@@ -1,14 +1,20 @@
-from typing import Optional, Tuple
+from typing import TYPE_CHECKING, Optional, Tuple
+from sglang.srt.environ import envs
+from sglang.srt.runtime_context import get_disagg, get_exec, max_prefill_buffer_tokens
+from sglang.srt.utils.common import get_eager_max_batch_size
+if TYPE_CHECKING:
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -1637,7 +1637,10 @@ def _forward_mega(
-            q = pack_query(q, kernel_num_heads)
+            out = attn_backend.packed_query_buffer(
+                rows=q.shape[0], padded_heads=kernel_num_heads, dtype=q.dtype
+            )
+            q = pack_query(q, kernel_num_heads, out=out)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py` modified +57/-5; `python/sglang/srt/models/deepseek_v4.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_mega_backend.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47658 - [Perf] SM120: honour SGLANG_OPT_DEEPGEMM_HC_PRENORM for the DeepSeek-V4.1 compensated mhc projection

- 链接: https://github.com/sgl-project/sglang/pull/47658
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`；关联提交 `4fc912142ffc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+252/-4，可读 patch 286 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +9/-2 (11 lines); hunks: -3378,16 +3378,23 @@ def refresh_mhc_norm_weight_cache(self):; symbols: refresh_mhc_norm_weight_cache，涉及 `refresh_mhc_norm_weight_cache`；`python/sglang/srt/models/deepseek_v4_mhc.py` modified +3/-1 (4 lines); hunks: -379,7 +379,9 @@ def _mix_stats_impl(hc: HcSubLayer, x: torch.Tensor) -> HcTr...; symbols: _mix_stats_impl，涉及 `_mix_stats_impl`；`test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +3/-1 (4 lines); hunks: -220,7 +220,9 @@ def test_weight_refresh_invalidates_only_owned_boundary_cach...; symbols: test_weight_refresh_invalidates_only_owned_boundary_caches，涉及 `test_weight_refresh_invalidates_only_owned_boundary_caches`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +9/-2 (11 lines); hunks: -3378,16 +3378,23 @@ def refresh_mhc_norm_weight_cache(self):; symbols: refresh_mhc_norm_weight_cache
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +3/-1 (4 lines); hunks: -379,7 +379,9 @@ def _mix_stats_impl(hc: HcSubLayer, x: torch.Tensor) -> HcTr...; symbols: _mix_stats_impl
  - `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +3/-1 (4 lines); hunks: -220,7 +220,9 @@ def test_weight_refresh_invalidates_only_owned_boundary_cach...; symbols: test_weight_refresh_invalidates_only_owned_boundary_caches
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3378,16 +3378,23 @@ def refresh_mhc_norm_weight_cache(self):
-            and (get_platform().is_sm100 or get_platform().is_sm90)
+            and (
+                get_platform().is_sm100
+                or get_platform().is_sm90
+                or get_platform().is_sm120
+            )
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -379,7 +379,9 @@ def _mix_stats_impl(hc: HcSubLayer, x: torch.Tensor) -> HcTriplet:
-        and (get_platform().is_sm100 or get_platform().is_sm90)
+        and (
+            get_platform().is_sm100 or get_platform().is_sm90 or get_platform().is_sm120
+        )
diff -- test/registered/unit/models/test_deepseek_v4_platform_dispatch.py
@@ -220,7 +220,9 @@ def test_weight_refresh_invalidates_only_owned_boundary_caches(self):
-                    return_value=SimpleNamespace(is_sm100=False, is_sm90=False),
+                    return_value=SimpleNamespace(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +9/-2; `python/sglang/srt/models/deepseek_v4_mhc.py` modified +3/-1
  - tests: `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +3/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49262 - [Perf] [NVIDIA] dsv41: Write the MegaMoE input from the fused decode mHC post

- 链接: https://github.com/sgl-project/sglang/pull/49262
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh`, `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `790cc4636f8d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+171/-7，可读 patch 289 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +6/-0 (6 lines); hunks: -762,6 +762,9 @@ def _post_fusion(; -771,11 +774,14 @@ def _post_fusion(; symbols: _post_fusion，涉及 `_post_fusion`；`python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` modified +77/-4 (81 lines); hunks: -10,6 +10,7; -52,9 +53,13 @@ struct MhcPostCombineNormDecodeParams {。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +6/-0 (6 lines); hunks: -762,6 +762,9 @@ def _post_fusion(; -771,11 +774,14 @@ def _post_fusion(; symbols: _post_fusion
  - `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` modified +77/-4 (81 lines); hunks: -10,6 +10,7; -52,9 +53,13 @@ struct MhcPostCombineNormDecodeParams {
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -762,6 +762,9 @@ def _post_fusion(
+        moe_input = None
+        if not quant and next.mega_moe_input is not None:
+            moe_input = next.mega_moe_input(y)
@@ -771,11 +774,14 @@ def _post_fusion(
+            moe_input=None if moe_input is None else moe_input.views(),
+        if moe_input is not None:
diff -- python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh
@@ -10,6 +10,7 @@
+#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
@@ -52,9 +53,13 @@ struct MhcPostCombineNormDecodeParams {
+  // MegaMoE input (fp8 rows + UE8M0 scales), written as mega_moe_pre_dispatch writes them.
+  uint8_t *moe_x, *moe_sf, *moe_shared_sf;
+  uint64_t moe_sf_stride_bytes, moe_shared_col_stride;
+  uint32_t moe_shared_block_m;
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +6/-0; `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh` modified +77/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49443 - [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX DeepSeek-V4.1-Flash curve on MI35x

- 链接: https://github.com/sgl-project/sglang/pull/49443
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py`；关联提交 `946cc59d11fe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+553/-2，可读 patch 613 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py` added +405/-0 (405 lines); hunks: -0,0 +1,405; symbols: _checkout_inferencex, _matrix_entry, _bind_point, _apply_srtctl_overrides，涉及 `_checkout_inferencex, _matrix_entry, _bind_point`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py` added +405/-0 (405 lines); hunks: -0,0 +1,405; symbols: _checkout_inferencex, _matrix_entry, _bind_point, _apply_srtctl_overrides
- 关键代码摘录:

```diff
diff -- test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py
@@ -0,0 +1,405 @@
+"""MI35x InferenceX AgentX curve for DeepSeek-V4.1-Flash, one point per run.
+Runs the point AGENTX_POINT (``tp2-c1``, ``tp2-dpa-c64``, ...) of InferenceX's
+``dsv41flash-fp4-mi355x-sglang-agentic-dspark`` sweep against this checkout.
+The point's server flags, env, golden acceptance length and the AgentX client
+all come from InferenceX at INFERENCEX_COMMIT, bound by its own srt-slurm
+planner, so a result is comparable with InferenceX's for the same image. The
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py` added +405/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49321 - [Perf] [NVIDIA] dsv41: Fork the decode attention mHC mix at the MegaAttention core

- 链接: https://github.com/sgl-project/sglang/pull/49321
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_boundary.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `3d04a48798e5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+32/-4，可读 patch 79 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +22/-2 (24 lines); hunks: -471,9 +471,28 @@ def _mix_stats_impl(hc: HcSubLayer, x: torch.Tensor) -> HcT...; -674,6 +693,7 @@ def _compute_triplet(; symbols: _mix_stats_impl, defer_attn_stats_fork, run_deferred_attn_stats_fork, fork_stats_stream，涉及 `_mix_stats_impl, defer_attn_stats_fork, run_deferred_attn_stats_fork`；`python/sglang/srt/models/deepseek_v4_boundary.py` modified +8/-1 (9 lines); hunks: -221,7 +221,14 @@ def read(; symbols: read，涉及 `read`；`python/sglang/srt/models/deepseek_v4.py` modified +2/-1 (3 lines); hunks: -1011,6 +1011,7 @@ class MqaAttentionBase(nn.Module):; -1378,7 +1379,6 @@ def maybe_use_decode_attn_tp(self, forward_batch: ForwardB...; symbols: MqaAttentionBase, __init__, maybe_use_decode_attn_tp, MQALayer，涉及 `MqaAttentionBase, __init__, maybe_use_decode_attn_tp`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +22/-2 (24 lines); hunks: -471,9 +471,28 @@ def _mix_stats_impl(hc: HcSubLayer, x: torch.Tensor) -> HcT...; -674,6 +693,7 @@ def _compute_triplet(; symbols: _mix_stats_impl, defer_attn_stats_fork, run_deferred_attn_stats_fork, fork_stats_stream
  - `python/sglang/srt/models/deepseek_v4_boundary.py` modified +8/-1 (9 lines); hunks: -221,7 +221,14 @@ def read(; symbols: read
  - `python/sglang/srt/models/deepseek_v4.py` modified +2/-1 (3 lines); hunks: -1011,6 +1011,7 @@ class MqaAttentionBase(nn.Module):; -1378,7 +1379,6 @@ def maybe_use_decode_attn_tp(self, forward_batch: ForwardB...; symbols: MqaAttentionBase, __init__, maybe_use_decode_attn_tp, MQALayer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -471,9 +471,28 @@ def _mix_stats_impl(hc: HcSubLayer, x: torch.Tensor) -> HcTriplet:
+_deferred_attn_fork: Optional[torch.cuda.Stream] = None
+def defer_attn_stats_fork(stats_stream: torch.cuda.Stream) -> None:
+    """Hold the attention mix's fork until the attention core starts (its idle SMs),
+    instead of beside the full-grid projection GEMMs."""
+    global _deferred_attn_fork
+    assert _deferred_attn_fork is None
diff -- python/sglang/srt/models/deepseek_v4_boundary.py
@@ -221,7 +221,14 @@ def read(
-            mhc.fork_stats_stream(stream)
+            if (
+                self.attention
+                and stream is not None
+                and layer.self_attn.use_mega_attention
+            ):
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -1011,6 +1011,7 @@ class MqaAttentionBase(nn.Module):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +22/-2; `python/sglang/srt/models/deepseek_v4_boundary.py` modified +8/-1; `python/sglang/srt/models/deepseek_v4.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_boundary.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47469 - [Perf] [NVIDIA] attention: Add opt-in LiteTopK prefill indexer top-k for DSA (FP8) and DeepSeek-V4.1 (FP4) on SM100

- 链接: https://github.com/sgl-project/sglang/pull/47469
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `4a99de617f35`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+6436/-8，可读 patch 6632 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +5/-4 (9 lines); hunks: -1352,15 +1352,16 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +5/-4 (9 lines); hunks: -1352,15 +1352,16 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1352,15 +1352,16 @@ def __init__(
+        self.index_topk = getattr(cfg, "index_topk", DEFAULT_INDEX_TOPK)
-            token_to_kv_pool=self.token_to_kv_pool, req_to_token=self.req_to_token
+            token_to_kv_pool=self.token_to_kv_pool,
+            req_to_token=self.req_to_token,
+            index_heads=int(cfg.index_n_heads),
+            index_topk=self.index_topk,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +5/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48456 - [Perf] [NVIDIA] dsv41: Run the side-stream mHC mix in BF16x3 for Blackwell decode batches

- 状态/时间: merged / 2026-11-11 22:39 UTC
- 已读[完整 PR diff](https://github.com/sgl-project/sglang/pull/48456/files)，共 182 行、3 个文件，新增 75 行、删除 23 行。这个改动针对 Blackwell decode 中 FFN 侧 mHC 投影与 MegaMoE 并行时的资源竞争。
- `deepseek_v4_mhc.py` 的 `_mix_stats_impl` 在 SM100 系列（排除 SM107）上对 32–256 行连续 BF16 输入选择小网格 BF16x3。此分支要求已缓存分解后的权重、开启 DeepGEMM prenorm 且关闭 batch-invariant 模式。行数条件也覆盖短 prefill。[当前调用方](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/models/deepseek_v4_mhc.py#L400-L450)
- `kernels/ops/layernorm/mhc.py` 中的 `hc_mix_stats_sinkhorn_bf16x3` 对小网格设置 `slices, block_m = 64, 64`。`test_mhc_kernels.py` 的 `test_blackwell_compensated_mhc` 覆盖 256/257、4095/4096 行的分支边界，并把 BF16x3 输出的三组系数与 FP64 参考值对齐。复测性能时需要让 MoE 并发执行并测量整个 decode step。已有 GPU 结果来自上游实验。

### PR #49719 - [Refactor] mem_cache: Keep the GDN speculative ReplaySSM ring in a request sub-pool of unified memory

- 链接: https://github.com/sgl-project/sglang/pull/49719
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/dsv41_request_window.py`；关联提交 `70a99e769b41`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+1260/-568，可读 patch 3724 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +0/-28 (28 lines); hunks: -263,34 +263,6 @@ def __post_init__(self):; symbols: __post_init__, request_parts, state_pages，涉及 `__post_init__, request_parts, state_pages`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +0/-28 (28 lines); hunks: -263,34 +263,6 @@ def __post_init__(self):; symbols: __post_init__, request_parts, state_pages
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -263,34 +263,6 @@ def __post_init__(self):
-    @property
-    def request_parts(self):
-        from sglang.srt.mem_cache.kv.decl import RequestPartDecl, TensorPartDecl
-        layers = tuple(range(self.layers))
-        return (
-            RequestPartDecl(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +0/-28
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/dsv41_request_window.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50039 - [Fix] deepseek-v4.1: Preserve compact DSpark outputs with CP bounded replay

- 链接: https://github.com/sgl-project/sglang/pull/50039
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`；关联提交 `2e8a2346cd16`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+85/-4，可读 patch 103 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` modified +80/-0 (80 lines); hunks: -57,6 +57,86 @@ def make_tail(*, cp=True, graph=False):; symbols: make_tail, TestCpBoundedReplayOutput, test_real_model_keeps_dspark_cp_tail_compact, layers，涉及 `make_tail, TestCpBoundedReplayOutput, test_real_model_keeps_dspark_cp_tail_compact`；`python/sglang/srt/models/deepseek_v4.py` modified +5/-4 (9 lines); hunks: -4744,10 +4744,11 @@ def _forward_impl(; symbols: _forward_impl，涉及 `_forward_impl`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` modified +80/-0 (80 lines); hunks: -57,6 +57,86 @@ def make_tail(*, cp=True, graph=False):; symbols: make_tail, TestCpBoundedReplayOutput, test_real_model_keeps_dspark_cp_tail_compact, layers
  - `python/sglang/srt/models/deepseek_v4.py` modified +5/-4 (9 lines); hunks: -4744,10 +4744,11 @@ def _forward_impl(; symbols: _forward_impl
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py
@@ -57,6 +57,86 @@ def make_tail(*, cp=True, graph=False):
+    def test_real_model_keeps_dspark_cp_tail_compact(self):
+        # The actual model producer must satisfy the compact gather contract.
+        for num_tokens in (64, 200, 16384):
+            for capture in (False, True):
+                with self.subTest(num_tokens=num_tokens, capture=capture):
+                    local_tokens = num_tokens // 4
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4744,10 +4744,11 @@ def _forward_impl(
-        # CUDA prefill CP: the runner gathers every output, DSpark captures
-        # included, by this rank's full shard layout, so the tail rows go back
-        # into that layout before the gather.
-        cuda_cp_tail = _needs_cp_tail_scatter(tail, forward_batch)
+        # DSpark's model-boundary hook gathers compact tail rows. Other CP
+        # outputs are gathered with this rank's full shard layout.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` modified +80/-0
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +5/-4
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50398 - [Doc] [AMD] dsv41: Align MI355X agentic cookbook with InferenceX #5029

- 链接: https://github.com/sgl-project/sglang/pull/50398
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `ecb69fe25df5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+10/-8，可读 patch 63 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +9/-7 (16 lines); hunks: -42,7 +42,7 @@ docker run --gpus all \; -52,7 +52,7 @@ docker run \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +9/-7 (16 lines); hunks: -42,7 +42,7 @@ docker run --gpus all \; -52,7 +52,7 @@ docker run \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -58,7 +58,7 @@ export const config = {
-    mi355x: "lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261021",
+    mi355x: "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111",
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -42,7 +42,7 @@ docker run --gpus all \
-docker pull lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261021
+docker pull lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
@@ -52,7 +52,7 @@ docker run \
-    lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261021 \
+    lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111 \
@@ -226,20 +226,22 @@ Agentic replay is a different workload: long-context prompts, multi-turn session
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +1/-1; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +9/-7
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49170 - [Fix] deepseek-v4.1: Keep active DP decode ranks out of idle tail replay

- 链接: https://github.com/sgl-project/sglang/pull/49170
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `80a461512ebe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+45/-41，可读 patch 173 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +28/-34 (62 lines); hunks: -87,18 +87,21 @@ def _replay_tail_scope():; -192,7 +195,6 @@ def plan(; symbols: _replay_tail_scope, scattered_dp_counts, _tail_kv_store, plan，涉及 `_replay_tail_scope, scattered_dp_counts, _tail_kv_store`；`test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +2/-1 (3 lines); hunks: -243,7 +243,8 @@ def test_rows_are_exchanged_before_the_forward(self):; symbols: test_rows_are_exchanged_before_the_forward, idle_peer，涉及 `test_rows_are_exchanged_before_the_forward, idle_peer`；`python/sglang/srt/models/deepseek_v4.py` modified +0/-1 (1 lines); hunks: -4193,7 +4193,6 @@ def _forward_layers_hc_pre_from_prev(; symbols: _forward_layers_hc_pre_from_prev，涉及 `_forward_layers_hc_pre_from_prev`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +28/-34 (62 lines); hunks: -87,18 +87,21 @@ def _replay_tail_scope():; -192,7 +195,6 @@ def plan(; symbols: _replay_tail_scope, scattered_dp_counts, _tail_kv_store, plan
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +2/-1 (3 lines); hunks: -243,7 +243,8 @@ def test_rows_are_exchanged_before_the_forward(self):; symbols: test_rows_are_exchanged_before_the_forward, idle_peer
  - `python/sglang/srt/models/deepseek_v4.py` modified +0/-1 (1 lines); hunks: -4193,7 +4193,6 @@ def _forward_layers_hc_pre_from_prev(; symbols: _forward_layers_hc_pre_from_prev
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_replay_tail.py
@@ -87,18 +87,21 @@ def _replay_tail_scope():
-def scattered_dp_counts(num_tokens: int, num_rows: int) -> Tuple[int, List[int]]:
-    """The largest step token count and every rank's tail rows, gathered on the
-    host; safe only when every rank runs the step eagerly."""
+def scattered_dp_counts(
+    num_tokens: int, num_rows: int, tail_graph_compatible: bool
+) -> Tuple[int, List[int], bool]:
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -243,7 +243,8 @@ def test_rows_are_exchanged_before_the_forward(self):
-            out.copy_(torch.cat([local, local.new_zeros(1)]))
+            # The idle peer has no tail rows and permits replay.
+            out.copy_(torch.cat([local, local.new_tensor([0, 1])]))
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4193,7 +4193,6 @@ def _forward_layers_hc_pre_from_prev(
-                late_dp_counts=late_dp_counts,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +28/-34; `python/sglang/srt/models/deepseek_v4.py` modified +0/-1
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40333 - [Feat] [NVIDIA] deepseek-v4.1: Support prefill CP with BCG in PD serving (2/N)

- 链接: https://github.com/sgl-project/sglang/pull/40333
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/layers/test_dsv41_full_topk_cp.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`, `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` 等 6 个文件；关联提交 `50fbc8af48f8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+1761/-39，可读 patch 2124 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` added +559/-0 (559 lines); hunks: -0,0 +1,559; symbols: cp_context, simulated_collective, gather, _PreparedModel，涉及 `cp_context, simulated_collective, gather`；`test/registered/unit/layers/test_dsv41_full_topk_cp.py` added +126/-0 (126 lines); hunks: -0,0 +1,126; symbols: TestDSV41FullTopKCP, setUp, _inputs, _check，涉及 `TestDSV41FullTopKCP, setUp, _inputs`；`test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +106/-2 (108 lines); hunks: -3,7 +3,7; -20,6 +20,105; symbols: TestDeepseekV41BCGMultimodal, test_cp_engram_graph_writes_global_hash_buffer_before_sharding, ReachedEngram, read_engram，涉及 `TestDeepseekV41BCGMultimodal, test_cp_engram_graph_writes_global_hash_buffer_before_sharding, ReachedEngram`；`python/sglang/srt/models/deepseek_v4.py` modified +47/-13 (60 lines); hunks: -149,6 +149,11; -935,7 +940,8 @@ def _low_ratio_sources_break(attn_backend, forward_batch) ->...; symbols: _low_ratio_sources_break, _forward_layers_hc_pre_from_prev, _is_quark_checkpoint, DeepseekV4ForCausalLM，涉及 `_low_ratio_sources_break, _forward_layers_hc_pre_from_prev, _is_quark_checkpoint`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` added +559/-0 (559 lines); hunks: -0,0 +1,559; symbols: cp_context, simulated_collective, gather, _PreparedModel
  - `test/registered/unit/layers/test_dsv41_full_topk_cp.py` added +126/-0 (126 lines); hunks: -0,0 +1,126; symbols: TestDSV41FullTopKCP, setUp, _inputs, _check
  - `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +106/-2 (108 lines); hunks: -3,7 +3,7; -20,6 +20,105; symbols: TestDeepseekV41BCGMultimodal, test_cp_engram_graph_writes_global_hash_buffer_before_sharding, ReachedEngram, read_engram
  - `python/sglang/srt/models/deepseek_v4.py` modified +47/-13 (60 lines); hunks: -149,6 +149,11; -935,7 +940,8 @@ def _low_ratio_sources_break(attn_backend, forward_batch) ->...; symbols: _low_ratio_sources_break, _forward_layers_hc_pre_from_prev, _is_quark_checkpoint, DeepseekV4ForCausalLM
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +33/-2 (35 lines); hunks: -810,7 +810,14 @@ def refresh_for_breakable_cuda_graph_replay_(self, other: D...; -1123,6 +1130,27 @@ def _prefill_graph_max_seq_len() -> Optional[int]:; symbols: refresh_for_breakable_cuda_graph_replay_, _prefill_graph_max_seq_len, _copy_tensor_allowing_storage_alias, DSV4Metadata
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v41_multimodal_cp.py
@@ -0,0 +1,559 @@
+"""V4.1 image/text CP input contracts; vision and model compute are mocked."""
+import unittest
+from contextlib import ExitStack, contextmanager, nullcontext
+from types import SimpleNamespace as NS
+from unittest.mock import Mock, patch
+import torch
diff -- test/registered/unit/layers/test_dsv41_full_topk_cp.py
@@ -0,0 +1,126 @@
+"""CPU regressions for the V4.1 Torch indexer with interleaved CP rows."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
+from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
diff -- test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py
@@ -3,7 +3,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` added +559/-0; `test/registered/unit/layers/test_dsv41_full_topk_cp.py` added +126/-0; `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +106/-2; `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py` modified +3/-3
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +47/-13; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +33/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py`, `test/registered/unit/layers/test_dsv41_full_topk_cp.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`, `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50512 - [Perf] [AMD] deepseek-v4.1: Build the low-ratio extend slot gather once per forward, without a host sync

- 链接: https://github.com/sgl-project/sglang/pull/50512
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；关联提交 `04af670a31ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+91/-15，可读 patch 169 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +13/-0 (13 lines); hunks: -78,7 +78,9; -967,6 +969,8 @@ def __init__(; symbols: __init__, _refresh_fp4_prefill_workspace，涉及 `__init__, _refresh_fp4_prefill_workspace`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +13/-0 (13 lines); hunks: -78,7 +78,9; -967,6 +969,8 @@ def __init__(; symbols: __init__, _refresh_fp4_prefill_workspace
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -78,7 +78,9 @@
+    LowRatioExtendSlots,
+    build_low_ratio_extend_k_slots,
@@ -967,6 +969,8 @@ def __init__(
+        # this forward's extend slot tables by ratio, built in _refresh_fp4_prefill_workspace
+        self.low_ratio_extend_k_slots: Dict[int, LowRatioExtendSlots] = {}
@@ -1872,6 +1876,7 @@ def _refresh_fp4_prefill_workspace(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +13/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50471 - [Perf] dsv41: Share Engram tables across servers with replication group_shards

- 链接: https://github.com/sgl-project/sglang/pull/50471
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `a27a59c2e73b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+362/-28，可读 patch 510 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +18/-1 (19 lines); hunks: -111,7 +111,13 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; -138,6 +144,17 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; symbols: _resolve_engram_config，涉及 `_resolve_engram_config`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +18/-1 (19 lines); hunks: -111,7 +111,13 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; -138,6 +144,17 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; symbols: _resolve_engram_config
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -111,7 +111,13 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:
-                json.dumps(dataclasses.asdict(config)),
+                json.dumps(
+                    {
+                        k: v
+                        for k, v in dataclasses.asdict(config).items()
+                        if k in ("placement", "replication", "lookup")
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +18/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50677 - [Doc] [AMD] dsv41: Add MI355X DP attention agentic recipes for concurrency 128 and 256

- 链接: https://github.com/sgl-project/sglang/pull/50677
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；关联提交 `d766b7327e1b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+15/-0，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-0 (15 lines); hunks: -341,3 +341,18 @@ sglang serve \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-0 (15 lines); hunks: -341,3 +341,18 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -341,3 +341,18 @@ sglang serve \
+**DP attention, concurrency 128–256:** the DP2 command above, run on two GPUs or, with EP4, on four. A longer `--prefill-decode-interval` with `--schedule-policy shortest-prefill-
+| Deployment | DP2, c128 | DP2 + EP2, c128 | DP4 + EP4, c128 | DP4 + EP4, c256 |
+|---|---|---|---|---|
+| `--tp`, `--attn-dp-size` | 2 | 2 | 4 | 4 |
+| `--ep-size` | 1 | 2 | 4 | 4 |
+| `SGLANG_DP_SHARED_EXPERT_LOCAL` | unset | 1 | 1 | 1 |
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #50874 - [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check

- 链接: https://github.com/sgl-project/sglang/pull/50874
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_deepseek_v41_flash_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py`, `test/registered/amd/test_deepseek_v4_flash_fp4.py`, `test/registered/amd/test_deepseek_v4_flash_fp8.py`, `test/registered/amd/test_deepseek_v4_flash_fp8_mi30x.py` 等 26 个文件；关联提交 `31e55a512052`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 972 个文件，+2408/-5845，可读 patch 18337 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7；`test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py` modified +1/-1 (2 lines); hunks: -38,7 +38,7；`test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7；`test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py` modified +4/-2 (6 lines); hunks: -5,7 +5,7; -16,7 +16,9。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7
  - `test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py` modified +1/-1 (2 lines); hunks: -38,7 +38,7
  - `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7
  - `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py` modified +4/-2 (6 lines); hunks: -5,7 +5,7; -16,7 +16,9
  - `test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py` modified +4/-2 (6 lines); hunks: -5,7 +5,7; -36,7 +36,9
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v4_amd_tp4.py
@@ -23,7 +23,7 @@
-register_amd_ci(est_time=60, stage="stage-c", runner_config="large-8-gpu-amd-mi35x")
+register_amd_ci(est_time=60, stage="base-c", runner_config="large-8-gpu-amd-mi35x")
diff -- test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py
@@ -38,7 +38,7 @@
-register_amd_ci(est_time=60, suite="stage-b-test-1-gpu-small-amd-mi35x")
+register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")
diff -- test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py
@@ -10,7 +10,7 @@
-register_amd_ci(est_time=30, suite="stage-b-test-1-gpu-small-amd-mi35x")
+register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")
diff -- test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py
@@ -5,7 +5,7 @@
-Registry: nightly-perf-8-gpu-mi35x-dsv41-flash-agentx suite
+Registry: nightly-perf-test-8-gpu-amd-mi35x-dsv41-flash-agentx suite
@@ -16,7 +16,9 @@
-    est_time=10800, suite="nightly-perf-8-gpu-mi35x-dsv41-flash-agentx", nightly=True
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v4_amd_tp4.py` modified +1/-1; `test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py` modified +1/-1; `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py` modified +1/-1; `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py` modified +4/-2; `test/registered/amd/test_deepseek_v4_pro_fp4_dspark.py` modified +4/-2; `test/registered/amd/test_deepseek_v4_pro_fp4_mtp.py` modified +4/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_amd_tp4.py`, `test/registered/unit/models/test_deepseek_v4_amd_wo_a_bf16.py`, `test/registered/unit/models/test_deepseek_v4_amd_wo_a_fp8.py`, `test/registered/amd/perf/mi35x/test_dsv41_flash_agentx_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51074 - [Refactor] server_args: Remove deprecated flags, choice values and environment variables

- 链接: https://github.com/sgl-project/sglang/pull/51074
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash.mdx`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx` 等 20 个文件；关联提交 `7946e589c54d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 392 个文件，+1478/-2385，可读 patch 10590 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +10/-15 (25 lines); hunks: -52,12 +52,10 @@ export const config = {; -159,7 +157,8 @@ export const config = {；`docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx` modified +11/-13 (24 lines); hunks: -163,7 +163,7 @@ export const config = {; -595,7 +595,7 @@ sgl-eval run mmmu_pro \\；`test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +1/-2 (3 lines); hunks: -190,8 +190,7 @@ class TestLateLayerRowsUnderDpAttention(CustomTestCase):; symbols: TestLateLayerRowsUnderDpAttention, setUp，涉及 `TestLateLayerRowsUnderDpAttention, setUp`；`python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -37,7 +37,7 @@ def __init__(self, hf_config, server_args, _processor, *args,...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +10/-15 (25 lines); hunks: -52,12 +52,10 @@ export const config = {; -159,7 +157,8 @@ export const config = {
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx` modified +11/-13 (24 lines); hunks: -163,7 +163,7 @@ export const config = {; -595,7 +595,7 @@ sgl-eval run mmmu_pro \\
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +1/-2 (3 lines); hunks: -190,8 +190,7 @@ class TestLateLayerRowsUnderDpAttention(CustomTestCase):; symbols: TestLateLayerRowsUnderDpAttention, setUp
  - `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -37,7 +37,7 @@ def __init__(self, hf_config, server_args, _processor, *args,...; symbols: __init__
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-62 (68 lines); hunks: -1,21 +1,18; -69,31 +66,6 @@ def _default_dsv4_attention_backend(server_args: ServerArgs)...; symbols: _default_dsv4_attention_backend, _engram_config_from_env, _resolve_engram_config, validate_deepseek_v4_cp
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -52,12 +52,10 @@ export const config = {
-    // DeepSeek-V4.1 support has not shipped in a CUDA release yet; the ROCm
-    // images carry it from v0.5.21.
-    h200:  "lmsysorg/sglang:dev-dsv41",
-    b200:  "lmsysorg/sglang:dev-dsv41",
-    b300:  "lmsysorg/sglang:dev-dsv41",
-    gb300: "lmsysorg/sglang:dev-dsv41",
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx
@@ -163,7 +163,7 @@ export const config = {
-        `--chunked-prefill-size ${dp ? 65536 : 16384}`, "--disable-cuda-graph",
+        `--chunked-prefill-size ${dp ? 65536 : 16384}`, "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
@@ -595,7 +595,7 @@ sgl-eval run mmmu_pro \\
-            "--disable-cuda-graph",
+            "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
@@ -721,7 +721,7 @@ sgl-eval run mmmu_pro \\
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -190,8 +190,7 @@ class TestLateLayerRowsUnderDpAttention(CustomTestCase):
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +10/-15; `docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx` modified +11/-13; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +5/-7; `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash.mdx` modified +4/-7
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +1/-2; `test/registered/npu/accuracy/deepseek_v4_flash/test_npu_deepseek_v4_flash_0731_w8a8_1p1d_16p_gpqa.py` modified +4/-6
  - runtime: `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +1/-1; `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-62
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/npu/accuracy/deepseek_v4_flash/test_npu_deepseek_v4_flash_0731_w8a8_1p1d_16p_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49514 - [Fix] openai: Render DSV4.1 message tools with recipe

- 链接: https://github.com/sgl-project/sglang/pull/49514
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/deepseek_v41.py`, `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/multimodal/test_deepseek_v41_processor.py`；关联提交 `da52796a0500`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+592/-11，可读 patch 667 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/multimodal/test_deepseek_v41_processor.py` added +173/-0 (173 lines); hunks: -0,0 +1,173; symbols: _tokenizer_file, _png, _image, _text，涉及 `_tokenizer_file, _png, _image`；`test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +134/-0 (134 lines); hunks: -296,6 +296,140 @@ def test_tool_result_images_follow_prompt_order(self):; symbols: test_tool_result_images_follow_prompt_order, test_message_tools_render_where_declared, prompt, test_message_tools_keep_image_placeholders，涉及 `test_tool_result_images_follow_prompt_order, test_message_tools_render_where_declared, prompt`；`python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +16/-8 (24 lines); hunks: -73,14 +73,22 @@ def preprocess_fingerprint_payload(self):; symbols: preprocess_fingerprint_payload, process_mm_data_async，涉及 `preprocess_fingerprint_payload, process_mm_data_async`。
- 代码 diff 细节:
  - `test/registered/unit/multimodal/test_deepseek_v41_processor.py` added +173/-0 (173 lines); hunks: -0,0 +1,173; symbols: _tokenizer_file, _png, _image, _text
  - `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +134/-0 (134 lines); hunks: -296,6 +296,140 @@ def test_tool_result_images_follow_prompt_order(self):; symbols: test_tool_result_images_follow_prompt_order, test_message_tools_render_where_declared, prompt, test_message_tools_keep_image_placeholders
  - `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +16/-8 (24 lines); hunks: -73,14 +73,22 @@ def preprocess_fingerprint_payload(self):; symbols: preprocess_fingerprint_payload, process_mm_data_async
- 关键代码摘录:

```diff
diff -- test/registered/unit/multimodal/test_deepseek_v41_processor.py
@@ -0,0 +1,173 @@
+"""DeepSeek-V4.1 image placeholders in a tokenized prompt."""
+import asyncio
+import base64
+import io
+import unittest
+from types import SimpleNamespace
diff -- test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py
@@ -296,6 +296,140 @@ def test_tool_result_images_follow_prompt_order(self):
+    def test_message_tools_render_where_declared(self):
+        """Tools a system or developer message declares reach the prompt at that
+        message, as the parser expects, unless tool_choice hides them."""
+        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
+        chat = _serving(self, self.tokenizer)
+        search, ticket = (
diff -- python/sglang/srt/multimodal/processors/deepseek_v41.py
@@ -73,14 +73,22 @@ def preprocess_fingerprint_payload(self):
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/multimodal/test_deepseek_v41_processor.py` added +173/-0; `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +134/-0
  - runtime: `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +16/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/multimodal/test_deepseek_v41_processor.py`, `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45261 - [Fix] [NVIDIA] deepseek_v4: Start DeepSeek-V4.1 on SM12x with TP8/EP8 defaults

- 链接: https://github.com/sgl-project/sglang/pull/45261
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；关联提交 `6eaca42f573c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+5/-2，可读 patch 21 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +4/-1 (5 lines); hunks: -1676,7 +1676,10 @@ def init_forward_metadata_indexer(; symbols: init_forward_metadata_indexer，涉及 `init_forward_metadata_indexer`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +4/-1 (5 lines); hunks: -1676,7 +1676,10 @@ def init_forward_metadata_indexer(; symbols: init_forward_metadata_indexer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1676,7 +1676,10 @@ def init_forward_metadata_indexer(
-                self.enable_deepseek_v4_fp4_indexer and get_platform().is_sm120
+                # The c1/c2 full top-k always calls this kernel;
+                # SGLANG_FP8_PAGED_MQA_LOGITS_TORCH (on for SM120) drops its schedule.
+                (self.enable_deepseek_v4_fp4_indexer or compress_ratio in (1, 2))
+                and get_platform().is_sm120
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51410 - [Doc] cookbook: Add an RTX PRO 6000 recipe for DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/51410
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `c86973c11cd4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+60/-4，可读 patch 107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +45/-1 (46 lines); hunks: -17,7 +17,12 @@ export const config = {; -57,6 +62,8 @@ export const config = {；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-3 (18 lines); hunks: -1,6 +1,6; -24,7 +24,7 @@ DeepSeek-V4.1 Flash support has **not shipped in an SGLang rel...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +45/-1 (46 lines); hunks: -17,7 +17,12 @@ export const config = {; -57,6 +62,8 @@ export const config = {
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-3 (18 lines); hunks: -1,6 +1,6; -24,7 +24,7 @@ DeepSeek-V4.1 Flash support has **not shipped in an SGLang rel...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -17,7 +17,12 @@ export const config = {
-  supportedHardware: ["h200", "b200", "b300", "gb300", "mi355x"],
+  supportedHardware: ["h200", "b200", "b300", "gb300", "mi355x", "rtx6000"],
+  // RTX PRO 6000 (SM120, Blackwell workstation) is not in the shared catalog.
+  hardware: [
+    { id: "rtx6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
+  ],
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -1,6 +1,6 @@
-description: "Deploy DeepSeek-V4.1 Flash with SGLang — launch recipes, feature compatibility, and tuning notes for GB300, H200, B200, B300 and MI355X."
+description: "Deploy DeepSeek-V4.1 Flash with SGLang — launch recipes, feature compatibility, and tuning notes for GB300, H200, B200, B300, MI355X and RTX PRO 6000."
@@ -24,7 +24,7 @@ DeepSeek-V4.1 Flash support has **not shipped in an SGLang release yet**, so a s
-**NVIDIA GPUs** — every NVIDIA cell on this page uses `lmsysorg/sglang:latest` (H200 / B200 / B300 / GB300); the command panel picks it automatically.
+**NVIDIA GPUs** — the H200 / B200 / B300 / GB300 cells use `lmsysorg/sglang:latest`. The RTX PRO 6000 cell uses `lmsysorg/sglang:nightly-dev-20261119-6b374a55`, the first nightly
@@ -117,10 +117,22 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx";
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +45/-1; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +15/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47660 - [Feat] [NPU] DSV4.1: Support DeepSeek-V4.1 on Ascend A5

- 链接: https://github.com/sgl-project/sglang/pull/47660
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` 等 6 个文件；关联提交 `843d27c9e297`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+5559/-513，可读 patch 1582 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +185/-1 (186 lines); hunks: -1,14 +1,16; -248,5 +250,187 @@ def test_non_cuda_partial_attention_cannot_fuse_mhc(self):; symbols: test_non_cuda_partial_attention_cannot_fuse_mhc, TestNpuMhcSeam, _sub_layer, _residual，涉及 `test_non_cuda_partial_attention_cannot_fuse_mhc, TestNpuMhcSeam, _sub_layer`；`python/sglang/srt/models/deepseek_v4_mhc.py` modified +86/-2 (88 lines); hunks: -358,6 +358,29 @@ def mix_stats(; -521,16 +544,70 @@ def combine(; symbols: mix_stats, mix_stats_from_state, _mix_stats_impl, combine，涉及 `mix_stats, mix_stats_from_state, _mix_stats_impl`；`python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +8/-6 (14 lines); hunks: -570,22 +570,24 @@ def _forward_hc_pre_from_prev(; symbols: _forward_hc_pre_from_prev，涉及 `_forward_hc_pre_from_prev`；`python/sglang/srt/models/deepseek_v4.py` modified +7/-1 (8 lines); hunks: -2487,7 +2487,10 @@ def _forward_prepare(; -2724,6 +2727,9 @@ def forward(; symbols: _forward_prepare, forward，涉及 `_forward_prepare, forward`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +185/-1 (186 lines); hunks: -1,14 +1,16; -248,5 +250,187 @@ def test_non_cuda_partial_attention_cannot_fuse_mhc(self):; symbols: test_non_cuda_partial_attention_cannot_fuse_mhc, TestNpuMhcSeam, _sub_layer, _residual
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +86/-2 (88 lines); hunks: -358,6 +358,29 @@ def mix_stats(; -521,16 +544,70 @@ def combine(; symbols: mix_stats, mix_stats_from_state, _mix_stats_impl, combine
  - `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +8/-6 (14 lines); hunks: -570,22 +570,24 @@ def _forward_hc_pre_from_prev(; symbols: _forward_hc_pre_from_prev
  - `python/sglang/srt/models/deepseek_v4.py` modified +7/-1 (8 lines); hunks: -2487,7 +2487,10 @@ def _forward_prepare(; -2724,6 +2727,9 @@ def forward(; symbols: _forward_prepare, forward
  - `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` added +2450/-0 (2450 lines)
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v4_platform_dispatch.py
@@ -1,14 +1,16 @@
+import sys
-from types import SimpleNamespace
+from types import ModuleType, SimpleNamespace
+from sglang.srt.models import deepseek_v4_mhc as mhc
@@ -248,5 +250,187 @@ def test_non_cuda_partial_attention_cannot_fuse_mhc(self):
+class TestNpuMhcSeam(unittest.TestCase):
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -358,6 +358,29 @@ def mix_stats(
+def mix_stats_from_state(
+    hc: HcSubLayer,
+    residual: torch.Tensor,
+    state: HcState,
+    stats_stream: Optional[torch.cuda.Stream] = None,
+) -> HcTriplet:
diff -- python/sglang/srt/models/deepseek_v4_platform_stage.py
@@ -570,22 +570,24 @@ def _forward_hc_pre_from_prev(
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +185/-1; `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` added +2450/-0
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +86/-2; `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +8/-6; `python/sglang/srt/models/deepseek_v4.py` modified +7/-1; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +9/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`, `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50205 - [Feat] [NPU] deepseek-v4.1: Support Ascend A3 W8A8 inference and DSpark

- 链接: https://github.com/sgl-project/sglang/pull/50205
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` 等 6 个文件；关联提交 `a662e1efbb0f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+1113/-156，可读 patch 2224 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +102/-3 (105 lines); hunks: -1076,6 +1076,16 @@ def __init__(; -1232,6 +1242,14 @@ def _kernel_num_heads(self, num_tokens: int) -> int:; symbols: __init__, _kernel_num_heads, _forward_layers_hc_pre_from_prev, _setup_fp8_wo_a_scales，涉及 `__init__, _kernel_num_heads, _forward_layers_hc_pre_from_prev`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +17/-8 (25 lines); hunks: -17,7 +17,7; -139,6 +139,7 @@ def __init__(; symbols: __init__, _compute_q, forward，涉及 `__init__, _compute_q, forward`；`python/sglang/srt/models/deepseek_v4_mhc.py` modified +20/-0 (20 lines); hunks: -42,6 +42,7; -382,6 +383,10 @@ def mix_stats_from_state(; symbols: mix_stats_from_state, _mix_stats_impl, _npu_combine_premix, _combine，涉及 `mix_stats_from_state, _mix_stats_impl, _npu_combine_premix`；`test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +3/-0 (3 lines); hunks: -298,6 +298,7 @@ def fake_pre_dpskv4(*args, **kwargs):; -344,6 +345,7 @@ def fake_pre_dpskv4(*args, **kwargs):; symbols: fake_pre_dpskv4, fake_mhc_post，涉及 `fake_pre_dpskv4, fake_mhc_post`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +102/-3 (105 lines); hunks: -1076,6 +1076,16 @@ def __init__(; -1232,6 +1242,14 @@ def _kernel_num_heads(self, num_tokens: int) -> int:; symbols: __init__, _kernel_num_heads, _forward_layers_hc_pre_from_prev, _setup_fp8_wo_a_scales
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +17/-8 (25 lines); hunks: -17,7 +17,7; -139,6 +139,7 @@ def __init__(; symbols: __init__, _compute_q, forward
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +20/-0 (20 lines); hunks: -42,6 +42,7; -382,6 +383,10 @@ def mix_stats_from_state(; symbols: mix_stats_from_state, _mix_stats_impl, _npu_combine_premix, _combine
  - `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +3/-0 (3 lines); hunks: -298,6 +298,7 @@ def fake_pre_dpskv4(*args, **kwargs):; -344,6 +345,7 @@ def fake_pre_dpskv4(*args, **kwargs):; symbols: fake_pre_dpskv4, fake_mhc_post
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +6/-2 (8 lines); hunks: -62,8 +62,12; symbols: get_dsv4_indexer_bytes_per_token
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -1076,6 +1076,16 @@ def __init__(
+        # Separate ModelSlim projections carry their own INT8 quantization
+        # parameters, which the native weight/FP8-scale fusion cannot merge.
+        if (
+            fuse
+            and quant_config is not None
+            and quant_config.get_name() == "modelslim"
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -17,7 +17,7 @@
-from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
+from sglang.srt.hardware_backend.npu.utils import is_npu_arch22, is_npu_arch35
@@ -139,6 +139,7 @@ def __init__(
+        self._is_npu_arch22 = is_npu_arch22()
@@ -194,7 +195,8 @@ def _compute_q(
-        if not self.q_head_norm:
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -42,6 +42,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +102/-3; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +17/-8; `python/sglang/srt/models/deepseek_v4_mhc.py` modified +20/-0; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +6/-2
  - tests: `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +3/-0; `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`, `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53032 - [Perf] [NVIDIA] dsv41: Lift 1024-row decode limits in fused mHC post and FlashInfer MXFP8 autotune

- 链接: https://github.com/sgl-project/sglang/pull/53032
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`；关联提交 `7c340037b242`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+44/-12，可读 patch 127 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +3/-0 (3 lines); hunks: -4939,6 +4939,9 @@ def autotune_prefill_kernels(self, num_tokens: int, *, dty...; symbols: autotune_prefill_kernels，涉及 `autotune_prefill_kernels`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +3/-0 (3 lines); hunks: -4939,6 +4939,9 @@ def autotune_prefill_kernels(self, num_tokens: int, *, dty...; symbols: autotune_prefill_kernels
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4939,6 +4939,9 @@ def autotune_prefill_kernels(self, num_tokens: int, *, dtype: torch.dtype) -> in
+        from flashinfer.fused_moe.utils import map_to_hybrid_bucket_uncapped
+        num_tokens = map_to_hybrid_bucket_uncapped(num_tokens)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53476 - [CI] dsv41: Split base accuracy evaluations into separate shards

- 链接: https://github.com/sgl-project/sglang/pull/53476
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/test/dsv41_flash_common.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_gsm8k.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_mmmu_pro.py`；关联提交 `ea2c5cc40af9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+52/-27，可读 patch 128 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_gsm8k.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: TestDSV41FlashTP2EP2DSparkGSM8K，涉及 `TestDSV41FlashTP2EP2DSparkGSM8K`；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_mmmu_pro.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: TestDSV41FlashTP2EP2DSparkMMMUPro，涉及 `TestDSV41FlashTP2EP2DSparkMMMUPro`；`python/sglang/test/dsv41_flash_common.py` modified +12/-4 (16 lines); hunks: -1,6 +1,6; -13,11 +13,11; symbols: DSV41FlashAccuracyMixin, DSV41FlashServerMixin, setUpClass, assert_dspark_accepts_draft_tokens，涉及 `DSV41FlashAccuracyMixin, DSV41FlashServerMixin, setUpClass`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_gsm8k.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: TestDSV41FlashTP2EP2DSparkGSM8K
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_mmmu_pro.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: TestDSV41FlashTP2EP2DSparkMMMUPro
  - `python/sglang/test/dsv41_flash_common.py` modified +12/-4 (16 lines); hunks: -1,6 +1,6; -13,11 +13,11; symbols: DSV41FlashAccuracyMixin, DSV41FlashServerMixin, setUpClass, assert_dspark_accepts_draft_tokens
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_gsm8k.py
@@ -0,0 +1,20 @@
+"""DeepSeek-V4.1-Flash + DSPARK GSM8K accuracy with TP2 + EP2."""
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.dsv41_flash_common import TP2_EP2_ARGS, DSV41FlashGSM8KMixin
+from sglang.test.test_utils import CustomTestCase
+# ci-cost-override: Split the existing base accuracy gate by dataset so each
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_mmmu_pro.py
@@ -0,0 +1,20 @@
+"""DeepSeek-V4.1-Flash + DSPARK MMMUPro accuracy with TP2 + EP2."""
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.dsv41_flash_common import TP2_EP2_ARGS, DSV41FlashMMMUProMixin
+from sglang.test.test_utils import CustomTestCase
+# ci-cost-override: Split the existing base accuracy gate by dataset so each
diff -- python/sglang/test/dsv41_flash_common.py
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_gsm8k.py` added +20/-0; `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_mmmu_pro.py` added +20/-0; `python/sglang/test/dsv41_flash_common.py` modified +12/-4
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_gsm8k.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_tp2ep2_mmmu_pro.py`, `python/sglang/test/dsv41_flash_common.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43480 - [Perf] [AMD] DSV4.1: Fuse wo_b's GEMM with its all-reduce via mori cco on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/43480
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `7826bbdfc857`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+2546/-0，可读 patch 2610 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +23/-0 (23 lines); hunks: -11,6 +11,7; -166,6 +167,16 @@ def attention_inv_rope(; symbols: attention_inv_rope, fused_wo_b, input_norm, prepare_fused_wo_b，涉及 `attention_inv_rope, fused_wo_b, input_norm`；`python/sglang/srt/models/deepseek_v4.py` modified +10/-0 (10 lines); hunks: -3221,6 +3221,10 @@ def _project_wo_b(self, o, defer_all_reduce: bool = False):; -5467,6 +5471,12 @@ def precompile_kernels_after_loading(self) -> None:; symbols: _project_wo_b, precompile_kernels_after_loading, remap_weight_name_to_dpsk_hf_format，涉及 `_project_wo_b, precompile_kernels_after_loading, remap_weight_name_to_dpsk_hf_format`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +23/-0 (23 lines); hunks: -11,6 +11,7; -166,6 +167,16 @@ def attention_inv_rope(; symbols: attention_inv_rope, fused_wo_b, input_norm, prepare_fused_wo_b
  - `python/sglang/srt/models/deepseek_v4.py` modified +10/-0 (10 lines); hunks: -3221,6 +3221,10 @@ def _project_wo_b(self, o, defer_all_reduce: bool = False):; -5467,6 +5471,12 @@ def precompile_kernels_after_loading(self) -> None:; symbols: _project_wo_b, precompile_kernels_after_loading, remap_weight_name_to_dpsk_hf_format
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py
@@ -11,6 +11,7 @@
+from sglang.srt.layers import mori_gemm_ar
@@ -166,6 +167,16 @@ def attention_inv_rope(
+def fused_wo_b(attn, o) -> Optional[torch.Tensor]:
+    """wo_b's GEMM fused with its all-reduce through mori (SGLANG_OPT_FUSED_WO_B_AR), or
+    None to run the plain wo_b. Only for an all-reduce that is not deferred, since fusing
+    performs it; mori_gemm_ar fuses only a reduce over the whole TP group, so the
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -3221,6 +3221,10 @@ def _project_wo_b(self, o, defer_all_reduce: bool = False):
+        if _is_gfx95_supported and not defer_all_reduce:
+            fused_o = _hip.fused_wo_b(self, o)
+            if fused_o is not None:
+                return fused_o
@@ -5467,6 +5471,12 @@ def precompile_kernels_after_loading(self) -> None:
+        if _is_gfx95_supported:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +23/-0; `python/sglang/srt/models/deepseek_v4.py` modified +10/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53222 - [Feat] [NPU] deepseek-v4.1: Share index KV across QLI and QSLI for Ascend A5 PD

- 链接: https://github.com/sgl-project/sglang/pull/53222
- 状态/时间: merged / 2026-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `a686361bedfa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+9/-59，可读 patch 130 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-2 (6 lines); hunks: -410,7 +410,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; -419,7 +420,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-2 (6 lines); hunks: -410,7 +410,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; -419,7 +420,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -410,7 +410,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-            or cfg.disaggregation_transfer_backend not in ("mooncake", "nixl", "mori")
+            or cfg.disaggregation_transfer_backend
+            not in ("mooncake", "nixl", "mori", "ascend")
@@ -419,7 +420,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-                "or MoRI, DCP=1, and CP=1 on decode. Prefill CP requires "
+                "MoRI, or Ascend, DCP=1, and CP=1 "
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53057 - [Perf] [NPU] deepseek-v4.1: Fuse A3 and A5 mHC pre-mix with CANN V2

- 链接: https://github.com/sgl-project/sglang/pull/53057
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4_mhc.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`；关联提交 `e67f5cc7464a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+13/-64，可读 patch 164 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +2/-25 (27 lines); hunks: -367,8 +367,7 @@ def mix_stats_from_state(; -383,10 +382,6 @@ def mix_stats_from_state(; symbols: mix_stats_from_state, _mix_stats_impl, _npu_combine_premix，涉及 `mix_stats_from_state, _mix_stats_impl, _npu_combine_premix`；`test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +10/-7 (17 lines); hunks: -277,7 +277,7 @@ def _residual(self, rows=2):; -298,10 +298,11 @@ def fake_pre_dpskv4(*args, **kwargs):; symbols: _residual, test_npu_combine_folds_the_previous_premix_and_stashes_the_triplet, test_npu_combine_uses_previous_pre_mix_and_stashes_stats, fake_pre_dpskv4，涉及 `_residual, test_npu_combine_folds_the_previous_premix_and_stashes_the_triplet, test_npu_combine_uses_previous_pre_mix_and_stashes_stats`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +2/-25 (27 lines); hunks: -367,8 +367,7 @@ def mix_stats_from_state(; -383,10 +382,6 @@ def mix_stats_from_state(; symbols: mix_stats_from_state, _mix_stats_impl, _npu_combine_premix
  - `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +10/-7 (17 lines); hunks: -277,7 +277,7 @@ def _residual(self, rows=2):; -298,10 +298,11 @@ def fake_pre_dpskv4(*args, **kwargs):; symbols: _residual, test_npu_combine_folds_the_previous_premix_and_stashes_the_triplet, test_npu_combine_uses_previous_pre_mix_and_stashes_stats, fake_pre_dpskv4
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -367,8 +367,7 @@ def mix_stats_from_state(
-    The A5 NPU combine (``mhc_pre_dpskv4`` with ``cann_recipes_infer_cann920``,
-    see ``_npu_combine_premix``) predicts
+    The NPU combine (``mhc_pre_dpskv4``, see ``_npu_combine_premix``) predicts
@@ -383,10 +382,6 @@ def mix_stats_from_state(
-    if _is_npu and not is_npu_arch35() and hc.cfg.pre_from_prev:
-        from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import mix_stats_torch
diff -- test/registered/unit/models/test_deepseek_v4_platform_dispatch.py
@@ -277,7 +277,7 @@ def _residual(self, rows=2):
-    def test_npu_combine_folds_the_previous_premix_and_stashes_the_triplet(self):
+    def test_npu_combine_uses_previous_pre_mix_and_stashes_stats(self):
@@ -298,10 +298,11 @@ def fake_pre_dpskv4(*args, **kwargs):
-            patch.object(mhc, "is_npu_arch35", return_value=True),
+            patch.object(mhc, "is_npu_arch35", return_value=False),
+            self.assertIs(mhc.mix_stats_from_state(hc, x, state), state.stats)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +2/-25
  - tests: `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +10/-7
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- 链接: https://github.com/sgl-project/sglang/pull/53964
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/dsv4/test_dsv41_compact_verify.py`, `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/function_call/test_deepseekv41_detector.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`, `test/registered/unit/layers/test_dsv41_candidate_graph_variants.py` 等 18 个文件；关联提交 `356e47594239`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 982 个文件，+475/-152267，可读 patch 165295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +0/-787 (787 lines); hunks: -73,101 +73,6 @@ def _serving(; -187,76 +92,6 @@ def _prompt(self, chat, **fields):; symbols: _serving, TestAdapterRegistry, _context, _fast_tokenizer，涉及 `_serving, TestAdapterRegistry, _context`；`test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +1/-331 (332 lines); hunks: -1,18 +1,14; -111,332 +107,6 @@ def fail(**kwargs):; symbols: fail, test_non_cuda_nextn_completes_tensor_tail, test_non_cuda_dspark_uses_plain_input_norm, TestStageLifecycle，涉及 `fail, test_non_cuda_nextn_completes_tensor_tail, test_non_cuda_dspark_uses_plain_input_norm`；`test/registered/unit/models/test_deepseek_v4_amd_fused_mhc.py` modified +0/-313 (313 lines); hunks: -3,9 +3,7; -15,113 +13,6; symbols: TestAmdFusedMhcCrossLayerGating, test_tilelang_fuse_flag_enables_cross_layer_fusion, test_sm120_enables_fusion_with_tilelang_pre_disabled, test_no_sm120_still_requires_tilelang_pre，涉及 `TestAmdFusedMhcCrossLayerGating, test_tilelang_fuse_flag_enables_cross_layer_fusion, test_sm120_enables_fusion_with_tilelang_pre_disabled`；`test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` modified +0/-155 (155 lines); hunks: -10,17 +10,12; -109,90 +104,6 @@ class _PreparedModel(NS, LanguageModelInputPreparation):; symbols: _PreparedModel, TestDSV41MultimodalCP, test_cp_bcg_defers_image_batches_to_eager_vision_path, test_vision_megamoe_prefill_is_admitted，涉及 `_PreparedModel, TestDSV41MultimodalCP, test_cp_bcg_defers_image_batches_to_eager_vision_path`。
- 代码 diff 细节:
  - `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +0/-787 (787 lines); hunks: -73,101 +73,6 @@ def _serving(; -187,76 +92,6 @@ def _prompt(self, chat, **fields):; symbols: _serving, TestAdapterRegistry, _context, _fast_tokenizer
  - `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +1/-331 (332 lines); hunks: -1,18 +1,14; -111,332 +107,6 @@ def fail(**kwargs):; symbols: fail, test_non_cuda_nextn_completes_tensor_tail, test_non_cuda_dspark_uses_plain_input_norm, TestStageLifecycle
  - `test/registered/unit/models/test_deepseek_v4_amd_fused_mhc.py` modified +0/-313 (313 lines); hunks: -3,9 +3,7; -15,113 +13,6; symbols: TestAmdFusedMhcCrossLayerGating, test_tilelang_fuse_flag_enables_cross_layer_fusion, test_sm120_enables_fusion_with_tilelang_pre_disabled, test_no_sm120_still_requires_tilelang_pre
  - `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` modified +0/-155 (155 lines); hunks: -10,17 +10,12; -109,90 +104,6 @@ class _PreparedModel(NS, LanguageModelInputPreparation):; symbols: _PreparedModel, TestDSV41MultimodalCP, test_cp_bcg_defers_image_batches_to_eager_vision_path, test_vision_megamoe_prefill_is_admitted
  - `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` modified +0/-118 (118 lines); hunks: -7,9 +7,7; -214,32 +212,6 @@ def test_missing_cp_layout_fails_before_collective(self):; symbols: test_missing_cp_layout_fails_before_collective, test_full_cp_output_and_non_dspark_keep_original_metadata, test_non_cp_graph_tail_still_trims_padding, gather
- 关键代码摘录:

```diff
diff -- test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py
@@ -73,101 +73,6 @@ def _serving(
-class TestAdapterRegistry(CustomTestCase):
-    def _context(self, spec, tokenizer=None, default_kwargs=None):
-        from sglang.srt.entrypoints.openai import chat_encoding_adapters as registry
-        return registry.ChatEncodingAdapterContext(
-            chat_encoding_spec=spec,
-            tokenizer=tokenizer,
diff -- test/registered/unit/models/test_deepseek_v4_platform_dispatch.py
@@ -1,18 +1,14 @@
-import sys
-from types import ModuleType, SimpleNamespace
+from types import SimpleNamespace
-from sglang.srt.models import deepseek_v4_dspark as dspark
-from sglang.srt.models import deepseek_v4_mhc as mhc
-from sglang.srt.models import deepseek_v4_platform_stage as platform_stage
diff -- test/registered/unit/models/test_deepseek_v4_amd_fused_mhc.py
@@ -3,9 +3,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +0/-787; `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +1/-331; `test/registered/unit/models/test_deepseek_v4_amd_fused_mhc.py` modified +0/-313; `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` modified +0/-155; `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` modified +0/-118; `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +1/-100
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`, `test/registered/unit/models/test_deepseek_v4_amd_fused_mhc.py`, `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45465 - [Perf] [AMD] deepseek-v4.1: speed up encoder SWA replay on HIP (draft SWA ring, folded replay, in-place decode window)

- 链接: https://github.com/sgl-project/sglang/pull/45465
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `test/registered/unit/mem_cache/test_dsv41_request_window_direct.py`；关联提交 `9bc088b7dcd9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+354/-15，可读 patch 556 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +72/-10 (82 lines); hunks: -106,7 +106,10; -889,6 +892,10 @@ class DeepseekV4HipRadixBackend(; symbols: DeepseekV4HipRadixBackend, folds_encoder_swa_replay, __init__, init_forward_metadata_prefill，涉及 `DeepseekV4HipRadixBackend, folds_encoder_swa_replay, __init__`；`test/registered/unit/mem_cache/test_dsv41_request_window_direct.py` added +184/-0 (184 lines); hunks: -0,0 +1,184; symbols: make_pool, make_window, gather, TestRequestWindowDirect，涉及 `make_pool, make_window, gather`；`python/sglang/srt/mem_cache/dsv41_request_window.py` modified +62/-0 (62 lines); hunks: -41,6 +41,8 @@ class WindowLayout(msgspec.Struct, frozen=True):; -212,6 +214,54 @@ def window_layout(; symbols: WindowLayout, leading_rows, window_layout, direct_window_layout，涉及 `WindowLayout, leading_rows, window_layout`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +12/-4 (16 lines); hunks: -150,9 +150,17 @@ def is_dspark_spec() -> bool:; -1313,7 +1321,7 @@ def __init__(; symbols: is_dspark_spec, uses_draft_swa_ring, get_draft_swa_ring_size, __init__，涉及 `is_dspark_spec, uses_draft_swa_ring, get_draft_swa_ring_size`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +72/-10 (82 lines); hunks: -106,7 +106,10; -889,6 +892,10 @@ class DeepseekV4HipRadixBackend(; symbols: DeepseekV4HipRadixBackend, folds_encoder_swa_replay, __init__, init_forward_metadata_prefill
  - `test/registered/unit/mem_cache/test_dsv41_request_window_direct.py` added +184/-0 (184 lines); hunks: -0,0 +1,184; symbols: make_pool, make_window, gather, TestRequestWindowDirect
  - `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +62/-0 (62 lines); hunks: -41,6 +41,8 @@ class WindowLayout(msgspec.Struct, frozen=True):; -212,6 +214,54 @@ def window_layout(; symbols: WindowLayout, leading_rows, window_layout, direct_window_layout
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +12/-4 (16 lines); hunks: -150,9 +150,17 @@ def is_dspark_spec() -> bool:; -1313,7 +1321,7 @@ def __init__(; symbols: is_dspark_spec, uses_draft_swa_ring, get_draft_swa_ring_size, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -106,7 +106,10 @@
-from sglang.srt.mem_cache.dsv41_request_window import window_layout
+from sglang.srt.mem_cache.dsv41_request_window import (
+    direct_window_layout,
+    window_layout,
+)
@@ -889,6 +892,10 @@ class DeepseekV4HipRadixBackend(
diff -- test/registered/unit/mem_cache/test_dsv41_request_window_direct.py
@@ -0,0 +1,184 @@
+"""Direct (in-ring) decode / verify windows see and leave the same SWA state as the workspace path."""
+import unittest
+from types import SimpleNamespace
+import torch
+from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
+from sglang.srt.mem_cache.dsv41_request_window import (
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -41,6 +41,8 @@ class WindowLayout(msgspec.Struct, frozen=True):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +72/-10; `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +62/-0; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +12/-4
  - tests: `test/registered/unit/mem_cache/test_dsv41_request_window_direct.py` added +184/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/mem_cache/test_dsv41_request_window_direct.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50651 - [Feat] [NVIDIA] deepseek-v4.1: Honor --dsa-topk-backend flashinfer in the index-layer top-k

- 链接: https://github.com/sgl-project/sglang/pull/50651
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`, `test/registered/kernels/ops/attention/test_dsv41_topk_selector.py`, `test/registered/unit/layers/test_dsv41_full_topk_cp.py`；关联提交 `e7c7d66fd242`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+1477/-372，可读 patch 2820 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1 (8 lines); hunks: -93,6 +93,7; -1394,19 +1395,25 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/registered/unit/layers/test_dsv41_full_topk_cp.py` modified +3/-0 (3 lines); hunks: -6,8 +6,10; -30,6 +32,7 @@ def setUp(self):; symbols: setUp, _inputs，涉及 `setUp, _inputs`；`test/registered/kernels/ops/attention/test_dsv41_topk_selector.py` added +671/-0 (671 lines); hunks: -0,0 +1,671; symbols: make_selector, distinct_scores, peaked_scores, reference_columns，涉及 `make_selector, distinct_scores, peaked_scores`；`test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +56/-17 (73 lines); hunks: -19,9 +19,12; -43,6 +46,10; symbols: sgl_kernel_selector, Case, reference_blocks, publish_sparse，涉及 `sgl_kernel_selector, Case, reference_blocks`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1 (8 lines); hunks: -93,6 +93,7; -1394,19 +1395,25 @@ def __init__(; symbols: __init__
  - `test/registered/unit/layers/test_dsv41_full_topk_cp.py` modified +3/-0 (3 lines); hunks: -6,8 +6,10; -30,6 +32,7 @@ def setUp(self):; symbols: setUp, _inputs
  - `test/registered/kernels/ops/attention/test_dsv41_topk_selector.py` added +671/-0 (671 lines); hunks: -0,0 +1,671; symbols: make_selector, distinct_scores, peaked_scores, reference_columns
  - `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +56/-17 (73 lines); hunks: -19,9 +19,12; -43,6 +46,10; symbols: sgl_kernel_selector, Case, reference_blocks, publish_sparse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -93,6 +93,7 @@
+    TopKSelector,
@@ -1394,19 +1395,25 @@ def __init__(
+        self.dsa_topk_backend: DSATopKBackend = DSATopKBackend.resolve(model_runner)
+        low_ratio_topk_selector = TopKSelector(
+            self.dsa_topk_backend, device=self.device
+        )
diff -- test/registered/unit/layers/test_dsv41_full_topk_cp.py
@@ -6,8 +6,10 @@
+from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
+from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector
@@ -30,6 +32,7 @@ def setUp(self):
+                selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
diff -- test/registered/kernels/ops/attention/test_dsv41_topk_selector.py
@@ -0,0 +1,671 @@
+"""The DeepSeek V4.1 index-layer top-k selections under sgl-kernel and FlashInfer:
+each selects the reference picks on tie-free scores, FlashInfer's index tie-break
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-1
  - tests: `test/registered/unit/layers/test_dsv41_full_topk_cp.py` modified +3/-0; `test/registered/kernels/ops/attention/test_dsv41_topk_selector.py` added +671/-0; `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py` modified +56/-17
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_full_topk_cp.py`, `test/registered/kernels/ops/attention/test_dsv41_topk_selector.py`, `test/registered/kernels/ops/attention/test_dsv41_prefill_sparse_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51636 - [Perf] dsv41-flash: overlap decode-path projections and cut CUDA-graph memory

- 链接: https://github.com/sgl-project/sglang/pull/51636
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` 等 6 个文件；关联提交 `29e531403c3b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+853/-91，可读 patch 1410 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4.py` modified +159/-52 (211 lines); hunks: -11,6 +11,7; -75,6 +76,7; symbols: MqaAttentionBase, __init__, use_flashinfer_mxfp8_wo_b, _q_lora_quant_e8m0，涉及 `MqaAttentionBase, __init__, use_flashinfer_mxfp8_wo_b`；`test/registered/unit/models/test_deepseek_v4_engram_overlap.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: TestDeepseekV4EngramOverlap, _build_model_with_overlap, test_engram_kv_stream_honors_multi_stream_overlap_env, test_decode_and_verify_fallback_vs_hoisted_engram_path，涉及 `TestDeepseekV4EngramOverlap, _build_model_with_overlap, test_engram_kv_stream_honors_multi_stream_overlap_env`；`python/sglang/srt/models/deepseek_v4_dspark.py` modified +59/-3 (62 lines); hunks: -1,6 +1,7; -11,6 +12,11; symbols: _compute_q, forward, _use_fused_wo_a, _fused_rope_wo_a_wo_b，涉及 `_compute_q, forward, _use_fused_wo_a`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +46/-5 (51 lines); hunks: -386,7 +386,7 @@ def put(name, value):; -3603,8 +3603,11 @@ def forward_low_ratio_sources(; symbols: put, forward_low_ratio_sources, low_ratio_decode_index_positions, _forward_low_ratio_sources_cp，涉及 `put, forward_low_ratio_sources, low_ratio_decode_index_positions`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4.py` modified +159/-52 (211 lines); hunks: -11,6 +11,7; -75,6 +76,7; symbols: MqaAttentionBase, __init__, use_flashinfer_mxfp8_wo_b, _q_lora_quant_e8m0
  - `test/registered/unit/models/test_deepseek_v4_engram_overlap.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: TestDeepseekV4EngramOverlap, _build_model_with_overlap, test_engram_kv_stream_honors_multi_stream_overlap_env, test_decode_and_verify_fallback_vs_hoisted_engram_path
  - `python/sglang/srt/models/deepseek_v4_dspark.py` modified +59/-3 (62 lines); hunks: -1,6 +1,7; -11,6 +12,11; symbols: _compute_q, forward, _use_fused_wo_a, _fused_rope_wo_a_wo_b
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +46/-5 (51 lines); hunks: -386,7 +386,7 @@ def put(name, value):; -3603,8 +3603,11 @@ def forward_low_ratio_sources(; symbols: put, forward_low_ratio_sources, low_ratio_decode_index_positions, _forward_low_ratio_sources_cp
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +9/-1 (10 lines); hunks: -3493,9 +3493,17 @@ def _low_ratio_index_topk(; symbols: _low_ratio_index_topk
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -11,6 +11,7 @@
+    Dict,
@@ -75,6 +76,7 @@
+from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import index_q_and_weights
@@ -1018,6 +1020,9 @@ class MqaAttentionBase(nn.Module):
+    # ROCm q_norm state, read by _normalize_q_lora through _hip.q_norm_for_wq_b.
+    # __init__ resolves it from the quant config on HIP.
diff -- test/registered/unit/models/test_deepseek_v4_engram_overlap.py
@@ -0,0 +1,210 @@
+"""SGLANG_OPT_USE_MULTI_STREAM_OVERLAP gates DeepseekV4 Engram side stream. CPU only."""
+import unittest
+from contextlib import nullcontext
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
+import torch
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -1,6 +1,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +159/-52; `python/sglang/srt/models/deepseek_v4_dspark.py` modified +59/-3; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +46/-5; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +9/-1
  - tests: `test/registered/unit/models/test_deepseek_v4_engram_overlap.py` added +210/-0; `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_engram_overlap.py`, `test/registered/unit/models/test_deepseek_v41_bcg_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55336 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3 H200, DSV4.1 B300, Kimi-K3.1-Pro GB300)

- 链接: https://github.com/sgl-project/sglang/pull/55336
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `e452d7d5da3f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2029/-1149，可读 patch 4277 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1134/-61 (1195 lines); hunks: -1,26 +1,36; -2787,6 +2797,199 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1134/-61 (1195 lines); hunks: -1,26 +1,36; -2787,6 +2797,199 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx
@@ -1,26 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@1e6dd5bc3e58 plus open PRs #5063, #5312, #5346, #5354, #5364), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@e2bd14eadc46 plus open PRs #5063, #5312, #5346, #5364, #5366, #5371, #5380), with SA-specific settings removed.
- "generatedOn": "2026-12-03",
+ "generatedOn": "2026-12-04",
-  "main": "1e6dd5bc3e58962e33c8f70eae342744280ca271",
+  "main": "e2bd14eadc46b0fc2456680cb79b127331d06635",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1134/-61
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55393 - [Feat] [NPU] mHC: Use the fused mHC post kernel for DeepSeek V4.1 on Ascend A2

- 链接: https://github.com/sgl-project/sglang/pull/55393
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4_mhc.py`；关联提交 `77a05c70cf7c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-7，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +1/-7 (8 lines); hunks: -662,17 +662,11 @@ def post(; symbols: post，涉及 `post`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v4_mhc.py` modified +1/-7 (8 lines); hunks: -662,17 +662,11 @@ def post(; symbols: post
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -662,17 +662,11 @@ def post(
-        if cfg.pre_from_prev:
-            if not is_npu_arch35():
-                from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import post_torch
-                return post_torch(x, residual, post_mix, comb)
+        if cfg.pre_from_prev and is_npu_arch35():
-        # DSV4: the sgl_kernel_npu wrapper owns the pre-950 / Ascend 950
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_v4_mhc.py` modified +1/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4_mhc.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/attention/unittests/dsv4/test_deepseek_v4.py`, `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` 等 31 个文件；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashDP2EP2DSpark，涉及 `TestDSV41FlashDP2EP2DSpark`；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashEncoderBoundedBCG，涉及 `TestDSV41FlashEncoderBoundedBCG`；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashTrtllmBoundedBCG，涉及 `TestDSV41FlashTrtllmBoundedBCG`；`test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashDP2EP2DSpark
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashEncoderBoundedBCG
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: TestDSV41FlashTrtllmBoundedBCG
  - `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7
  - `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py` modified +1/-1 (2 lines); hunks: -19,7 +19,7
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py
@@ -10,7 +10,7 @@
-register_cuda_ci(est_time=600, stage="extra-b", runner_config="2-gpu-gb300")
+register_cuda_ci(est_time=1159, stage="extra-b", runner_config="2-gpu-gb300")
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py
@@ -10,7 +10,7 @@
-register_cuda_ci(est_time=600, stage="extra-b", runner_config="2-gpu-gb300")
+register_cuda_ci(est_time=963, stage="extra-b", runner_config="2-gpu-gb300")
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py
@@ -10,7 +10,7 @@
-register_cuda_ci(est_time=600, stage="extra-b", runner_config="2-gpu-gb300")
+register_cuda_ci(est_time=762, stage="extra-b", runner_config="2-gpu-gb300")
diff -- test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py
@@ -22,7 +22,7 @@
-register_cuda_ci(est_time=472, stage="extra-b", runner_config="4-gpu-b200")
+register_cuda_ci(est_time=704, stage="extra-b", runner_config="4-gpu-b200")
diff -- test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py
@@ -19,7 +19,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200_trtllm.py` modified +1/-1; `test/registered/e2e/models/test_deepseek_v4_flash_fp4_h200.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_encoder_bcg.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_trtllm_bounded_bcg.py`, `test/registered/e2e/models/test_deepseek_v4_flash_fp4_b200.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52723 - [Feat] [NPU] Engram: offload DSV4.1 tables to the memfabric acc_offload host pool(A3/A5)

- 链接: https://github.com/sgl-project/sglang/pull/52723
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `f482a3b200a6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1838/-20，可读 patch 2032 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +14/-2 (16 lines); hunks: -1,11 +1,14; -77,6 +80,10 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; symbols: _resolve_engram_config，涉及 `_resolve_engram_config`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +14/-2 (16 lines); hunks: -1,11 +1,14; -77,6 +80,10 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; symbols: _resolve_engram_config
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -1,11 +1,14 @@
+import dataclasses
+    EngramPlacement,
+    EngramPoolConfig,
@@ -77,6 +80,10 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:
+    if config.pool is not None and not is_npu():
+        raise ValueError("--engram-config: pool requires an NPU server")
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +14/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54083 - [Fix] multimodal: Reject unmatched DeepSeek-V4.1 images before loading

- 链接: https://github.com/sgl-project/sglang/pull/54083
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/deepseek_v41.py`, `test/registered/unit/multimodal/test_deepseek_v41_processor.py`；关联提交 `ce7eb3ed230a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+33/-7，可读 patch 71 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/multimodal/test_deepseek_v41_processor.py` modified +20/-1 (21 lines); hunks: -155,7 +155,9 @@ def test_tokenized_prompt_counts_placeholders_by_id(self):; -168,6 +170,23 @@ def test_text_prompt_counts_placeholders_by_spelling(self):; symbols: test_tokenized_prompt_counts_placeholders_by_id, test_text_prompt_counts_placeholders_by_spelling, test_text_prompt_rejects_images_without_placeholders, test_empty_tokenized_prompt_rejects_images_before_loading，涉及 `test_tokenized_prompt_counts_placeholders_by_id, test_text_prompt_counts_placeholders_by_spelling, test_text_prompt_rejects_images_without_placeholders`；`python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +13/-6 (19 lines); hunks: -73,10 +73,18 @@ def preprocess_fingerprint_payload(self):; -85,11 +93,10 @@ async def process_mm_data_async(; symbols: preprocess_fingerprint_payload, process_mm_data_async，涉及 `preprocess_fingerprint_payload, process_mm_data_async`。
- 代码 diff 细节:
  - `test/registered/unit/multimodal/test_deepseek_v41_processor.py` modified +20/-1 (21 lines); hunks: -155,7 +155,9 @@ def test_tokenized_prompt_counts_placeholders_by_id(self):; -168,6 +170,23 @@ def test_text_prompt_counts_placeholders_by_spelling(self):; symbols: test_tokenized_prompt_counts_placeholders_by_id, test_text_prompt_counts_placeholders_by_spelling, test_text_prompt_rejects_images_without_placeholders, test_empty_tokenized_prompt_rejects_images_before_loading
  - `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +13/-6 (19 lines); hunks: -73,10 +73,18 @@ def preprocess_fingerprint_payload(self):; -85,11 +93,10 @@ async def process_mm_data_async(; symbols: preprocess_fingerprint_payload, process_mm_data_async
- 关键代码摘录:

```diff
diff -- test/registered/unit/multimodal/test_deepseek_v41_processor.py
@@ -155,7 +155,9 @@ def test_tokenized_prompt_counts_placeholders_by_id(self):
-        with self.assertRaisesRegex(ValueError, "placeholders and images must match"):
+        with self.assertRaisesRegex(
+            ValueError, "1 image placeholders but 2 image inputs"
+        ):
@@ -168,6 +170,23 @@ def test_text_prompt_counts_placeholders_by_spelling(self):
+    def test_text_prompt_rejects_images_without_placeholders(self):
diff -- python/sglang/srt/multimodal/processors/deepseek_v41.py
@@ -73,10 +73,18 @@ def preprocess_fingerprint_payload(self):
-        if isinstance(input_text, list):
-            # Decoded text spells image-token text like a placeholder; the IDs
-            # tell them apart, so the count below is the alignment check.
-            ids = input_text
+        is_tokenized = isinstance(input_text, list)
+        ids = input_text if is_tokenized else self._processor.encode(input_text)
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/multimodal/test_deepseek_v41_processor.py` modified +20/-1
  - runtime: `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +13/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/multimodal/test_deepseek_v41_processor.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54082 - [Fix] multimodal: Preserve narrow images in DeepSeek-V4.1 preprocessing

- 链接: https://github.com/sgl-project/sglang/pull/54082
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/deepseek_v41_image_processing.py`, `test/registered/unit/multimodal/test_deepseek_v41_processor.py`；关联提交 `55a80d98c419`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+83/-18，可读 patch 162 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/multimodal/test_deepseek_v41_processor.py` modified +56/-0 (56 lines); hunks: -6,11 +6,15; -53,6 +57,58 @@ def _text(value):; symbols: _text, TestDeepseekV41ImageResize, test_narrow_image_retains_one_pixel_of_content, test_one_pixel_wide_image_resize_preserves_pixel_values，涉及 `_text, TestDeepseekV41ImageResize, test_narrow_image_retains_one_pixel_of_content`；`python/sglang/srt/multimodal/deepseek_v41_image_processing.py` modified +27/-18 (45 lines); hunks: -14,7 +14,7; -100,17 +100,17 @@ def to_rgb(image: Image.Image) -> Image.Image:; symbols: to_rgb, patchify_image, image_token_types, prepare_image，涉及 `to_rgb, patchify_image, image_token_types`。
- 代码 diff 细节:
  - `test/registered/unit/multimodal/test_deepseek_v41_processor.py` modified +56/-0 (56 lines); hunks: -6,11 +6,15; -53,6 +57,58 @@ def _text(value):; symbols: _text, TestDeepseekV41ImageResize, test_narrow_image_retains_one_pixel_of_content, test_one_pixel_wide_image_resize_preserves_pixel_values
  - `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` modified +27/-18 (45 lines); hunks: -14,7 +14,7; -100,17 +100,17 @@ def to_rgb(image: Image.Image) -> Image.Image:; symbols: to_rgb, patchify_image, image_token_types, prepare_image
- 关键代码摘录:

```diff
diff -- test/registered/unit/multimodal/test_deepseek_v41_processor.py
@@ -6,11 +6,15 @@
+import torch
+    materialize_image_gpu,
+    patchify_image,
+    prepare_image_gpu,
@@ -53,6 +57,58 @@ def _text(value):
+class TestDeepseekV41ImageResize(CustomTestCase):
diff -- python/sglang/srt/multimodal/deepseek_v41_image_processing.py
@@ -14,7 +14,7 @@
-from PIL import Image, ImageOps
+from PIL import Image
@@ -100,17 +100,17 @@ def to_rgb(image: Image.Image) -> Image.Image:
-    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(
-        image.width, image.height, args
-    )
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/multimodal/test_deepseek_v41_processor.py` modified +56/-0
  - runtime: `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` modified +27/-18
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/multimodal/test_deepseek_v41_processor.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54096 - [Test] dsv41: Pin a quoted image placeholder rendering as text

- 链接: https://github.com/sgl-project/sglang/pull/54096
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`；关联提交 `f9cea204fa2b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+46/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +46/-0 (46 lines)。
- 代码 diff 细节:
  - `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +46/-0 (46 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +46/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54072 - [Fix] function_call: Localize root $ref in model structural tags for DeepSeek V4.1

- 链接: https://github.com/sgl-project/sglang/pull/54072
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_deepseekv41_detector.py`；关联提交 `4f2c93ef3667`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+292/-72，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +182/-0 (182 lines)；`python/sglang/srt/function_call/utils.py` modified +97/-0 (97 lines)；`python/sglang/srt/function_call/kimik3_structural_tag.py` modified +2/-71 (73 lines)；`python/sglang/srt/function_call/base_format_detector.py` modified +11/-1 (12 lines)。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +182/-0 (182 lines)
  - `python/sglang/srt/function_call/utils.py` modified +97/-0 (97 lines)
  - `python/sglang/srt/function_call/kimik3_structural_tag.py` modified +2/-71 (73 lines)
  - `python/sglang/srt/function_call/base_format_detector.py` modified +11/-1 (12 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +182/-0
  - runtime: `python/sglang/srt/function_call/utils.py` modified +97/-0; `python/sglang/srt/function_call/kimik3_structural_tag.py` modified +2/-71; `python/sglang/srt/function_call/base_format_detector.py` modified +11/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_deepseekv41_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51267 - [Perf] [AMD] dsv41: Run the gfx950 mHC boundary as one aiter FlyDSL mega-mHC launch (3/5)

- 链接: https://github.com/sgl-project/sglang/pull/51267
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py`；关联提交 `220ab4cbb3c6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+186/-14，可读 patch 255 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +148/-0 (148 lines); hunks: -36,7 +36,13; -507,6 +513,148 @@ def hc_boundary(; symbols: hc_boundary, HcMixes, __init__, materialize，涉及 `hc_boundary, HcMixes, __init__`；`python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +33/-14 (47 lines); hunks: -21,11 +21,14; -695,18 +698,28 @@ def forward_hc_pre_from_prev_fused_boundary(; symbols: forward_hc_pre_from_prev_fused_boundary，涉及 `forward_hc_pre_from_prev_fused_boundary`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +148/-0 (148 lines); hunks: -36,7 +36,13; -507,6 +513,148 @@ def hc_boundary(; symbols: hc_boundary, HcMixes, __init__, materialize
  - `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +33/-14 (47 lines); hunks: -21,11 +21,14; -695,18 +698,28 @@ def forward_hc_pre_from_prev_fused_boundary(; symbols: forward_hc_pre_from_prev_fused_boundary
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py
@@ -36,7 +36,13 @@
+    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
+        Fp8GridActivation,
+        Mxfp8Activation,
+    )
+        _ffn_norm_emits_mxfp8,
+        _mxfp8_consumer,
diff -- python/sglang/srt/models/deepseek_v4_platform_stage.py
@@ -21,11 +21,14 @@
+    can_use_mega_mhc,
+    mega_hc_boundary_input_norm,
+    mega_hc_boundary_post_attention_norm,
@@ -695,18 +698,28 @@ def forward_hc_pre_from_prev_fused_boundary(
-    residual, x, attn_coefficients = make_amd_hc_boundary(
-        layer,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py` modified +148/-0; `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +33/-14
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51268 - [Perf] [AMD] dsv41: Sparse attention on aiter opus for the V41_NEW KV layout (4/5)

- 链接: https://github.com/sgl-project/sglang/pull/51268
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `eca8f5490d60`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+510/-14，可读 patch 673 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +29/-7 (36 lines); hunks: -14,6 +14,7; -117,6 +118,22 @@ def wq_b_unroped(attn, q) -> torch.Tensor:; symbols: wq_b_unroped, rope_q_in_attention, compute_q_b, skip_head_pad，涉及 `wq_b_unroped, rope_q_in_attention, compute_q_b`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +25/-1 (26 lines); hunks: -56,6 +56,7; -101,6 +102,7; symbols: _forward_attention，涉及 `_forward_attention`；`python/sglang/srt/models/deepseek_v4.py` modified +15/-2 (17 lines); hunks: -2593,8 +2593,15 @@ def _forward_prepare(; -2914,6 +2921,7 @@ def forward(; symbols: _forward_prepare, forward，涉及 `_forward_prepare, forward`；`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +11/-3 (14 lines); hunks: -242,11 +242,19 @@ def select_dsv4_kv_layout() -> Tuple[KVLayout, Optional[st...; symbols: select_dsv4_kv_layout，涉及 `select_dsv4_kv_layout`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +29/-7 (36 lines); hunks: -14,6 +14,7; -117,6 +118,22 @@ def wq_b_unroped(attn, q) -> torch.Tensor:; symbols: wq_b_unroped, rope_q_in_attention, compute_q_b, skip_head_pad
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +25/-1 (26 lines); hunks: -56,6 +56,7; -101,6 +102,7; symbols: _forward_attention
  - `python/sglang/srt/models/deepseek_v4.py` modified +15/-2 (17 lines); hunks: -2593,8 +2593,15 @@ def _forward_prepare(; -2914,6 +2921,7 @@ def forward(; symbols: _forward_prepare, forward
  - `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +11/-3 (14 lines); hunks: -242,11 +242,19 @@ def select_dsv4_kv_layout() -> Tuple[KVLayout, Optional[st...; symbols: select_dsv4_kv_layout
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py
@@ -14,6 +14,7 @@
+    hip_kv_layout_interleaved,
@@ -117,6 +118,22 @@ def wq_b_unroped(attn, q) -> torch.Tensor:
+def rope_q_in_attention(num_tokens: int, forward_batch) -> bool:
+    """Whether the query RoPE the K store launch would apply moves into the attention's q
+    MXFP8 quant instead (SGLANG_HIP_DSV41_Q_ROPE_QUANT): the V4.1 interleaved aiter_sparse
+    route, which takes q_rope_freqs, from MIN_TOKENS rows (below that the K launch ropes q
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -56,6 +56,7 @@
+from sglang.kernels.ops.attention.dsv4.q_rope_quant_hip import rope_q_inplace
@@ -101,6 +102,7 @@
+    hip_kv_layout_interleaved,
@@ -3318,10 +3320,13 @@ def _forward_attention(
+        q_rope_freqs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
-        to the last freqs_real.shape[-1] dims of every output head."""
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -2593,8 +2593,15 @@ def _forward_prepare(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py` modified +29/-7; `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +25/-1; `python/sglang/srt/models/deepseek_v4.py` modified +15/-2; `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +11/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49563 - [Perf] [AMD] dsv4: Decoder tail graphs and any-context breakable prefill graph for V4.1 on HIP

- 链接: https://github.com/sgl-project/sglang/pull/49563
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/models/deepseek_v4_replay_tail.py`, `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py`, `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py`；关联提交 `f83de775b3c0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+811/-55，可读 patch 1114 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py` added +426/-0 (426 lines); hunks: -0,0 +1,426; symbols: _backend, init_forward_metadata_prefill, _batches, batch，涉及 `_backend, init_forward_metadata_prefill, _batches`；`python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +272/-33 (305 lines); hunks: -163,9 +163,6 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGN...; -719,6 +716,9 @@ class DSV4Metadata:; symbols: _pad_last_dim, DSV4Metadata, core_metadata, copy_，涉及 `_pad_last_dim, DSV4Metadata, core_metadata`；`python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +99/-7 (106 lines); hunks: -62,16 +62,19; -129,13 +132,30 @@ def _flatten_state(state: HcState):; symbols: _flatten_state, rebuild, maybe_create，涉及 `_flatten_state, rebuild, maybe_create`；`python/sglang/srt/models/deepseek_v4.py` modified +3/-1 (4 lines); hunks: -2649,7 +2649,9 @@ def _forward_prepare(; symbols: _forward_prepare，涉及 `_forward_prepare`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py` added +426/-0 (426 lines); hunks: -0,0 +1,426; symbols: _backend, init_forward_metadata_prefill, _batches, batch
  - `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +272/-33 (305 lines); hunks: -163,9 +163,6 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGN...; -719,6 +716,9 @@ class DSV4Metadata:; symbols: _pad_last_dim, DSV4Metadata, core_metadata, copy_
  - `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +99/-7 (106 lines); hunks: -62,16 +62,19; -129,13 +132,30 @@ def _flatten_state(state: HcState):; symbols: _flatten_state, rebuild, maybe_create
  - `python/sglang/srt/models/deepseek_v4.py` modified +3/-1 (4 lines); hunks: -2649,7 +2649,9 @@ def _forward_prepare(; symbols: _forward_prepare
  - `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py` modified +11/-14 (25 lines); hunks: -190,8 +190,12 @@ def attention(forward_batch):; -209,7 +213,7 @@ def attention(forward_batch):; symbols: attention
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py
@@ -0,0 +1,426 @@
+"""Decoder SWA bounded replay inside the HIP breakable prefill CUDA graph: the
+late-layer tail block's persistent buffers, its padding rows, and the tail switch."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import MagicMock, patch
+import torch
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -163,9 +163,6 @@ def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGNED_SIZE) -> T:
-# DeepSeek-V4.1's prefill graph metadata width when the user sets no
-# cuda_graph_config[prefill].max_seq_len; longer contexts run eager.
-_PREFILL_GRAPH_DEFAULT_MAX_SEQ_LEN = 16 * 1024
@@ -719,6 +716,9 @@ class DSV4Metadata:
+    # Captured with the late layers on a tail block (decoder SWA bounded replay
+    # inside the prefill CUDA graph); replay rebuilds the tail metadata iff set.
diff -- python/sglang/srt/models/deepseek_v4_replay_tail.py
@@ -62,16 +62,19 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py` added +426/-0; `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py` modified +11/-14
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +272/-33; `python/sglang/srt/models/deepseek_v4_replay_tail.py` modified +99/-7; `python/sglang/srt/models/deepseek_v4.py` modified +3/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py`, `test/registered/attention/unittests/dsv4/test_dsv41_bcg_hip.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54322 - [Perf] [SM80] deepseek_v4: Fuse the indexer head scores into one kernel on SM80

- 链接: https://github.com/sgl-project/sglang/pull/54322
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`；关联提交 `11239168397e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+258/-1，可读 patch 309 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +9/-1 (10 lines); hunks: -11,7 +11,10; -23,6 +26,7; symbols: scores，涉及 `scores`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +9/-1 (10 lines); hunks: -11,7 +11,10; -23,6 +26,7; symbols: scores
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -11,7 +11,10 @@
-from sglang.kernels.ops.attention.dsv4.index_score_reduce import reduce_head_scores
+from sglang.kernels.ops.attention.dsv4.index_score_reduce import (
+    fused_head_scores,
+    reduce_head_scores,
+)
@@ -23,6 +26,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +9/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56062 - [Doc] [NVIDIA] cookbook: Add Vera Rubin recipe for DeepSeek-V4.1-Flash-1017

- 链接: https://github.com/sgl-project/sglang/pull/56062
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/scripts/tests/deepseek-v4_1-playground.test.mjs`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `371a13af3d9b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+55/-5，可读 patch 105 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +21/-3 (24 lines); hunks: -17,10 +17,10 @@ export const config = {; -70,11 +70,14 @@ export const config = {；`docs/scripts/tests/deepseek-v4_1-playground.test.mjs` modified +32/-0 (32 lines); hunks: -155,3 +155,35 @@ test("A5 Cookbook exposes only Python mode and has no A5 Do...；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -1,6 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +21/-3 (24 lines); hunks: -17,10 +17,10 @@ export const config = {; -70,11 +70,14 @@ export const config = {
  - `docs/scripts/tests/deepseek-v4_1-playground.test.mjs` modified +32/-0 (32 lines); hunks: -155,3 +155,35 @@ test("A5 Cookbook exposes only Python mode and has no A5 Do...
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -1,6 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -17,10 +17,10 @@ export const config = {
-  supportedHardware: ["h200", "b200", "b300", "gb300", "mi355x", "rtxpro6000", "a3", "a5"],
+  supportedHardware: ["h200", "b200", "b300", "gb300", "vera-rubin", "mi355x", "rtxpro6000", "a3", "a5"],
-  // RTX PRO 6000 (SM120, Blackwell workstation) is not in the shared catalog.
+    { id: "vera-rubin", label: "Vera Rubin", vram: "288GB", vendor: "rubin" },
@@ -70,11 +70,14 @@ export const config = {
+    "vera-rubin": "nvcr.io/nvidia/sglang:26.11-py3",
diff -- docs/scripts/tests/deepseek-v4_1-playground.test.mjs
@@ -155,3 +155,35 @@ test("A5 Cookbook exposes only Python mode and has no A5 Docker recipe", () => {
+test("Vera Rubin recipe uses the Hugging Face checkpoint and model context default", () => {
+  const selection = { hw: "vera-rubin", variant: "flash-1017", quant: "fp4", strategy: "balanced", nodes: "single" };
+  const source = readFileSync(new URL("src/snippets/_deployment.jsx", root), "utf8");
+  const start = source.indexOf("// ==== COMMAND ENGINE ====");
+  const end = source.indexOf("// ==== end COMMAND ENGINE ====");
+  assert.ok(start >= 0 && end > start);
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +21/-3; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1
  - tests: `docs/scripts/tests/deepseek-v4_1-playground.test.mjs` modified +32/-0
- 验证与风险: 选中的变更文件包含测试 `docs/scripts/tests/deepseek-v4_1-playground.test.mjs`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55088 - [Perf] [AMD] deepseek-v4.1: Default decoder SWA bounded replay on for PD prefill on ROCm

- 链接: https://github.com/sgl-project/sglang/pull/55088
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `a7771e894d8b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-3，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-2 (4 lines); hunks: -468,8 +468,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features，涉及 `validate_deepseek_v41_features`；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -106,7 +106,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/dee...。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-2 (4 lines); hunks: -468,8 +468,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -106,7 +106,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/dee...
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -468,8 +468,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
-        # Both PD roles run it on CUDA; PD on ROCm has not been run with it.
-        and (cfg.disaggregation_mode == "null" or get_platform().is_cuda)
+        # Both PD roles run it on CUDA; ROCm PD decode has not been validated with it.
+        and (cfg.disaggregation_mode != "decode" or get_platform().is_cuda)
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -106,7 +106,7 @@ import { agentx } from "/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx";
-**SWA bounded replay.** Decoder SWA bounded replay runs the early layers over the whole extend and the late layers over only each request’s last 128 tokens, sharing late-layer KV
+**SWA bounded replay.** Decoder SWA bounded replay runs the early layers over the whole extend and the late layers over only each request’s last 128 tokens, sharing late-layer KV
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +2/-2
  - docs: `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55257 - [Feat] [NPU] engram: Support host offload for DeepSeek-V4.1 INT8 tables

- 链接: https://github.com/sgl-project/sglang/pull/55257
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；关联提交 `b3975ef8a920`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+731/-119，可读 patch 1115 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-2 (8 lines); hunks: -7,7 +7,6; -80,9 +79,14 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; symbols: _resolve_engram_config，涉及 `_resolve_engram_config`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-2 (8 lines); hunks: -7,7 +7,6; -80,9 +79,14 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:; symbols: _resolve_engram_config
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -7,7 +7,6 @@
-    EngramPlacement,
@@ -80,9 +79,14 @@ def _resolve_engram_config(server_args: ServerArgs) -> None:
+    if config.host_uva and (
+        cfg.load_format == "remote_instance"
+        or cfg.remote_instance_weight_loader_start_seed_via_transfer_engine
+    ):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +6/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54661 - [Doc] [Ascend] DeepSeek-V4.1: Update Mooncake PD tutorial and add HiCache setup

- 链接: https://github.com/sgl-project/sglang/pull/54661
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx`；关联提交 `6e79c062efa2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+461/-9，可读 patch 510 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx` modified +461/-9 (470 lines); hunks: -1,7 +1,7; -14,7 +14,7 @@ so image inputs are not enabled. For more model details, see the。
- 代码 diff 细节:
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx` modified +461/-9 (470 lines); hunks: -1,7 +1,7; -14,7 +14,7 @@ so image inputs are not enabled. For more model details, see the
- 关键代码摘录:

```diff
diff -- docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx
@@ -1,7 +1,7 @@
-  description: "Deploy DeepSeek-V4.1-Flash on Ascend A3 Series and 950PR/DT Series NPUs with SGLang using a unified, non-PD service."
+  description: "Deploy DeepSeek-V4.1-Flash on Ascend A3 Series and 950PR/DT Series NPUs with SGLang."
@@ -14,7 +14,7 @@ so image inputs are not enabled. For more model details, see the
-Prefill and decode run in one service; Prefill-Decode (PD) disaggregation is not configured.
+This guide includes a unified service setup and an optional Mooncake Prefill-Decode (PD) setup.
@@ -119,6 +119,8 @@ docker exec -it "$NAME" bash
```

- 提取文件（未人工审阅）:
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx` modified +461/-9
- 验证与风险: 该 PR 主要落在文档/示例 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56967 - [Doc] [AMD] cookbook: Align DeepSeek-V4.1-Flash MI355X AgentX with InferenceX #5503

- 链接: https://github.com/sgl-project/sglang/pull/56967
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx`；关联提交 `57ef52f8e435`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+570/-140，可读 patch 729 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx` added +566/-0 (566 lines); hunks: -0,0 +1,566；`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +4/-140 (144 lines); hunks: -93,8 +93,9 @@ Agentic workloads, such as coding agents and other multi-turn,...; -229,148 +230,11 @@ To enable HiCache, open the **HiCache** card in the [Play...。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx` added +566/-0 (566 lines); hunks: -0,0 +1,566
  - `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +4/-140 (144 lines); hunks: -93,8 +93,9 @@ Agentic workloads, such as coding agents and other multi-turn,...; -229,148 +230,11 @@ To enable HiCache, open the **HiCache** card in the [Play...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx
@@ -0,0 +1,566 @@
+// Hand-maintained: MI355X AgentX launches of DeepSeek-V4.1-Flash (SGLang only), rendered with the
+// NVIDIA snapshot in one explorer. Same encoding as the generated agentx/ files (see _agentx.jsx).
+// The commands are SemiAnalysisAI/InferenceX#5503's MI355X recipe: TP2 c1-c32, TP4 c1-c16, DP2 c32-c64 and
+// DEP2 (HiCache) c128-c256, each point as srt-slurm resolves it, minus --served-model-name (the
+// model path) and the Python launcher variables.
+export const agentxMi355x = {
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -93,8 +93,9 @@ Agentic workloads, such as coding agents and other multi-turn, tool-using assist
+import { agentxMi355x } from "/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx";
-<AgentX data={agentx} />
+<AgentX data={[agentx, agentxMi355x]} />
@@ -229,148 +230,11 @@ To enable HiCache, open the **HiCache** card in the [Playground above](#playgrou
-The card is not offered on MI355X: hierarchical cache has not been validated on ROCm for this model yet.
+The Playground card is not offered on MI355X: hierarchical cache has not been validated on ROCm for this model yet.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx` added +566/-0; `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +4/-140
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #52593 - [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark

- 链接: https://github.com/sgl-project/sglang/pull/52593
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`, `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py`；关联提交 `3051a62e879b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 70 个文件，+5174/-276，可读 patch 7360 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py` modified +2/-1 (3 lines); hunks: -70,13 +70,14 @@ def test_glued_refuses_a_new_constant_inside_a_capture(self):; symbols: test_glued_refuses_a_new_constant_inside_a_capture, TestGlueCaptureFailure, _run_through_capture, test_strict_raises，涉及 `test_glued_refuses_a_new_constant_inside_a_capture, TestGlueCaptureFailure, _run_through_capture`；`test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1 (2 lines); hunks: -16,7 +16,7; symbols: TestDSV41FlashDP2EP2DSpark，涉及 `TestDSV41FlashDP2EP2DSpark`；`python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py` modified +5/-0 (5 lines); hunks: -6,6 +6,7; -14,6 +15,10。
- 代码 diff 细节:
  - `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py` modified +2/-1 (3 lines); hunks: -70,13 +70,14 @@ def test_glued_refuses_a_new_constant_inside_a_capture(self):; symbols: test_glued_refuses_a_new_constant_inside_a_capture, TestGlueCaptureFailure, _run_through_capture, test_strict_raises
  - `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1 (2 lines); hunks: -16,7 +16,7; symbols: TestDSV41FlashDP2EP2DSpark
  - `python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py` modified +5/-0 (5 lines); hunks: -6,6 +6,7; -14,6 +15,10
- 关键代码摘录:

```diff
diff -- test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py
@@ -70,13 +70,14 @@ def test_glued_refuses_a_new_constant_inside_a_capture(self):
+        backend.requires_eager_metadata_for.return_value = False
-                glue.run(backend, fb_view=None, key=1)
+                glue.run(backend, fb_view=SimpleNamespace(forward_mode=None), key=1)
diff -- test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py
@@ -16,7 +16,7 @@
-    DSPARK with DP attention does not support the DeepEP backend.
+    This recipe intentionally uses A2A none; CUDA DeepEP requires STATIC verify.
diff -- python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py
@@ -6,6 +6,7 @@
+    register_dspark_dp_a2a_backends,
@@ -14,6 +15,10 @@
+register_dspark_dp_a2a_backends(
+    "DeepseekV4ForCausalLM", ("none", "megamoe", "mori", "deepep")
+)
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py` modified +2/-1; `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py` modified +1/-1
  - runtime: `python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/model_executor/runner/test_dsv41_draft_metadata_glue.py`, `test/registered/e2e/models/test_deepseek_v41_flash_gb300_dp2ep2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52849 - [Feat] [NPU] DSpark: Enable DeepSeek V4.1 compact verify on Ascend A3 and A5

- 链接: https://github.com/sgl-project/sglang/pull/52849
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；关联提交 `69a52d5723f0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+274/-97，可读 patch 740 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +92/-37 (129 lines); hunks: -155,11 +155,12 @@ def _replay_decode_rows(batch, live):; -727,11 +728,14 @@ def test_index_page_table_expands_to_the_index_pool_page(s...; symbols: _replay_decode_rows, test_index_page_table_expands_to_the_index_pool_page, TestGraphBuffers, test_init_allocates_stable_buffers_and_dispatch_tables，涉及 `_replay_decode_rows, test_index_page_table_expands_to_the_index_pool_page, TestGraphBuffers`；`python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` modified +135/-53 (188 lines); hunks: -40,6 +40,7; -1959,7 +1960,41 @@ def keep(key: str, metadata: torch.Tensor) -> None:; symbols: keep, _dsv41_ragged_live_mask, _dsv41_live_row_mask, _dsv41_a3_query_tokens，涉及 `keep, _dsv41_ragged_live_mask, _dsv41_live_row_mask`；`python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py` modified +25/-0 (25 lines); hunks: -72,6 +72,31 @@ def triton(; symbols: triton，涉及 `triton`。
- 代码 diff 细节:
  - `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +92/-37 (129 lines); hunks: -155,11 +155,12 @@ def _replay_decode_rows(batch, live):; -727,11 +728,14 @@ def test_index_page_table_expands_to_the_index_pool_page(s...; symbols: _replay_decode_rows, test_index_page_table_expands_to_the_index_pool_page, TestGraphBuffers, test_init_allocates_stable_buffers_and_dispatch_tables
  - `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` modified +135/-53 (188 lines); hunks: -40,6 +40,7; -1959,7 +1960,41 @@ def keep(key: str, metadata: torch.Tensor) -> None:; symbols: keep, _dsv41_ragged_live_mask, _dsv41_live_row_mask, _dsv41_a3_query_tokens
  - `python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py` modified +25/-0 (25 lines); hunks: -72,6 +72,31 @@ def triton(; symbols: triton
- 关键代码摘录:

```diff
diff -- test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
@@ -155,11 +155,12 @@ def _replay_decode_rows(batch, live):
+        actual_seq_lengths_q_pa=torch.arange(len(live) + 1, dtype=torch.int32),
-        metadata, bs=len(live), tokens_per_req=1, device="cpu"
+        metadata, bs=len(live), tokens_per_req=1, device="cpu", num_tokens=len(live)
@@ -727,11 +728,14 @@ def test_index_page_table_expands_to_the_index_pool_page(self):
-        metadata = SimpleNamespace(block_tables=torch.zeros((4, 2), dtype=torch.int32))
+        metadata = SimpleNamespace(
diff -- python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py
@@ -40,6 +40,7 @@
+    ragged_verify_token_rows,
@@ -1959,7 +1960,41 @@ def keep(key: str, metadata: torch.Tensor) -> None:
+    def _dsv41_ragged_live_mask(
+        layout,
+        *,
+        num_tokens: int,
diff -- python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py
@@ -72,6 +72,31 @@ def triton(
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +92/-37
  - runtime: `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` modified +135/-53; `python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py` modified +25/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #56203 - [Test] deepseek-v4.1: Cover per-request SWA replay in the DP graph vote

- 链接: https://github.com/sgl-project/sglang/pull/56203
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `f707b83d49d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+7/-0，可读 patch 14 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +7/-0 (7 lines); hunks: -169,6 +169,13 @@ def test_folded_replay_rows_count_against_the_tail_block(se...; symbols: test_folded_replay_rows_count_against_the_tail_block, test_graph_vote_keeps_replay_with_its_request, TestTailReadersCheck, _check，涉及 `test_folded_replay_rows_count_against_the_tail_block, test_graph_vote_keeps_replay_with_its_request, TestTailReadersCheck`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +7/-0 (7 lines); hunks: -169,6 +169,13 @@ def test_folded_replay_rows_count_against_the_tail_block(se...; symbols: test_folded_replay_rows_count_against_the_tail_block, test_graph_vote_keeps_replay_with_its_request, TestTailReadersCheck, _check
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -169,6 +169,13 @@ def test_folded_replay_rows_count_against_the_tail_block(self):
+    def test_graph_vote_keeps_replay_with_its_request(self):
+        # Only the first request needs its whole extend for prompt logprobs.
+        # Replay on the second request still leaves just one SWA window there.
+        batch = dict(starts=[0, 250], prefix=[1024, 1024])
+        self.assertTrue(self._both([250, 250], 384, resets=[False, True], **batch))
+        self.assertFalse(self._both([250, 250], 384, resets=[True, False], **batch))
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +7/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55930 - [Fix] deepseek-v4.1: Preserve parameter names after linking mHC layers

- 链接: https://github.com/sgl-project/sglang/pull/55930
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4_platform_stage.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`；关联提交 `ed5df8d80c95`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+41/-3，可读 patch 65 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +33/-0 (33 lines); hunks: -9,7 +9,9; -111,5 +113,36 @@ def fail(**kwargs):; symbols: fail, _LinkedLayer, __init__, TestBindNext，涉及 `fail, _LinkedLayer, __init__`；`python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +8/-3 (11 lines); hunks: -117,9 +117,14 @@ def __init__(self, *args, **kwargs):; symbols: __init__, bind_next, refresh_mhc_norm_weight_cache，涉及 `__init__, bind_next, refresh_mhc_norm_weight_cache`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +33/-0 (33 lines); hunks: -9,7 +9,9; -111,5 +113,36 @@ def fail(**kwargs):; symbols: fail, _LinkedLayer, __init__, TestBindNext
  - `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +8/-3 (11 lines); hunks: -117,9 +117,14 @@ def __init__(self, *args, **kwargs):; symbols: __init__, bind_next, refresh_mhc_norm_weight_cache
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_deepseek_v4_platform_dispatch.py
@@ -9,7 +9,9 @@
+from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDecoderMixin
+from sglang.test.test_utils import CustomTestCase
@@ -111,5 +113,36 @@ def fail(**kwargs):
+class _LinkedLayer(NonCudaDecoderMixin, torch.nn.Module):
+    def __init__(self):
+        super().__init__()
diff -- python/sglang/srt/models/deepseek_v4_platform_stage.py
@@ -117,9 +117,14 @@ def __init__(self, *args, **kwargs):
-        self._next_layer = None
-        if isinstance(next_layer, NonCudaDecoderMixin) and next_layer.engram is None:
-            self._next_layer = next_layer
+        if (
+            not isinstance(next_layer, NonCudaDecoderMixin)
+            or next_layer.engram is not None
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +33/-0
  - runtime: `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +8/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49784 - [Fix] dsv4: Turn the V4.1 candidate scheme off when candidate_topk_blocks is 0

- 链接: https://github.com/sgl-project/sglang/pull/49784
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `test/registered/unit/layers/test_dsv41_candidate_blocks.py`, `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；关联提交 `dc4c38dbd2ff`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+93/-4，可读 patch 151 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +50/-0 (50 lines); hunks: -1,11 +1,13; -84,6 +86,54 @@ def test_no_candidate_selects_nothing(self):; symbols: test_no_candidate_selects_nothing, candidate_roles, TestCandidateRoles, test_source_publishes_for_later_index_layers，涉及 `test_no_candidate_selects_nothing, candidate_roles, TestCandidateRoles`；`python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +8/-2 (10 lines); hunks: -222,8 +222,14 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +30/-0 (30 lines); hunks: -1938,6 +1938,36 @@ def test_qli_metadata_is_skipped_until_the_query_metadata...; symbols: test_qli_metadata_is_skipped_until_the_query_metadata_exists, test_zero_candidate_blocks_build_no_candidate_tables, _Mode，涉及 `test_qli_metadata_is_skipped_until_the_query_metadata_exists, test_zero_candidate_blocks_build_no_candidate_tables, _Mode`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +50/-0 (50 lines); hunks: -1,11 +1,13; -84,6 +86,54 @@ def test_no_candidate_selects_nothing(self):; symbols: test_no_candidate_selects_nothing, candidate_roles, TestCandidateRoles, test_source_publishes_for_later_index_layers
  - `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +8/-2 (10 lines); hunks: -222,8 +222,14 @@ def __init__(; symbols: __init__
  - `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +30/-0 (30 lines); hunks: -1938,6 +1938,36 @@ def test_qli_metadata_is_skipped_until_the_query_metadata...; symbols: test_qli_metadata_is_skipped_until_the_query_metadata_exists, test_zero_candidate_blocks_build_no_candidate_tables, _Mode
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_dsv41_candidate_blocks.py
@@ -1,11 +1,13 @@
+from types import SimpleNamespace
+from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
@@ -84,6 +86,54 @@ def test_no_candidate_selects_nothing(self):
+def candidate_roles(candidate_topk_blocks: int) -> dict:
+    """(is_candidate_source, uses_candidates) of index layers 16, 20, 24 and 36."""
+    config = SimpleNamespace(
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -222,8 +222,14 @@ def __init__(
-        self.is_candidate_source = layer_id == config.candidate_source_layer_id
-        self.uses_candidates = 0 <= config.candidate_source_layer_id < layer_id
+        # No candidate blocks means no candidate scheme (make_candidate_indexer):
+        # a source would publish nothing and its consumers would select nothing,
+        # so every index layer takes the full top-k.
+        source = config.candidate_source_layer_id
diff -- test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
@@ -1938,6 +1938,36 @@ def test_qli_metadata_is_skipped_until_the_query_metadata_exists(self):
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_dsv41_candidate_blocks.py` modified +50/-0; `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +30/-0
  - runtime: `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +8/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_dsv41_candidate_blocks.py`, `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49283 - [Perf] [AMD] deepseek-v4.1: Run the closed mHC seams through Mega-mHC in prefill

- 链接: https://github.com/sgl-project/sglang/pull/49283
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4_mhc.py`, `python/sglang/srt/models/deepseek_v4_platform_stage.py`；关联提交 `a8b7e350163c`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+217/-25，可读补丁 274 行。

- `python/sglang/srt/models/deepseek_v4_mhc.py` modified +70/-25 (95 lines); hunks: -792,6 +792,39 @@ def _can_use_mega_mhc(cfg: HcConfig) -> bool:; -801,34 +834,46 @@ def _hip_flydsl_mega_mhc(; symbols: _can_use_mega_mhc, _run_flydsl_mega_mhc, _hip_flydsl_mega_mhc, can_use_mega_closed_seam
- `python/sglang/srt/models/deepseek_v4_platform_stage.py` modified +9/-0 (9 lines); hunks: -130,6 +130,11 @@ def refresh_mhc_norm_weight_cache(self):; -162,6 +167,10 @@ def forward_hc_pre_from_prev(; symbols: refresh_mhc_norm_weight_cache, _mega_closed_seam, _can_fuse_attn_mhc, forward_hc_pre_from_prev

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -792,6 +792,39 @@ def _can_use_mega_mhc(cfg: HcConfig) -> bool:
+def _run_flydsl_mega_mhc(
+    hc: HcSubLayer,
+    residual: torch.Tensor,
+    pre: Optional[torch.Tensor],
+    **post: torch.Tensor,
+) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
diff -- python/sglang/srt/models/deepseek_v4_platform_stage.py
@@ -130,6 +130,11 @@ def refresh_mhc_norm_weight_cache(self):
+        self.__dict__.pop("_mega_closed_seam", None)
+    @cached_property
+    def _mega_closed_seam(self) -> bool:
+        return mhc.can_use_mega_closed_seam(self.attn_hc)
@@ -162,6 +167,10 @@ def forward_hc_pre_from_prev(
+            if self._mega_closed_seam:
```

### PR #45554 - [Doc] [NPU] deepseek-v4-flash/v4.1-flash: Document DSpark Compact and HiCache deployment

- 链接: https://github.com/sgl-project/sglang/pull/45554
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx`；关联提交 `1b5b534b96e7`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+468/-78，可读补丁 787 行。

- `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx` modified +324/-60 (384 lines); hunks: -1,18 +1,24; -29,10 +35,12 @@ recommended to use v0.5.16 or a later version.
- `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx` modified +144/-18 (162 lines); hunks: -1,7 +1,7; -13,8 +13,13 @@ and activates 8B parameters per token during prefill and 16B...

```diff
diff -- docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx
@@ -1,18 +1,24 @@
-  description: "Deploy DeepSeek-V4-Flash model with SGLang on A3 and 950PR/DT series NPUs, including single-node PD mixed deployment."
+  description: "Deploy DeepSeek-V4-Flash model with SGLang on A3 and 950PR/DT series NPUs, including single-node PD mixed deployment, DSpark Compact, and HiCache."
-DeepSeek-V4-Flash is a Mixture-of-Experts (MoE) large language model developed by DeepSeek, featuring 284B total
-parameters with 13B active parameters. It employs hybrid sparse attention (CSA + HCA) and DeepSeekMoE architecture with
-a bundled multi-token prediction (MTP) draft head for speculative decoding, supporting a 1M-token context length.
+DeepSeek-V4-Flash is a Mixture-of-Experts (MoE) large language model developed by DeepSeek. It combines hybrid sparse
diff -- docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx
@@ -1,7 +1,7 @@
-  description: "Deploy DeepSeek-V4.1-Flash on Ascend A3 Series and 950PR/DT Series NPUs with SGLang."
+  description: "Deploy DeepSeek-V4.1-Flash on Ascend A3 Series and 950PR/DT Series NPUs with SGLang, including DSpark Static/Compact speculative decoding, Mooncake PD, and HiCache
@@ -13,8 +13,13 @@ and activates 8B parameters per token during prefill and 16B during decode. This
-This guide covers DeepSeek-V4.1-Flash deployment on A3 Series and 950PR/DT Series (A5) NPUs with SGLang.
-This guide includes a unified service setup and an optional Mooncake Prefill-Decode (PD) setup.
+This guide covers DeepSeek-V4.1-Flash deployment on A3 Series and 950PR/DT Series (A5) NPUs with SGLang, including
```

### PR #53065 - [Fix] function_call: Keep whitespace in DeepSeek DSML string arguments

- 链接: https://github.com/sgl-project/sglang/pull/53065
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_deepseekv41_detector.py`；关联提交 `d5e3232126eb`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+91/-6，可读补丁 137 行。

- `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +39/-0 (39 lines); hunks: -411,6 +411,45 @@ def test_dsv41_indirect_defs_root_ref_and_collision(self):; symbols: test_dsv41_indirect_defs_root_ref_and_collision, TestDeepSeekV41StringArgumentRoundTrip, setUp, f
- `python/sglang/srt/function_call/deepseekv32_detector.py` modified +2/-6 (8 lines); hunks: -75,7 +75,6 @@ class DeepSeekV32Detector(BaseFormatDetector):; -169,11 +168,8 @@ def _parse_parameters_from_xml(self, invoke_content: str) -...; symbols: DeepSeekV32Detector, __init__, _parse_parameters_from_xml

```diff
diff -- test/registered/unit/function_call/test_deepseekv41_detector.py
@@ -411,6 +411,45 @@ def test_dsv41_indirect_defs_root_ref_and_collision(self):
+class TestDeepSeekV41StringArgumentRoundTrip(CustomTestCase):
+    """V4.1 string arguments retain whitespace through a DSML round trip."""
+    def setUp(self):
+        self.tools = _tools()
+        self.query = "  def f():\n\treturn 1\n"
+        self.output = _render_assistant(
diff -- python/sglang/srt/function_call/deepseekv32_detector.py
@@ -75,7 +75,6 @@ class DeepSeekV32Detector(BaseFormatDetector):
-    strip_string_param_value: bool = True
@@ -169,11 +168,8 @@ def _parse_parameters_from_xml(self, invoke_content: str) -> str:
-                parameters[param_name] = (
-                    param_value.strip()
-                    if self.strip_string_param_value
-                    else param_value
```

### PR #56186 - [Fix] cookbook: Omit HiCache from DeepSeek V4.1 PD decode commands

- 链接: https://github.com/sgl-project/sglang/pull/56186
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx`, `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/scripts/tests/deepseek-v4_1-playground.test.mjs`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `a08d82ba766b`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+100/-23，可读补丁 204 行。

- `docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx` modified +3/-20 (23 lines); hunks: -969,6 +969,9 @@ sgl-eval run mmmu_pro \\; -1004,26 +1007,6 @@ sgl-eval run mmmu_pro \\
- `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +1/-0 (1 lines); hunks: -167,6 +167,7 @@ if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then sou...
- `docs/scripts/tests/deepseek-v4_1-playground.test.mjs` modified +85/-0 (85 lines); hunks: -156,6 +156,91 @@ test("A5 Cookbook exposes only Python mode and has no A5 Do...
- `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +2/-0 (2 lines); hunks: -777,6 +777,8 @@ For AMD devices,
- `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +2/-0 (2 lines); hunks: -233,6 +233,8 @@ The Write policy knob controls the GPU → CPU write and defau...

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4.jsx
@@ -969,6 +969,9 @@ sgl-eval run mmmu_pro \\
+      // Decode-side radix cache rejects HiCache on SWA models
+      // (validate_decode_radix_cache), so the card is prefill and aggregated only.
+      excludesPdModes: ["decode"],
@@ -1004,26 +1007,6 @@ sgl-eval run mmmu_pro \\
-      notices: [
-        {
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -167,6 +167,7 @@ if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then source /usr/local/memfa
+      excludesPdModes: ["decode"],
diff -- docs/scripts/tests/deepseek-v4_1-playground.test.mjs
@@ -156,6 +156,91 @@ test("A5 Cookbook exposes only Python mode and has no A5 Docker recipe", () => {
+const helpersStart = playgroundSource.indexOf("  const matchConstraint =");
+const helpersEnd = playgroundSource.indexOf("  // -------- Prefill-CP flag family", helpersStart);
+const hicacheStart = playgroundSource.indexOf("    hicache: {");
+const hicacheApplyStart = playgroundSource.indexOf("      apply: ", hicacheStart);
+const hicacheApplyEnd = playgroundSource.indexOf("\n      render: ", hicacheApplyStart);
```

### PR #58108 - [Doc] cookbook: Add DeepSeek V4.1 Flash 1214 variant

- 链接: https://github.com/sgl-project/sglang/pull/58108
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`, `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4.1-Flash-1214.json`；关联提交 `951b58708b97`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+239/-0，可读补丁 261 行。

- `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +227/-0 (227 lines); hunks: -27,6 +27,7 @@ export const config = {; -44,6 +45,7 @@ export const config = {
- `python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4.1-Flash-1214.json` added +12/-0 (12 lines); hunks: -0,0 +1,12

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -27,6 +27,7 @@ export const config = {
+    { id: "flash-1214", label: "DeepSeek-V4.1-Flash-1214" },
@@ -44,6 +45,7 @@ export const config = {
+    "flash-1214|fp4": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
@@ -696,6 +698,231 @@ if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then source /usr/local/memfa
+    // The 1214 recipes reuse the original recipes. The B300 cells are transcribed from
+    // runs on that hardware; GPU validation is pending on the others.
diff -- python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4.1-Flash-1214.json
@@ -0,0 +1,12 @@
+[
+  {"hw":"gb300","mode":"low-latency","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1#hw=gb300&variant=flash-
+  {"hw":"gb300","mode":"high-throughput","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1#hw=gb300&variant=fl
+  {"hw":"h200","mode":"low-latency","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1#hw=h200&variant=flash-12
+  {"hw":"h200","mode":"high-throughput","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1#hw=h200&variant=flas
+  {"hw":"b200","mode":"low-latency","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1#hw=b200&variant=flash-12
```

### PR #53273 - [Perf] [NPU] deepseek-v4.1: Use CANN MhcPost on non-arch35 NPUs

- 链接: https://github.com/sgl-project/sglang/pull/53273
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4_mhc.py`, `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`；关联提交 `da593fd70a89`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+67/-2，可读补丁 106 行。

- `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +42/-1 (43 lines); hunks: -1,13 +1,16; -110,6 +113,44 @@ def fail(**kwargs):; symbols: fail, test_npu_v41_non_arch35_post_dispatch
- `python/sglang/srt/models/deepseek_v4_mhc.py` modified +4/-0 (4 lines); hunks: -662,6 +662,10 @@ def post(; symbols: post

```diff
diff -- test/registered/unit/models/test_deepseek_v4_platform_dispatch.py
@@ -1,13 +1,16 @@
+import sys
-from types import SimpleNamespace
+from types import ModuleType, SimpleNamespace
+from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc as npu_mhc
+from sglang.srt.models import deepseek_v4_mhc as mhc
@@ -110,6 +113,44 @@ def fail(**kwargs):
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -662,6 +662,10 @@ def post(
+        if cfg.pre_from_prev and not is_npu_arch35():
+            from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import post as post_npu
+            return post_npu(x, residual, post_mix, comb)
```

### PR #57049 - [Feat] [NPU] disaggregation: Enable decode radix cache for DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/57049
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；关联提交 `937233929aff`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+66/-6，可读补丁 111 行。

- `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +40/-0 (40 lines); hunks: -37,6 +37,7; -323,6 +324,45 @@ def _pool(self, compression_ratios, **extra):; symbols: _pool, test_decode_radix_cache_layouts, validate, test_window_layout_resolves_the_row_format
- `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +9/-0 (9 lines); hunks: -1384,6 +1384,15 @@ def __init__(; symbols: __init__, supports_decode_radix_cache, get_unified_kv

```diff
diff -- test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
@@ -37,6 +37,7 @@
+    DeepSeekV4TokenToKVPool,
@@ -323,6 +324,45 @@ def _pool(self, compression_ratios, **extra):
+    def test_decode_radix_cache_layouts(self):
+        from sglang.srt.mem_cache.kv_cache_builder import validate_decode_radix_cache
+        def validate(pool):
+            validate_decode_radix_cache(
diff -- python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
@@ -1384,6 +1384,15 @@ def __init__(
+    @property
+    def supports_decode_radix_cache(self) -> bool:
+        """Whether the decode radix cache can share prefix pages in this layout.
+        ``SpeculativeAlgorithm.supports_decode_radix_cache()`` separately checks
+        whether the prefix tree accounts for the draft model's KV.
+        """
```

### PR #58241 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 GB300 Dynamo, DSV4.1 B200/GB200 Dynamo, Muse Spark GB300 retune)

- 链接: https://github.com/sgl-project/sglang/pull/58241
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `5c83724d04c7`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+5058/-1280，可读补丁 8780 行。

- `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx` modified +1844/-196 (2040 lines); hunks: -1,33 +1,48; -50,7 +65,12 @@ export const agentx = {

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx
@@ -1,33 +1,48 @@
-// (SemiAnalysisAI/InferenceX main@ccea2e536c2d plus open PRs #5312, #5346, #5417, #5418, #5419, #5488, #5490, #5506, #5516), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@5e77d54f62af plus open PRs #5095, #5312, #5346, #5417, #5418, #5419, #5432, #5433, #5506, #5516, #5605, #5623, #5630), with SA-specific settings
- "generatedOn": "2026-12-11",
+ "generatedOn": "2026-12-14",
-  "main": "ccea2e536c2daeef06647ab8626ca0f4975c4470",
+  "main": "5e77d54f62af21c864b51dae64aa1a6b5a89bdba",
```

### PR #58544 - [Doc] cookbook: Add computer-use guidance and per-checkpoint sampling to DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/58544
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；关联提交 `7b9d2d4ee009`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+24/-1，可读补丁 36 行。

- `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +24/-1 (25 lines); hunks: -114,7 +114,7 @@ import { agentxMi355x } from "/src/snippets/agentx/deepseek-...; -259,3 +259,26 @@ HIP mHC boundary.

```diff
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -114,7 +114,7 @@ import { agentxMi355x } from "/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi3
-**Recommended generation:** reasoning evaluations were run at `temperature=1.0`, `top_p=0.95` with reasoning effort `max` (informational — do not hardcode these in application cod
+**Recommended sampling:** the Flash-1017 and Flash-1214 model cards recommend `temperature=1.0`, `top_p=1.0`. The original Flash card lists `top_p` 0.95 or 1.0 and ran its evaluat
@@ -259,3 +259,26 @@ HIP mHC boundary.
+### 3.7 Computer-Use Agents
+A computer-use agent sends a screenshot at every step and resends the whole history, so each turn's prompt is the previous prompt and answer plus one screenshot (968 tokens at 170
+**Server.** Start from the High-Throughput cell and add:
```

### PR #58247 - [Fix] [NPU] dsv41: Size A3 graph SMLA metadata buffers dynamically from producer output

- 链接: https://github.com/sgl-project/sglang/pull/58247
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；关联提交 `f90e095de51b`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+86/-18，可读补丁 128 行。

- `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +66/-0 (66 lines); hunks: -968,6 +968,72 @@ def schedule(*, candidate_block_length, cu_seqlens_q, **kwa...; symbols: schedule, test_a3_graph_metadata_sizes_dynamically_and_updates_in_place, stub_metadata, TestSinks
- `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` modified +20/-18 (38 lines); hunks: -2552,7 +2552,10 @@ def _init_dsv41_graph_metadata(; -2562,26 +2565,25 @@ def _init_dsv41_graph_metadata(; symbols: _init_dsv41_graph_metadata

```diff
diff -- test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
@@ -968,6 +968,72 @@ def schedule(*, candidate_block_length, cu_seqlens_q, **kwargs):
+    def test_a3_graph_metadata_sizes_dynamically_and_updates_in_place(self):
+        for meta_len in (1024, 2048):
+            with self.subTest(meta_len=meta_len):
+                backend = _low_ratio_backend(ratios=(1, 2))
+                _seed_graph_index_page_tables(backend, bs=4, cols=2)
+                produced = []
diff -- python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py
@@ -2552,7 +2552,10 @@ def _init_dsv41_graph_metadata(
-            # BF16 SMLA and its AICPU metadata have a fixed, shared ABI. Do not
+            # BF16 SMLA metadata length is dynamic on newer cann/ops-transformer
+            # (aligned to 1024 by available AI Core counts, e.g. 1024 on A3 vs
+            # 2048 on older releases). Probe once and size the persistent graph
+            # buffer from the producer output instead of hardcoding 2048. Do not
@@ -2562,26 +2565,25 @@ def _init_dsv41_graph_metadata(
```

### PR #58774 - [Doc] [NPU] cookbook: Add Ascend A3 and A5 launch recipes for DeepSeek-V4.1-Flash-1214

- 链接: https://github.com/sgl-project/sglang/pull/58774
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/scripts/tests/deepseek-v4_1-playground.test.mjs`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `cce6c72b7396`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+202/-11，可读补丁 275 行。

- `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +169/-11 (180 lines); hunks: -8,9 +8,7; -32,6 +30,7 @@ export const config = {
- `docs/scripts/tests/deepseek-v4_1-playground.test.mjs` modified +28/-0 (28 lines); hunks: -85,6 +85,34 @@ const envValues = {
- `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +5/-0 (5 lines); hunks: -71,6 +71,11 @@ Pick your hardware + recipe to generate the launch command:

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -8,9 +8,7 @@
-// DP-Attention, DeepEP and MegaMoE are absent by design. DeepEP and MegaMoE have
-// never been enabled on this model; DP-Attention runs in the MI355X agentic recipe
-// (cookbook §3.6). EP is set equal to TP on every shape except MI355X.
+// Ascend Flash-1214 uses DP attention and DeepEP on a single node.
@@ -32,6 +30,7 @@ export const config = {
+    { id: "w4a8", label: "W4A8" },
diff -- docs/scripts/tests/deepseek-v4_1-playground.test.mjs
@@ -85,6 +85,34 @@ const envValues = {
+for (const [hw, quant, tp] of [["a3", "w4a8", 16], ["a5", "fp4", 8]]) {
+  test(`Flash-1214 ${hw} uses the local checkpoint for static DSpark`, () => {
+    const sel = { ...selection, hw, variant: "flash-1214", quant };
+    const recipe = config.cells.find(({ match }) =>
+      Object.entries(sel).every(([key, value]) => match[key] === value),
+    );
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -71,6 +71,11 @@ Pick your hardware + recipe to generate the launch command:
```

### PR #58757 - [Refactor] kernels: Share W4A16 dispatch and consolidate registrations and test fixtures

- 链接: https://github.com/sgl-project/sglang/pull/58757
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/test/kernels/deepseek_v4/compress.py`, `test/registered/unit/function_call/test_deepseekv41_detector.py`；关联提交 `a9f821e2f5cc`
- 自动提取（不是人工审计）: GitHub files API，77 个文件，+2249/-4543，可读补丁 9424 行。

- `test/registered/unit/function_call/test_deepseekv41_detector.py` modified +29/-42 (71 lines); hunks: -9,15 +9,14; -28,32 +27,26; symbols: _tools, test_dsv41_root_ref_structural_tag_accepts_json_nested_child, test_dsv41_indirect_defs_root_ref_and_collision
- `python/sglang/test/kernels/deepseek_v4/compress.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: CompressChecks, _context, prefill, _prefix
- `python/sglang/kernels/ops/attention/__init__.py` modified +45/-114 (159 lines); hunks: -138,56 +138,26 @@ def qwen38_qsa_sm121_varlen(; -196,74 +166,66 @@ def qwen38_qsa_sm121_varlen(; symbols: qwen38_qsa_sm121_varlen
- `python/sglang/kernels/ops/quantization/gptq_triton.py` modified +5/-90 (95 lines); hunks: -16,46 +16,9; -66,30 +29,6 @@ def _is_gfx1151() -> bool:; symbols: _is_gfx1151, _gfx1151_w4a16_config, _repack_gptq_w4_to_skinny_kernel, gptq_w4a16_skinny_gemm
- `python/sglang/kernels/ops/quantization/w4a16_skinny_triton.py` modified +4/-91 (95 lines); hunks: -14,72 +14,9; -285,33 +222,9 @@ def w4a16_skinny_gemm(; symbols: _gfx115_w4a16_config, w4a16_skinny_gemm
- `python/sglang/kernels/ops/quantization/_w4a16_config.py` added +93/-0 (93 lines); hunks: -0,0 +1,93; symbols: _tuned_config, skinny_gemm_config
- `python/sglang/kernels/ops/moe/__init__.py` modified +12/-22 (34 lines); hunks: -34,9 +34,7; -271,31 +269,23 @@ def topk_softmax(; symbols: topk_softmax
- `python/sglang/kernels/ops/quantization/__init__.py` modified +2/-8 (10 lines); hunks: -148,14 +148,8 @@ def sgl_per_token_group_quant_8bit(; symbols: sgl_per_token_group_quant_8bit

```diff
diff -- test/registered/unit/function_call/test_deepseekv41_detector.py
@@ -9,15 +9,14 @@
-    Function,
-    Tool,
+from sglang.test.function_call_fixtures import function_tool
@@ -28,32 +27,26 @@
-        Tool(
-            type="function",
diff -- python/sglang/test/kernels/deepseek_v4/compress.py
@@ -0,0 +1,116 @@
+"""Drivers for the C4 and C128 compression tests, each with its own input layout and fp64 reference."""
+from __future__ import annotations
+from typing import Callable, NamedTuple
+import torch
+import triton
+from sglang.srt.utils import get_device
diff -- python/sglang/kernels/ops/attention/__init__.py
@@ -138,56 +138,26 @@ def qwen38_qsa_sm121_varlen(
```

### PR #58356 - [Feat] lora: Support DeepSeek-V4.1 attention, compressor and MoE adapters

- 链接: https://github.com/sgl-project/sglang/pull/58356
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`；关联提交 `86f61c25f753`
- 自动提取（不是人工审计）: GitHub files API，30 个文件，+1055/-239，可读补丁 2287 行。

- `python/sglang/srt/models/deepseek_v4.py` modified +68/-15 (83 lines); hunks: -5,7 +5,7; -229,6 +229,7; symbols: __init__, _normalize_q_lora, forward, _project_wo_a
- `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +27/-12 (39 lines); hunks: -126,6 +126,27 @@ def fused_low_ratio_compress_supported() -> bool:; -151,17 +172,13 @@ def __init__(; symbols: fused_low_ratio_compress_supported, _CompressorLinear, __init__, forward
- `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` modified +1/-1 (2 lines); hunks: -89,7 +89,7 @@ def test_real_model_keeps_dspark_cp_tail_compact(self):; symbols: test_real_model_keeps_dspark_cp_tail_compact, layers
- `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +36/-2 (38 lines); hunks: -152,11 +152,35 @@ def apply_deepseek_v4_defaults(server_args: ServerArgs, mo...; -348,6 +372,8 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: apply_deepseek_v4_defaults, validate_deepseek_v41_features

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -5,7 +5,7 @@
-from contextlib import contextmanager, nullcontext
+from contextlib import ExitStack, contextmanager, nullcontext
@@ -229,6 +229,7 @@
+    get_lora,
@@ -1076,6 +1077,12 @@ def __init__(
+        if (
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -126,6 +126,27 @@ def fused_low_ratio_compress_supported() -> bool:
+class _CompressorLinear(nn.Linear):
+    """Keep C2 projections in FP32, including when wrapped for LoRA."""
+    is_dsv41_compressor_linear = True
+    def __init__(self, hidden_size, head_dim, *, fp32, fused=False):
+        super().__init__(
+            hidden_size,
diff -- test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py
@@ -89,7 +89,7 @@ def test_real_model_keeps_dspark_cp_tail_compact(self):
```

### PR #54913 - [Perf] [NPU] attention: Capture DeepSeek V4.1 DSpark verify metadata in NPUGraph

- 链接: https://github.com/sgl-project/sglang/pull/54913
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；关联提交 `c0143da24eeb`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+107/-7，可读补丁 191 行。

- `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +51/-0 (51 lines); hunks: -2516,6 +2516,57 @@ def test_padding_rows_neutralize_stale_capture_values(self):; symbols: test_padding_rows_neutralize_stale_capture_values, test_in_graph_verify_rows_refresh_live_padding_and_idle, test_replay_refreshes_the_index_page_tables
- `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` modified +56/-7 (63 lines); hunks: -1833,7 +1833,9 @@ def _dsv41_qli_kv_lens(self, forward_batch: ForwardBatch)...; -1843,7 +1845,8 @@ def _dsv41_index_kernel_metadata(self, forward_batch: Forw...; symbols: _dsv41_qli_kv_lens, _dsv41_index_kernel_metadata, _refresh_graph_dsv41_verify_1d

```diff
diff -- test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
@@ -2516,6 +2516,57 @@ def test_padding_rows_neutralize_stale_capture_values(self):
+    @patch.object(dsv4_backend, "is_npu_arch35", return_value=True)
+    def test_in_graph_verify_rows_refresh_live_padding_and_idle(self, _):
+        backend = _low_ratio_backend()
+        metadata = self._graph_metadata(backend, bs=2, tokens_per_req=3)
+        metadata.dsv41_verify_metadata_in_graph = True
+        positions, slots = self._WINDOW
diff -- python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py
@@ -1833,7 +1833,9 @@ def _dsv41_qli_kv_lens(self, forward_batch: ForwardBatch) -> torch.Tensor:
-    def _dsv41_index_kernel_metadata(self, forward_batch: ForwardBatch) -> dict:
+    def _dsv41_index_kernel_metadata(
+        self, forward_batch: ForwardBatch, *, kv_lens: Optional[torch.Tensor] = None
+    ) -> dict:
@@ -1843,7 +1845,8 @@ def _dsv41_index_kernel_metadata(self, forward_batch: ForwardBatch) -> dict:
-        kv_lens = self._dsv41_qli_kv_lens(forward_batch)
```

### PR #52427 - [Feat] [NPU] deepseek-v4.1: Capture low-ratio sources and attention in the prefill graph

- 链接: https://github.com/sgl-project/sglang/pull/52427
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；关联提交 `9ce4db9c2200`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+1386/-266，可读补丁 2025 行。

- `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +466/-0 (466 lines); hunks: -28,6 +28,10; -101,6 +105,7 @@ def _low_ratio_backend(*, ratios=(1, 2), window=128):; symbols: _low_ratio_backend, test_qli_metadata_derives_the_lengths_and_the_residual_per_ratio, test_qli_dispatch_preserves_explicit_verify_lengths_and_padding, test_qli_metadata_is_skipped_until_the_query_metadata_exists
- `python/sglang/srt/hardware_backend/npu/attention/dsv4_prefill_graph.py` modified +481/-113 (594 lines); hunks: -18,6 +18,22; -26,7 +42,8; symbols: compress_capacity, _page_count, _copy_1d, _copy_table
- `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` modified +422/-151 (573 lines); hunks: -25,6 +25,7; -1338,14 +1339,17 @@ class LowRatioCompressAscendBackendMixin:; symbols: LowRatioCompressAscendBackendMixin, _low_ratio_index_topk, _dsv41_index_kernel_metadata, keep

```diff
diff -- test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
@@ -28,6 +28,10 @@
+from sglang.srt.hardware_backend.npu.attention.dsv4_prefill_graph import (
+    Dsv4PrefillGraphMetadata,
+    Dsv41PrefillGraphMetadata,
+)
@@ -101,6 +105,7 @@ def _low_ratio_backend(*, ratios=(1, 2), window=128):
+    backend._dsv4_is_v41_model = backend._dsv4_has_low_ratio
diff -- python/sglang/srt/hardware_backend/npu/attention/dsv4_prefill_graph.py
@@ -18,6 +18,22 @@
+The two model generations have different storage protocols and therefore get
+separate metadata classes over one shared lifecycle:
+* ``Dsv4PrefillGraphMetadata`` -- ratio 4 / 128: c4/c128 slots, explicit
+  per-token state tables, the four compressor/indexer dispatch tables.
+* ``Dsv41PrefillGraphMetadata`` -- ratio 1 / 2: per-token ratio-1 rows,
+  compacted ratio-2 rows, the cycle request-bank table, explicit window /
diff -- python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py
@@ -25,6 +25,7 @@
```

### PR #56180 - [Fix] deepseek-v4.1: Reduce peak memory in the Torch prefill indexer

- 链接: https://github.com/sgl-project/sglang/pull/56180
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`；关联提交 `347386075055`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+76/-7，可读补丁 157 行。

- `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py` modified +2/-2 (4 lines); hunks: -312,5 +312,5 @@ def scores(; symbols: scores

```diff
diff -- python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
@@ -312,5 +312,5 @@ def scores(
-        s = torch.einsum("bhd,nd->bhn", q, k)
-        return reduce_head_scores(s, weights)
+        scores = torch.einsum("bhd,nd->bhn", q, k)
+        return reduce_head_scores(scores, weights, overwrite_scores=True)
```

### PR #56831 - [Feat] processor: Lower DeepSeek-V4/V4.1 forced tool calls and strict tools to their xgrammar model tags

- 链接: https://github.com/sgl-project/sglang/pull/56831
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json`, `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json`；关联提交 `795997887236`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+2105/-35，可读补丁 2318 行。

- `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` modified +1379/-3 (1382 lines); hunks: -2989,10 +2989,115; -3010,6 +3115,150
- `rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json` modified +213/-3 (216 lines); hunks: -4391,7 +4391,113; -4411,7 +4517,8

```diff
diff -- rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json
@@ -2989,10 +2989,115 @@
-      "unsupported": true
+      "synthetic": true,
+      "engine": {
+        "status": 200,
+        "body": {
+          "text": "I'll check the current weather in Paris for you.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris<
diff -- rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4-flash-0731.json
@@ -4391,7 +4391,113 @@
-      "unsupported": true
+      "synthetic": true,
+      "engine": {
+        "status": 200,
+        "body": {
+          "text": "I'll get the current weather for Paris.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜
```

### PR #58925 - [Doc] [NPU] cookbook: Document Ascend Docker setup for DeepSeek-V4.1 Flash-1214

- 链接: https://github.com/sgl-project/sglang/pull/58925
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx`；关联提交 `627ebb25dd1a`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+73/-7，可读补丁 110 行。

- `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` modified +2/-2 (4 lines); hunks: -45,7 +45,7 @@ export const config = {; -55,7 +55,7 @@ export const config = {
- `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +71/-5 (76 lines); hunks: -60,6 +60,76 @@ docker run \; -69,13 +139,9 @@ docker run \

```diff
diff -- docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
@@ -45,7 +45,7 @@ export const config = {
-    "flash-1214|w4a8": "x0ken0/DeepSeek-V4.1-Flash-1214-w4a8-Ascend",
+    "flash-1214|w4a8": "Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8",
@@ -55,7 +55,7 @@ export const config = {
-    A3_1214_MODEL_PATH: { target: "command", label: "A3 ModelSlim path", default: "/path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend", showWhen: (s) => s.hw === "a3" && s.variant ===
+    A3_1214_MODEL_PATH: { target: "command", label: "A3 ModelSlim path", default: "/path/to/DeepSeek-V4.1-Flash-1214-w4a8", showWhen: (s) => s.hw === "a3" && s.variant === "flash-
diff -- docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
@@ -60,6 +60,76 @@ docker run \
+**Ascend NPUs** — Run the following commands in Bash on a full node with the [Ascend driver](/docs/hardware-platforms/ascend-npus/getting-started/installation) installed. These co
+Select your hardware and model in the panel below. Save the generated Python command's environment variables in `ascend.env`, one `KEY=VALUE` per line without trailing backslashes
+Replace `/path/to/model` with the absolute path to the checkpoint directory on the host. Set the model path under **Env** to `/model` inside the container.
+<Tabs>
+  <Tab title="A3 Series">
+For Flash-1214, use the ModelSlim W4A8 checkpoint `Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8`.
```

### PR #56529 - [Fix] deepseek-v4.1: Recompute MoE shard counts for eager SWA tails

- 链接: https://github.com/sgl-project/sglang/pull/56529
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`；关联提交 `29db6cf7d1c8`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+143/-15，可读补丁 271 行。

- `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +52/-2 (54 lines); hunks: -17,16 +17,21; -177,6 +182,51 @@ def test_graph_vote_keeps_replay_with_its_request(self):; symbols: test_graph_vote_keeps_replay_with_its_request, TestEagerTailMoeBounds, setUp, test_tp_to_ep_mask_follows_the_compacted_tail
- `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py` modified +38/-0 (38 lines); hunks: -13,9 +13,11; -269,6 +271,42 @@ def test_no_default_replay_limit(self):; symbols: test_no_default_replay_limit, TestHipPrefillGraphTailSwitch, test_eager_tail_rebinds_and_restores_moe_counts, test_enter_bounds_the_rows_and_exit_restores
- `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +5/-0 (5 lines); hunks: -143,6 +143,9; -2268,6 +2271,8 @@ def enter_late_layer_tail(self, forward_batch: ForwardBatc...; symbols: enter_late_layer_tail
- `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +5/-0 (5 lines); hunks: -114,6 +114,9; -2506,6 +2509,8 @@ def enter_late_layer_tail(self, forward_batch: ForwardBatc...; symbols: enter_late_layer_tail

```diff
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -17,16 +17,21 @@
+from sglang.srt.layers.moe import MoeA2ABackend
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch
+from sglang.srt.model_executor.forward_batch_info import (
+    ForwardBatch,
+    compute_local_num_token_non_padded,
+)
diff -- test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py
@@ -13,9 +13,11 @@
+from sglang.srt.layers.moe.utils import MoeA2ABackend
+from sglang.srt.runtime_context import get_context, get_flags, get_parallel
@@ -269,6 +271,42 @@ def test_no_default_replay_limit(self):
+    def test_eager_tail_rebinds_and_restores_moe_counts(self):
+        backend = _backend()
+        backend.forward_metadata = object()
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -143,6 +143,9 @@
```

### PR #44129 - [Fix] mm: encode a multimodal item once per request in chunked prefill

- 链接: https://github.com/sgl-project/sglang/pull/44129
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py`；关联提交 `dcabb66b5c61`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+630/-62，可读补丁 1143 行。

- `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` modified +2/-0 (2 lines); hunks: -299,6 +299,7 @@ def test_image_embedding_failure_does_not_mutate_scheduler_i...; -330,6 +331,7 @@ def setUp(self):; symbols: test_image_embedding_failure_does_not_mutate_scheduler_ids, setUp
- `python/sglang/srt/models/deepseek_v4.py` modified +1/-0 (1 lines); hunks: -5284,6 +5284,7 @@ def _prepare_mm_embeddings(self, input_ids, forward_batch):; symbols: _prepare_mm_embeddings

```diff
diff -- test/registered/unit/models/test_deepseek_v41_multimodal_cp.py
@@ -299,6 +299,7 @@ def test_image_embedding_failure_does_not_mutate_scheduler_ids(self):
+            rids=None,
@@ -330,6 +331,7 @@ def setUp(self):
+            rids=None,
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -5284,6 +5284,7 @@ def _prepare_mm_embeddings(self, input_ids, forward_batch):
+            owner_rids=forward_batch.rids,
```

### PR #59930 - [Perf] [NVIDIA] dsv41-flash: Speed up verification and MXFP4 serving on Hopper

- 链接: https://github.com/sgl-project/sglang/pull/59930
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4_mhc.py`, `test/registered/unit/layers/test_dsv41_full_topk_cp.py`；关联提交 `fe1bcbf6d512`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+374/-71，可读补丁 878 行。

- `python/sglang/srt/models/deepseek_v4_mhc.py` modified +3/-6 (9 lines); hunks: -339,11 +339,8 @@ def use_stats_stream(cfg: HcConfig, forward_batch: ForwardB...; -839,7 +836,7 @@ def _can_use_decode_post_combine(cfg: HcConfig, rows: int) -...; symbols: use_stats_stream, mix_stats, _can_use_decode_post_combine
- `test/registered/unit/layers/test_dsv41_full_topk_cp.py` modified +8/-0 (8 lines); hunks: -4,6 +4,7; -114,6 +115,13 @@ def test_small_prompt_has_empty_ranks_and_no_visible_compre...; symbols: test_small_prompt_has_empty_ranks_and_no_visible_compressed_keys, test_grouped_tail_with_empty_middle_request, test_cp_supports_host_row_counts
- `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +1/-0 (1 lines); hunks: -4400,6 +4400,7 @@ def _make_low_ratio_prefill_indexer_inputs(; symbols: _make_low_ratio_prefill_indexer_inputs, _indexer_row_shard

```diff
diff -- python/sglang/srt/models/deepseek_v4_mhc.py
@@ -339,11 +339,8 @@ def use_stats_stream(cfg: HcConfig, forward_batch: ForwardBatch, x: torch.Tensor
-    return decode_like and (
-        not get_platform().is_sm90
-        or x.shape[0] == 1
-        or (forward_batch.forward_mode.is_decode() and 1 < x.shape[0] <= 64)
-    )
+    # Only small Hopper batches leave enough idle SMs to overlap the stats.
diff -- test/registered/unit/layers/test_dsv41_full_topk_cp.py
@@ -4,6 +4,7 @@
+import msgspec
@@ -114,6 +115,13 @@ def test_small_prompt_has_empty_ranks_and_no_visible_compressed_keys(self):
+    def test_grouped_tail_with_empty_middle_request(self):
+        req = torch.tensor([5, 5, 7, 7, 7])
+        pos = torch.tensor([18, 19, 17, 18, 19])
+        for ratio in (1, 2):
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -4400,6 +4400,7 @@ def _make_low_ratio_prefill_indexer_inputs(
```

### PR #54707 - [Perf] dspark: Fuse RMSNorm+MXFP8 quantization and zero-copy commit-KV projection

- 链接: https://github.com/sgl-project/sglang/pull/54707
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/plugin_kernels/nvidia/deepseek_v41/__init__.py`, `python/sglang/kernels/plugin_kernels/nvidia/deepseek_v41/mxfp8.py`, `python/sglang/srt/models/deepseek_v4_dspark.py`；关联提交 `e755585db6e2`
- 自动提取（不是人工审计）: GitHub files API，11 个文件，+403/-31，可读补丁 615 行。

- `python/sglang/srt/models/deepseek_v4_dspark.py` modified +67/-9 (76 lines); hunks: -17,7 +17,12; -37,7 +42,11; symbols: attach_shared_modules, project_target_hidden, write_target_hidden_kv, project_commit_kv
- `test/registered/spec/dspark/test_dspark_commit_kv_mxfp8.py` added +119/-0 (119 lines); hunks: -0,0 +1,119; symbols: TestDsparkCommitKvMxfp8, test_prequantized_projection_matches_standard_cutedsl, flashinfer_linear, test_plugin_prequantized_projection_matches_standard_cutedsl
- `python/sglang/kernels/plugin_kernels/nvidia/deepseek_v41/mxfp8.py` added +45/-0 (45 lines); hunks: -0,0 +1,45; symbols: low_latency_mxfp8_supported, low_latency_mxfp8_linear
- `python/sglang/kernels/ops/layernorm/rmsnorm_mxfp8.py` modified +23/-6 (29 lines); hunks: -43,6 +43,8 @@ def _rmsnorm_mxfp8_kernel(; -58,8 +60,12 @@ def _rmsnorm_mxfp8_kernel(; symbols: _rmsnorm_mxfp8_kernel, _num_warps, rmsnorm_mxfp8
- `python/sglang/kernels/ops/gemm/__init__.py` modified +27/-0 (27 lines); hunks: -15,10 +15,35; -461,6 +486,8 @@ def kimi_k3_tiny_gemm(x: torch.Tensor, w: torch.Tensor) -> t...; symbols: low_latency_mxfp8_supported, low_latency_mxfp8_linear, kimi_k3_tiny_gemm
- `python/sglang/kernels/plugin_kernels/nvidia/deepseek_v41/__init__.py` added +1/-0 (1 lines); hunks: -0,0 +1

```diff
diff -- python/sglang/srt/models/deepseek_v4_dspark.py
@@ -17,7 +17,12 @@
-from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj
+from sglang.kernels.ops.gemm import low_latency_mxfp8_linear
+from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8
+from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
+    CommitKvProj,
+    can_fuse_commit_kv_norm_mxfp8,
diff -- test/registered/spec/dspark/test_dspark_commit_kv_mxfp8.py
@@ -0,0 +1,119 @@
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
+from sglang.kernels.ops.gemm import low_latency_mxfp8_supported
+from sglang.kernels.ops.layernorm.norm import rmsnorm
diff -- python/sglang/kernels/plugin_kernels/nvidia/deepseek_v41/mxfp8.py
@@ -0,0 +1,45 @@
```

### PR #55746 - [Perf] multimodal: Take MiniMax-M3 and DeepSeek-V4.1 per-image work off the tokenizer event loop

- 链接: https://github.com/sgl-project/sglang/pull/55746
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/deepseek_v41.py`, `test/registered/unit/multimodal/test_deepseek_v41_processor.py`；关联提交 `a9475d17cb00`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+484/-106，可读补丁 767 行。

- `test/registered/unit/multimodal/test_deepseek_v41_processor.py` modified +49/-2 (51 lines); hunks: -3,8 +3,10; -168,7 +170,9 @@ def _expanded(self, name):; symbols: _expanded, test_tokenized_prompt_counts_placeholders_by_id, test_each_image_moves_to_the_device_before_the_next_is_prepared
- `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +23/-15 (38 lines); hunks: -70,6 +70,22 @@ def preprocess_fingerprint_payload(self):; -98,26 +114,18 @@ async def process_mm_data_async(; symbols: preprocess_fingerprint_payload, _patchify_images, _patchify_image, process_mm_data_async

```diff
diff -- test/registered/unit/multimodal/test_deepseek_v41_processor.py
@@ -3,8 +3,10 @@
+import threading
+from unittest.mock import PropertyMock, patch
@@ -168,7 +170,9 @@ def _expanded(self, name):
-        keeps it, and each image expands at its own placeholder in order."""
+        keeps it, and each image expands at its own placeholder in order. A
+        request's images are patchified in one worker call; one call per image
diff -- python/sglang/srt/multimodal/processors/deepseek_v41.py
@@ -70,6 +70,22 @@ def preprocess_fingerprint_payload(self):
+    def _patchify_images(self, images: list) -> list:
+        return [self._patchify_image(image) for image in images]
+    def _patchify_image(self, image):
+        plan = None
+        if self.preprocess_backend == "gpu":
+            patches, plan, lh, lw = prepare_image_gpu(image, self.hf_config)
```

### PR #55624 - [Fix] deepseek-v4.1: Clamp amax before scaling FP8 KV rows

- 链接: https://github.com/sgl-project/sglang/pull/55624
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh`, `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py`；关联提交 `d1a4518906b4`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+30/-11，可读补丁 89 行。

- `python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py` modified +8/-7 (15 lines); hunks: -99,11 +99,12 @@ def dequantize_k_cache_v41_fp4(pages: torch.Tensor, page_siz...; -115,11 +116,11 @@ def quantize_k_cache_v41(; symbols: dequantize_k_cache_v41_fp4, ceil_pow2_scale, quantize_k_cache_v41
- `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh` modified +5/-4 (9 lines); hunks: -169,7 +169,7 @@ SGL_DEVICE float vec_amax(const float (&v)[kVecSize]) {; -179,11 +179,12 @@ SGL_DEVICE void store_row_fp8(uint8_t* data_row, uint8_t*...

```diff
diff -- python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py
@@ -99,11 +99,12 @@ def dequantize_k_cache_v41_fp4(pages: torch.Tensor, page_size: int) -> torch.Ten
-def ceil_pow2_scale(x: torch.Tensor) -> torch.Tensor:
-    """``2 ** ceil(log2(max(x, 1e-4)))`` as fp32, computed on the IEEE bits so
-    that it is exact at (and just above) powers of two."""
-    x = x.float()
-    scale = ceil_pow2(torch.clamp_min(x, 1e-4))
+def ceil_pow2_scale(amax: torch.Tensor) -> torch.Tensor:
diff -- python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh
@@ -169,7 +169,7 @@ SGL_DEVICE float vec_amax(const float (&v)[kVecSize]) {
-/// `scale_row` its 16 scale bytes. Scale `2^ceil(log2(max(amax / 448, 1e-4)))` stored as the
+/// `scale_row` its 16 scale bytes. Scale `2^ceil(log2(max(amax, 1e-4) / 448))` stored as the
@@ -179,11 +179,12 @@ SGL_DEVICE void store_row_fp8(uint8_t* data_row, uint8_t* scale_row, uint32_t tx
-  // ceil(log2(max(amax / 448, 1e-4))) exactly, from the bits of amax: 448 = 1.75 * 2^8, so the
-  // quotient's exponent is amax's minus 8, plus one when the mantissa exceeds 1.75, floored at 2^-13.
+  // ceil(log2(max(amax, 1e-4) / 448)) exactly, from the bits of amax: 448 = 1.75 * 2^8, so the
```

### PR #60078 - [Perf] [NVIDIA] dsv41: Shard static verify indexer rows on SM120

- 链接: https://github.com/sgl-project/sglang/pull/60078
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py`；关联提交 `5115e56e6556`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+169/-6，可读补丁 316 行。

- `test/registered/unit/layers/test_dsv41_indexer_tp_shard.py` modified +55/-1 (56 lines); hunks: -1,6 +1,7; -9,7 +10,11; symbols: test_shard_and_budget_tiles_share_mma_alignment, TestVerifyRowShard, shard, test_contiguous_rows
- `python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py` modified +39/-1 (40 lines); hunks: -22,7 +22,7; -40,6 +40,7; symbols: BlockIds, tail, _verify_row_shard, DenseBlocksBackend
- `python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py` modified +30/-2 (32 lines); hunks: -586,6 +586,7 @@ class PagedDecodeScores(msgspec.Struct, frozen=True):; -596,6 +597,7 @@ def decode_scores(; symbols: PagedDecodeScores, decode_scores
- `python/sglang/srt/layers/attention/dsv4/v41_indexer/types.py` modified +1/-1 (2 lines); hunks: -35,7 +35,7 @@ def tail(self, rows_per_request: List[int]) -> CandidateMetadata:; symbols: tail, RowShard
- `python/sglang/srt/environ.py` modified +2/-1 (3 lines); hunks: -2457,7 +2457,8 @@ class Envs:; symbols: Envs

```diff
diff -- test/registered/unit/layers/test_dsv41_indexer_tp_shard.py
@@ -1,6 +1,7 @@
-"""Eager-only TP row sharding and query views for the V4.1 prefill indexer."""
+"""TP row sharding for the V4.1 prefill and verify indexers."""
+from types import SimpleNamespace
@@ -9,7 +10,11 @@
+from sglang.srt.environ import envs
+from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
diff -- python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py
@@ -22,7 +22,7 @@
-from sglang.srt.runtime_context import get_platform
+from sglang.srt.runtime_context import get_parallel, get_platform
@@ -40,6 +40,7 @@
+    RowShard,
@@ -63,6 +64,7 @@ class BlockIds(CandidateMetadata, msgspec.Struct):
+    row_shard: Optional[RowShard] = None
diff -- python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py
@@ -586,6 +586,7 @@ class PagedDecodeScores(msgspec.Struct, frozen=True):
```

### PR #45729 - [Feat] [NVIDIA] Deepseek-V4.1: Enable decode DP with Prefill CP on a colocate worker

- 链接: https://github.com/sgl-project/sglang/pull/45729
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/layers/test_dsv41_cp_decode_dp.py`；关联提交 `9481bceea828`
- 自动提取（不是人工审计）: GitHub files API，18 个文件，+600/-60，可读补丁 1058 行。

- `test/registered/unit/layers/test_dsv41_cp_decode_dp.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: _IndexerBackend, __init__, _Attention, _forward_prepare
- `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +93/-15 (108 lines); hunks: -4,6 +4,7; -111,6 +112,7; symbols: refresh_for_breakable_cuda_graph_replay_, DSV4PrefillCPDecodeDPMetadata, copy_, DSV4RawVerifyMetadata
- `python/sglang/srt/models/deepseek_v4.py` modified +86/-9 (95 lines); hunks: -82,7 +82,9; -1016,6 +1018,7 @@ class MqaAttentionBase(nn.Module):; symbols: MqaAttentionBase, __init__, _normalize_q_lora, maybe_use_decode_attn_tp
- `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx` modified +1/-1 (2 lines); hunks: -880,7 +880,7 @@ Adjustments are not in the commands below. Add them when the...

```diff
diff -- test/registered/unit/layers/test_dsv41_cp_decode_dp.py
@@ -0,0 +1,265 @@
+"""CPU coverage for decode attention under DeepSeek-V4.1 prefill CP."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
+import torch
+from sglang.srt.configs.model_config import AttentionArch
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -4,6 +4,7 @@
+from copy import copy
@@ -111,6 +112,7 @@
+from sglang.srt.layers.cp.cp_decode_attn_dp import cp_decode_query_layout
@@ -1280,6 +1282,20 @@ def refresh_for_breakable_cuda_graph_replay_(self, static_metadata: DSV4Metadata
+@dataclass
+class DSV4PrefillCPDecodeDPMetadata(DSV4Metadata):
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -82,7 +82,9 @@
```

### PR #60407 - [Test] [NPU] HiCache: Fix zero L2 host hit rate in DeepSeek-V4.1-Flash 1P1D Mooncake case

- 链接: https://github.com/sgl-project/sglang/pull/60407
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/basic_function/HiCache/mooncake/test_npu_deepseek_v4_1_flash_1017_w4a8_1p1d_16p_mooncake.py`；关联提交 `735c833f3c03`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+35/-22，可读补丁 95 行。

- `test/registered/npu/basic_function/HiCache/mooncake/test_npu_deepseek_v4_1_flash_1017_w4a8_1p1d_16p_mooncake.py` modified +35/-22 (57 lines); hunks: -1,12 +1,20; -179,10 +187,11; symbols: TestNPUDeepSeekV4_1Flash1017W4A8PDSepMooncake, setUpClass, test_npu_deepseek_v4_1_flash_1017_w4a8_1p1d_l2_l3_hit_rate

```diff
diff -- test/registered/npu/basic_function/HiCache/mooncake/test_npu_deepseek_v4_1_flash_1017_w4a8_1p1d_16p_mooncake.py
@@ -1,12 +1,20 @@
-"""DeepSeek-V4.1-Flash-1017 W4A8 1P1D on Mooncake: L3 HiCache storage hit rate.
+"""DeepSeek-V4.1-Flash-1017 W4A8 1P1D on Mooncake: L2 host / L3 storage hit rates.
-not, and both pools use Mooncake for the PD KV transfer. The shared-prefix
-(GSP) bench sizes its working set above the device + host capacity so that
-evictions are pushed to the store and read back, which is what the L2 host and
-L3 storage hit-rate assertions measure.
```

### PR #54844 - [Perf] [AMD] dsv4: aiter MegaMoEv2 fused routes and ROCm router gate for V4.1 DEP on HIP

- 链接: https://github.com/sgl-project/sglang/pull/54844
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`, `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/models/deepseek_v4.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py`；关联提交 `43843984ca16`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+1435/-128，可读补丁 2164 行。

- `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +98/-2 (100 lines); hunks: -11,6 +11,7; -19,7 +20,11; symbols: idle_peer, TestDecoderReplayDpAdmission, _validate, test_supported_moe_paths_admit_dp
- `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py` modified +26/-12 (38 lines); hunks: -68,10 +68,11 @@ def _make_dspark_config(self):; -93,15 +94,22 @@ def test_v41_vision_admits_cuda_megamoe_with_dp_attention(se...; symbols: _make_dspark_config, test_v41_vision_admits_cuda_megamoe_with_dp_attention, test_v41_vision_admits_megamoe_with_dp_attention
- `python/sglang/srt/models/deepseek_v4.py` modified +11/-2 (13 lines); hunks: -5058,7 +5058,15 @@ def _is_mxfp_checkpoint(config: DeepSeekV4Config) -> bool:; -5122,7 +5130,8 @@ def __init__(; symbols: _is_mxfp_checkpoint, _v41_vision_a2a_supported, DeepseekV4ForCausalLM, __init__
- `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +11/-4 (15 lines); hunks: -30,7 +30,7; -494,13 +494,20 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: validate_deepseek_v41_features
- `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` modified +1/-1 (2 lines); hunks: -181,7 +181,7 @@ import { agentxMi355x } from "/src/snippets/agentx/deepseek-...

```diff
diff -- test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py
@@ -11,6 +11,7 @@
+from sglang.srt.arg_groups import deepseek_v4_hook
@@ -19,7 +20,11 @@
-from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
+from sglang.srt.model_executor.cuda_graph_config import (
+    Backend,
+    CudaGraphConfig,
diff -- test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py
@@ -68,10 +68,11 @@ def _make_dspark_config(self):
-    def test_v41_vision_admits_cuda_megamoe_with_dp_attention(self):
+    def test_v41_vision_admits_megamoe_with_dp_attention(self):
-        with DP attention and prefill CP, using no A2A or CUDA MegaMoE.
-        PP and unsupported A2A paths must fail before constructing the tower.
+        with DP attention and prefill CP, using no A2A or MegaMoE: CUDA MegaMoE,
+        or aiter MegaMoEv2 on ROCm without CP (not MegaMoEGfx1250). PP and
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -5058,7 +5058,15 @@ def _is_mxfp_checkpoint(config: DeepSeekV4Config) -> bool:
```

### PR #60546 - [Fix] [AMD] deepseek-v4.1: Fix server startup crash on ROCm after #45729

- 链接: https://github.com/sgl-project/sglang/pull/60546
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`, `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py`；关联提交 `f5795f071928`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+41/-0，可读补丁 54 行。

- `test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py` modified +39/-0 (39 lines); hunks: -461,5 +461,44 @@ def test_tail_graphs_on_hip_without_attention_dp(self):; symbols: test_tail_graphs_on_hip_without_attention_dp, TestHipLowRatioSources, test_borrowed_sources_run_on_the_hip_backend
- `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py` modified +2/-0 (2 lines); hunks: -910,6 +910,8 @@ def folds_encoder_swa_replay(self) -> bool:; symbols: folds_encoder_swa_replay

```diff
diff -- test/registered/unit/layers/test_dsv41_hip_prefill_graph_tail.py
@@ -461,5 +461,44 @@ def test_tail_graphs_on_hip_without_attention_dp(self):
+class TestHipLowRatioSources(CustomTestCase):
+    def test_borrowed_sources_run_on_the_hip_backend(self):
+        """The HIP backend borrows forward_low_ratio_sources from the CUDA backend
+        without inheriting its attributes, so each one it reads must exist on HIP."""
+        backend = _backend()
+        req, pos = torch.tensor([7, 9]), torch.tensor([3, 5])
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
@@ -910,6 +910,8 @@ def folds_encoder_swa_replay(self) -> bool:
+    # Read by the borrowed forward_low_ratio_sources; HIP has no decode DP under prefill CP.
+    enable_decode_dp_for_prefill_cp: bool = False
```

### PR #53720 - [Feat] [NPU] deepseek-v4.1: Support encoder and decoder SWA bounded replay for A5

- 链接: https://github.com/sgl-project/sglang/pull/53720
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `python/sglang/srt/mem_cache/dsv41_request_window.py`, `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py`；关联提交 `c74f8ed0f5ae`
- 自动提取（不是人工审计）: GitHub files API，17 个文件，+2148/-228，可读补丁 3431 行。

- `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` modified +664/-7 (671 lines); hunks: -32,23 +32,51; -85,17 +113,23 @@ def quant_sparse_lightning_indexer_metadata_dsl(*args, **kw...; symbols: TestDraftRingLayout, test_wrapped_rows_and_page_table_reuse, _Ds41Stub, quant_sparse_lightning_indexer_metadata_dsl
- `python/sglang/srt/mem_cache/dsv41_request_window.py` modified +58/-33 (91 lines); hunks: -11,6 +11,7; -108,14 +109,14 @@ def window_layout(; symbols: window_layout, copy_packed_tokens, _capturing, PackedWindowView
- `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +17/-2 (19 lines); hunks: -38,6 +38,14; -377,10 +385,11 @@ def validate_deepseek_v41_features(server_args: ServerArgs...; symbols: _is_npu_arch35, _attention_is_tensor_parallel, validate_deepseek_v41_features
- `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` modified +13/-6 (19 lines); hunks: -1238,12 +1238,13 @@ def __init__(; -1254,11 +1255,12 @@ def __init__(; symbols: __init__, _window_kv_layout, _request_window_config, compressed_kv_layout

```diff
diff -- test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
@@ -32,23 +32,51 @@
-from sglang.srt.hardware_backend.npu.dsv4 import dsv4_memory_pool
-from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
+from sglang.srt.hardware_backend.npu.dsv4 import (
+    dsv4_memory_pool,
+)
+from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
diff -- python/sglang/srt/mem_cache/dsv41_request_window.py
@@ -11,6 +11,7 @@
+from sglang.srt.utils.device import is_device_stream_capturing
@@ -108,14 +109,14 @@ def window_layout(
-    if req.is_cuda and not _is_hip:
+    if not _is_hip and req.device.type in ("cuda", "npu"):
-            and not _capturing()
+            and not is_device_stream_capturing(req.device)
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -38,6 +38,14 @@
```

### PR #60833 - [Doc] [AMD] cookbook: Add DeepSeek-V4.1-Flash MI355X DEP8 AgentX recipe

- 链接: https://github.com/sgl-project/sglang/pull/60833
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx`；关联提交 `7b3c53a25ee3`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+180/-2，可读补丁 195 行。

- `docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx` modified +180/-2 (182 lines); hunks: -1,8 +1,8; -562,5 +562,183 @@ export const agentxMi355x = {

```diff
diff -- docs/src/snippets/agentx/deepseek-ai/deepseek-v4_1-mi355x.jsx
@@ -1,8 +1,8 @@
-// DEP2 (HiCache) c128-c256, each point as srt-slurm resolves it, minus --served-model-name (the
-// model path) and the Python launcher variables.
+// DEP2 (HiCache) c128-c256, and SemiAnalysisAI/InferenceX#5914's: DEP8 c256-c512. Each point is as srt-slurm
+// resolves it, minus --served-model-name (the model path) and the Python launcher variables.
@@ -562,5 +562,183 @@ export const agentxMi355x = {
+    {
```

### PR #58559 - [Perf] multimodal/cache: Serve resent DeepSeek-V4.1 screenshots from the preprocess cache

- 链接: https://github.com/sgl-project/sglang/pull/58559
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/multimodal/deepseek_v41_image_processing.py`, `python/sglang/srt/multimodal/processors/deepseek_v41.py`, `test/registered/unit/multimodal/test_deepseek_v41_processor.py`；关联提交 `6de14775fa9c`
- 自动提取（不是人工审计）: GitHub files API，29 个文件，+2216/-467，可读补丁 3502 行。

- `test/registered/unit/multimodal/test_deepseek_v41_processor.py` modified +184/-1 (185 lines); hunks: -11,15 +11,21; -283,6 +289,183 @@ def test_text_prompt_rejects_images_without_placeholders(s...; symbols: test_text_prompt_rejects_images_without_placeholders, test_conversation_resending_screenshots_matches_the_uncached_output, record, test_only_patches_normalized_from_uint8_are_packed
- `python/sglang/srt/multimodal/processors/deepseek_v41.py` modified +177/-1 (178 lines); hunks: -3,19 +3,30; -27,11 +38,70; symbols: DeepseekV41ImageProcessor, _pack_patches, DeepseekV41ImageArtifact, has_feature
- `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` modified +24/-0 (24 lines); hunks: -20,6 +20,30; symbols: unpack_patches, num_image_tokens
- `python/sglang/srt/models/deepseek_v4.py` modified +8/-5 (13 lines); hunks: -225,8 +225,10; -5350,11 +5352,12 @@ def get_image_feature(self, items):; symbols: get_image_feature

```diff
diff -- test/registered/unit/multimodal/test_deepseek_v41_processor.py
@@ -11,15 +11,21 @@
+from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
+    PACKED_PATCHES_KEY,
+    unpack_patches,
-from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
+from sglang.srt.multimodal.processors.deepseek_v41 import (
+    DeepseekV41ImageProcessor,
diff -- python/sglang/srt/multimodal/processors/deepseek_v41.py
@@ -3,19 +3,30 @@
+from typing import Optional
+import msgspec
+from sglang.srt.multimodal.cache import resolve_multimodal_item_hash
+    PACKED_PATCHES_KEY,
+    num_image_tokens,
+    unpack_patches,
diff -- python/sglang/srt/multimodal/deepseek_v41_image_processing.py
@@ -20,6 +20,30 @@
```

### PR #54400 - [Feat] [NPU] deepseek-v4.1: Support interleaved prefill context parallelism

- 链接: https://github.com/sgl-project/sglang/pull/54400
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/deepseek_v4_hook.py`, `python/sglang/srt/models/deepseek_v4.py`；关联提交 `28bf1376b2c9`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+130/-17，可读补丁 268 行。

- `python/sglang/srt/models/deepseek_v4.py` modified +4/-0 (4 lines); hunks: -4950,8 +4950,12 @@ def _forward_impl(; symbols: _forward_impl
- `python/sglang/srt/arg_groups/deepseek_v4_hook.py` modified +7/-0 (7 lines); hunks: -371,6 +371,13 @@ def validate_deepseek_v41_features(server_args: ServerArgs)...; symbols: validate_deepseek_v41_features

```diff
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -4950,8 +4950,12 @@ def _forward_impl(
+                and getattr(self.config, "model_type", None) != "deepseek_v41"
+            # V4.1's Engram hashes the full prompt and its compressor restores
+            # global request metadata. Keep the batch positions global; attention
+            # receives the CP-local positions explicitly from the runner.
diff -- python/sglang/srt/arg_groups/deepseek_v4_hook.py
@@ -371,6 +371,13 @@ def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
+    # Engram gathers IDs over CP before reducing embeddings over the full TP group.
+    if is_npu() and cfg.enable_prefill_cp and cfg.attn_dp_size != 1:
+        raise ValueError(
+            "DeepSeek-V4.1 prefill CP on NPU requires --attn-dp-size 1 "
+            f"(got {cfg.attn_dp_size}). Disable --enable-prefill-cp "
+            "to use multiple attention DP replicas."
```

### PR #61346 - [CI] test: Trim anti-pattern and niche-hardware CPU unit tests

- 链接: https://github.com/sgl-project/sglang/pull/61346
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py`, `test/registered/unit/layers/test_dsv41_candidate_graph_variants.py`, `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py`, `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py`, `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` 等 10 个文件；关联提交 `27f76d59c592`
- 自动提取（不是人工审计）: GitHub files API，211 个文件，+319/-16945，可读补丁 20857 行。

- `test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py` modified +7/-245 (252 lines); hunks: -1,4 +1,4; -7,258 +7,16; symbols: make_model, make_batch, make_tail, TestCpBoundedReplayOutput
- `test/registered/unit/models/test_deepseek_v4_boundary.py` modified +3/-168 (171 lines); hunks: -1,85 +1,21; -124,107 +60,6 @@ def test_replicated_shared_left_to_a_later_sum_is_counted_o...; symbols: TestHcConsumer, test_dspark_tap_hands_materialized_stream_to_next_layer, Layer, __init__
- `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` modified +1/-144 (145 lines); hunks: -1,159 +1,16; symbols: TestPlatformDispatch, test_cuda_main_loop_materializes_and_clears_output, layer, test_nextn_exception_releases_invocation_transport
- `test/registered/unit/models/test_deepseek_v41_multimodal_cp.py` modified +0/-119 (119 lines); hunks: -261,40 +261,6 @@ def body(ids, positions, fb, input_embeds):; -317,90 +283,5 @@ def fail(**kwargs):; symbols: body, test_vision_enabled_text_batch_skips_image_encoder, test_decode_idle_and_verify_preserve_vocab_ids, test_image_embedding_failure_does_not_mutate_scheduler_ids
- `test/registered/unit/layers/test_dsv41_late_layer_tail_readers.py` modified +2/-77 (79 lines); hunks: -10,7 +10,6; -341,7 +340,7 @@ class TestDecoderReplayDpAdmission(CustomTestCase):; symbols: TestDecoderReplayDpAdmission, _validate, test_supported_moe_paths_admit_dp
- `test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py` modified +3/-29 (32 lines); hunks: -8,9 +8,6; -42,17 +39,6 @@ def _publish(self, enforce):; symbols: _publish, _install, _make_dspark_config, test_v41_vision_admits_megamoe_with_dp_attention
- `test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py` modified +0/-24 (24 lines); hunks: -86,14 +86,6 @@ def setUpClass(cls):; -367,8 +359,6 @@ def test_reasoning_effort_matches_across_endpoints(self):; symbols: setUpClass, _token, _prompt, test_tool_result_images_follow_prompt_order
- `test/registered/unit/models/test_deepseek_v4_mxfp4_shared_expert_requant.py` modified +0/-17 (17 lines); hunks: -1,9 +1,7; -70,21 +68,6 @@ def test_packing_layout_contract(self):; symbols: test_packing_layout_contract, test_ties_round_to_even, test_roundtrip_error_is_mxfp4_sized

```diff
diff -- test/registered/unit/models/test_deepseek_v41_cp_bounded_replay.py
@@ -1,4 +1,4 @@
-"""CP bounded replay preserves compact global rows through logits and DSpark."""
+"""EAGLE NextN CP prefill preserves full rows with and without bounded replay."""
@@ -7,258 +7,16 @@
-from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
-from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
-def make_model(capture=True, bounded=True):
diff -- test/registered/unit/models/test_deepseek_v4_boundary.py
@@ -1,85 +1,21 @@
-"""mHC consumer ownership, replicated shared add, and source row contracts."""
+"""Replicated shared add and source row contracts."""
-from contextlib import nullcontext
-from unittest.mock import Mock, patch
+from unittest.mock import patch
-from sglang.srt.models import deepseek_v4_mhc as mhc
diff -- test/registered/unit/models/test_deepseek_v4_platform_dispatch.py
@@ -1,159 +1,16 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
