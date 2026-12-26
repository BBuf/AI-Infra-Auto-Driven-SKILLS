# TokenSpeed GLM-5 Series 模型 PR 优化历史

## 2026-12-26 · GLM-5.4 哪些 RoPE 查表可以省掉？

[PR #5225](https://github.com/lightseekorg/tokenspeed/pull/5225) 于 2026-12-26 00:09:20 UTC 合入。[完整补丁](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc)，涉及 7 个文件，+390/−35。
原来每次走到共享的解码层，都要按时间、高度、宽度三个坐标再查一遍相同的正余弦值。现在[目标模型](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/python/tokenspeed/runtime/models/glm_loop.py#L652-L704)和 [NextN 草稿模型](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/python/tokenspeed/runtime/models/glm_loop.py#L939-L948)各自在一次前向里把需要的行取出来。注意力和索引器用不同的 RoPE 时各查一次，共用同一个对象时只查一次。[一维位置](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/python/tokenspeed/runtime/models/glm_loop.py#L359-L367)直接透传。对于三轴坐标，[decode monokernel](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/python/tokenspeed/runtime/models/glm_loop_monokernel.py#L346-L359) 支持当前行数时直接读原坐标，其他行数和 prefill 才用提前取好的表。

用 PyTorch 2.16.0 在 CPU 上单独跑了改动前后的查表代码。用[测试里的两张表](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/test/runtime/models/test_glm_loop.py#L730-L755)各读三次，实际索引原表的次数从 6 次降到 2 次。往同一个形状为 `[3, 7]` 的位置张量里先后写入两组坐标，两轮结果都和旧版逐字节一致。单取[最后 4 个 token](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/python/tokenspeed/runtime/models/glm_loop.py#L266-L282) 也一样。因为表已经从下标 3 开始切了，切片内的行号是 `[0, 1, 2, 3]`。这次只数了查表次数，没跑 GPU 图回放，也没测服务延迟。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/recipes/glm-5-3-flash.md` | 未匹配到收录的 PR |
| `docs/recipes/glm-5-3.md` | 未匹配到收录的 PR |
| `docs/recipes/glm-5-4.md` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5198](https://github.com/lightseekorg/tokenspeed/pull/5198) |
| `python/tokenspeed/runtime/configs/glm53_flash_config.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259), [#2774](https://github.com/lightseekorg/tokenspeed/pull/2774), [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `python/tokenspeed/runtime/configs/glm_loop_config.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `python/tokenspeed/runtime/layers/attention/backends/glm_loop.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `python/tokenspeed/runtime/layers/attention/configs/glm_loop.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_glm53_flash.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm_loop.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `python/tokenspeed/runtime/models/glm5.py` | [#348](https://github.com/lightseekorg/tokenspeed/pull/348), [#509](https://github.com/lightseekorg/tokenspeed/pull/509), [#528](https://github.com/lightseekorg/tokenspeed/pull/528), [#533](https://github.com/lightseekorg/tokenspeed/pull/533), [#554](https://github.com/lightseekorg/tokenspeed/pull/554), [#586](https://github.com/lightseekorg/tokenspeed/pull/586), [#590](https://github.com/lightseekorg/tokenspeed/pull/590), [#599](https://github.com/lightseekorg/tokenspeed/pull/599), [#835](https://github.com/lightseekorg/tokenspeed/pull/835), [#1240](https://github.com/lightseekorg/tokenspeed/pull/1240), [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259), [#1840](https://github.com/lightseekorg/tokenspeed/pull/1840), ... (23 total) |
| `python/tokenspeed/runtime/models/glm53_flash.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259), [#1429](https://github.com/lightseekorg/tokenspeed/pull/1429), [#2774](https://github.com/lightseekorg/tokenspeed/pull/2774), [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986), [#2997](https://github.com/lightseekorg/tokenspeed/pull/2997), [#3018](https://github.com/lightseekorg/tokenspeed/pull/3018), [#4069](https://github.com/lightseekorg/tokenspeed/pull/4069), [#4094](https://github.com/lightseekorg/tokenspeed/pull/4094), [#4348](https://github.com/lightseekorg/tokenspeed/pull/4348), [#4349](https://github.com/lightseekorg/tokenspeed/pull/4349), [#4587](https://github.com/lightseekorg/tokenspeed/pull/4587), [#4588](https://github.com/lightseekorg/tokenspeed/pull/4588), ... (15 total) |
| `python/tokenspeed/runtime/models/glm53_flash_monokernel.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `python/tokenspeed/runtime/models/glm53_flash_nextn.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259), [#2774](https://github.com/lightseekorg/tokenspeed/pull/2774), [#4069](https://github.com/lightseekorg/tokenspeed/pull/4069), [#5008](https://github.com/lightseekorg/tokenspeed/pull/5008), [#5220](https://github.com/lightseekorg/tokenspeed/pull/5220) |
| `python/tokenspeed/runtime/models/glm_loop.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5178](https://github.com/lightseekorg/tokenspeed/pull/5178), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179), [#5225](https://github.com/lightseekorg/tokenspeed/pull/5225) |
| `python/tokenspeed/runtime/models/glm_loop_monokernel.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179), [#5225](https://github.com/lightseekorg/tokenspeed/pull/5225) |
| `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259), [#3018](https://github.com/lightseekorg/tokenspeed/pull/3018), [#4069](https://github.com/lightseekorg/tokenspeed/pull/4069), [#4259](https://github.com/lightseekorg/tokenspeed/pull/4259), [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5225](https://github.com/lightseekorg/tokenspeed/pull/5225) |
| `test/agentic_benchmark/glm5.2/tokenspeed/agentic_bench.sh` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/tokenspeed/collect_outputs.py` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_ep4.sh` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_tp4.sh` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_ep8.sh` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_tp8.sh` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/trtllm/agentic_bench.sh` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532), [#581](https://github.com/lightseekorg/tokenspeed/pull/581) |
| `test/agentic_benchmark/glm5.2/trtllm/collect_outputs.py` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/trtllm/configs/attn_tp4_moe_ep4.yaml` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/trtllm/configs/attn_tp4_moe_tp4.yaml` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/trtllm/configs/attn_tp8_moe_ep8.yaml` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/agentic_benchmark/glm5.2/trtllm/configs/attn_tp8_moe_tp8.yaml` | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) |
| `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml` | [#572](https://github.com/lightseekorg/tokenspeed/pull/572), [#1942](https://github.com/lightseekorg/tokenspeed/pull/1942) |
| `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259), [#1581](https://github.com/lightseekorg/tokenspeed/pull/1581) |
| `test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml` | [#4154](https://github.com/lightseekorg/tokenspeed/pull/4154) |
| `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml` | [#4154](https://github.com/lightseekorg/tokenspeed/pull/4154) |
| `test/runtime/distributed/test_glm53_flash_monokernel_memory.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `test/runtime/distributed/test_glm53_flash_nextn_front.py` | [#5220](https://github.com/lightseekorg/tokenspeed/pull/5220) |
| `test/runtime/distributed/test_glm_loop_dcp.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5214](https://github.com/lightseekorg/tokenspeed/pull/5214), [#5225](https://github.com/lightseekorg/tokenspeed/pull/5225) |
| `test/runtime/models/test_glm53_flash_models.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259), [#1429](https://github.com/lightseekorg/tokenspeed/pull/1429), [#2774](https://github.com/lightseekorg/tokenspeed/pull/2774), [#4069](https://github.com/lightseekorg/tokenspeed/pull/4069), [#4094](https://github.com/lightseekorg/tokenspeed/pull/4094), [#4345](https://github.com/lightseekorg/tokenspeed/pull/4345), [#4348](https://github.com/lightseekorg/tokenspeed/pull/4348), [#5008](https://github.com/lightseekorg/tokenspeed/pull/5008), [#5220](https://github.com/lightseekorg/tokenspeed/pull/5220) |
| `test/runtime/models/test_glm_loop.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5178](https://github.com/lightseekorg/tokenspeed/pull/5178), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179), [#5225](https://github.com/lightseekorg/tokenspeed/pull/5225) |
| `test/runtime/test_glm53_flash_cache_pool.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) |
| `test/runtime/test_glm53_flash_cache_spec.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) |
| `test/runtime/test_glm53_flash_config.py` | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259), [#2774](https://github.com/lightseekorg/tokenspeed/pull/2774) |
| `test/runtime/test_glm53_flash_draft_front_memory.py` | [#5220](https://github.com/lightseekorg/tokenspeed/pull/5220) |
| `test/runtime/test_glm53_flash_indexer_wk_loading.py` | [#3018](https://github.com/lightseekorg/tokenspeed/pull/3018) |
| `test/runtime/test_glm53_flash_monokernel_seam.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `test/runtime/test_glm5_decode_prologue.py` | [#4094](https://github.com/lightseekorg/tokenspeed/pull/4094), [#4245](https://github.com/lightseekorg/tokenspeed/pull/4245) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/README.md` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006), [#5227](https://github.com/lightseekorg/tokenspeed/pull/5227) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/__init__.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/dims.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/dsa.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/entry.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/experts.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006), [#5227](https://github.com/lightseekorg/tokenspeed/pull/5227) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/layer.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006), [#5227](https://github.com/lightseekorg/tokenspeed/pull/5227) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/router.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/seam.py` | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006), [#5227](https://github.com/lightseekorg/tokenspeed/pull/5227) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/README.md` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/__init__.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/attn_layer.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5178](https://github.com/lightseekorg/tokenspeed/pull/5178), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/dims.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/draft_moe.py` | [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/moe_ffn.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5178](https://github.com/lightseekorg/tokenspeed/pull/5178), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/moe_mlp.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/mxfp8.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/repeat_attn.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/repeat_value.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/routed_mlp.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/routed_up.py` | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090), [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md` | [#4123](https://github.com/lightseekorg/tokenspeed/pull/4123), [#4394](https://github.com/lightseekorg/tokenspeed/pull/4394) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json` | [#4123](https://github.com/lightseekorg/tokenspeed/pull/4123), [#4394](https://github.com/lightseekorg/tokenspeed/pull/4394) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/gemm.json` | [#4123](https://github.com/lightseekorg/tokenspeed/pull/4123) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/moe.json` | [#4123](https://github.com/lightseekorg/tokenspeed/pull/4123) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json` | [#1721](https://github.com/lightseekorg/tokenspeed/pull/1721), [#4394](https://github.com/lightseekorg/tokenspeed/pull/4394) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/gemm.json` | 未匹配到收录的 PR |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/kda.json` | [#1721](https://github.com/lightseekorg/tokenspeed/pull/1721) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json` | [#1723](https://github.com/lightseekorg/tokenspeed/pull/1723) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/residual.json` | 未匹配到收录的 PR |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/README.md` | [#5238](https://github.com/lightseekorg/tokenspeed/pull/5238) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/dsa.json` | [#5238](https://github.com/lightseekorg/tokenspeed/pull/5238) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/gemm.json` | [#5238](https://github.com/lightseekorg/tokenspeed/pull/5238) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/moe.json` | [#5238](https://github.com/lightseekorg/tokenspeed/pull/5238) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/monokernel.json` | [#5238](https://github.com/lightseekorg/tokenspeed/pull/5238) |
| ... | 16 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc)（2026-12-26）
- git 追溯 PR 数: 51
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 51
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-06-22 | [#348](https://github.com/lightseekorg/tokenspeed/pull/348) | merged | [Model] GLM-5 support: DSA sparse attention, MTP speculative decoding, CUDA graph decode | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-06-25 | [#509](https://github.com/lightseekorg/tokenspeed/pull/509) | merged | Fix: GLM5 DSA MTP TP4 IMA Error | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-06-26 | [#533](https://github.com/lightseekorg/tokenspeed/pull/533) | merged | fix(glm5.2): fix indexer_topk_prefil params for batched long prefill IMA | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-06-29 | [#554](https://github.com/lightseekorg/tokenspeed/pull/554) | merged | fix(glm-5.2): remove unnecessary DSA KV-cache and flashmla DSA path | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-07-01 | [#528](https://github.com/lightseekorg/tokenspeed/pull/528) | merged | Initial glm 5.2 support on amd | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-07-01 | [#572](https://github.com/lightseekorg/tokenspeed/pull/572) | merged | feat(glm-5.2): support hierarchical (host/L2) KV cache for DSA | `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml`, `python/tokenspeed/runtime/layers/attention/kv_cache/dsa.py`, `python/tokenspeed/runtime/layers/attention/configs/dsa.py` |
| 2026-07-02 | [#532](https://github.com/lightseekorg/tokenspeed/pull/532) | merged | test: glm-5.2 agentic bench | `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_tp4.sh`, `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_ep8.sh` |
| 2026-07-02 | [#581](https://github.com/lightseekorg/tokenspeed/pull/581) | merged | test: fix glm-5.2 agentic bench | `test/agentic_benchmark/glm5.2/trtllm/agentic_bench.sh` |
| 2026-07-03 | [#586](https://github.com/lightseekorg/tokenspeed/pull/586) | merged | perf(glm-5.2): drop full-topk path and hadamard transform, use flashinfer LayerNorm for DSA decode path | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-07-04 | [#590](https://github.com/lightseekorg/tokenspeed/pull/590) | merged | chore(glm-5.2): cleanup bf16 index_k cache for DSA | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-07-07 | [#599](https://github.com/lightseekorg/tokenspeed/pull/599) | merged | perf(glm-5.2): remove per-token expansion of seq_lens and block_table for DSA decode path | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-07-29 | [#835](https://github.com/lightseekorg/tokenspeed/pull/835) | merged | fix(glm5.2): dsa with bf16 kv cache on amd | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-08-27 | [#1240](https://github.com/lightseekorg/tokenspeed/pull/1240) | merged | perf(glm5): reuse DSA prefill plans across indexer layers | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-09-01 | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) | merged | feat(glm-5.3-flash): add day-0 serving support | `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py`, `test/runtime/models/test_glm53_flash_models.py` |
| 2026-09-08 | [#1429](https://github.com/lightseekorg/tokenspeed/pull/1429) | merged | perf(amd): Optimize GLM-5.3-Flash KPool decode and tail handling | `test/runtime/models/test_glm53_flash_models.py`, `python/tokenspeed/runtime/models/glm53_flash.py` |
| 2026-09-15 | [#1581](https://github.com/lightseekorg/tokenspeed/pull/1581) | merged | Update SMG pins with GLM-5.3 Flash grammar compatibility | `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml`, `python/pyproject.toml` |
| 2026-09-23 | [#1721](https://github.com/lightseekorg/tokenspeed/pull/1721) | merged | ci(amd-kernel): Add GLM 5.3 Flash DSA Kernel Benchmarks | `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/kda.json` |
| 2026-09-23 | [#1723](https://github.com/lightseekorg/tokenspeed/pull/1723) | merged | ci(amd-kernel): Add GLM 5.3 Flash MoE Kernel Benchmarks | `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json` |
| 2026-09-28 | [#1840](https://github.com/lightseekorg/tokenspeed/pull/1840) | merged | fix(glm5): pass explicit batch invariance to DSA top-k | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-10-03 | [#1942](https://github.com/lightseekorg/tokenspeed/pull/1942) | merged | ci: make glm-5.2 nvfp4 aime26 eval manual only | `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml` |
| 2026-10-30 | [#2774](https://github.com/lightseekorg/tokenspeed/pull/2774) | merged | fix(glm53): honor checkpoint MTP index sharing | `test/runtime/models/test_glm53_flash_models.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/configs/glm53_flash_config.py` |
| 2026-11-04 | [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986) | merged | refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP | `python/tokenspeed/runtime/models/glm53_flash.py` |
| 2026-11-04 | [#2997](https://github.com/lightseekorg/tokenspeed/pull/2997) | merged | refactor(moe): share one MoE block forward across DSV3, GLM-5.3-Flash and MiniMax-M3 | `python/tokenspeed/runtime/models/glm53_flash.py` |
| 2026-11-06 | [#3018](https://github.com/lightseekorg/tokenspeed/pull/3018) | merged | fix(glm53-flash): dequantize an FP8 indexer wk into the fused projection | `python/tokenspeed/runtime/models/glm5.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` |
| 2026-12-01 | [#4069](https://github.com/lightseekorg/tokenspeed/pull/4069) | merged | fix(amd): serve Quark MXFP4 GLM-5.3 checkpoints with block-FP8 layers | `test/runtime/models/test_glm53_flash_models.py`, `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py`, `python/tokenspeed/runtime/models/glm53_flash_nextn.py` |
| 2026-12-03 | [#4123](https://github.com/lightseekorg/tokenspeed/pull/4123) | merged | ci(amd-kernel): add GLM-5.3 gfx950 benchmarks | `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/moe.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/gemm.json` |
| 2026-12-03 | [#4154](https://github.com/lightseekorg/tokenspeed/pull/4154) | merged | ci: gate the AMD Quark GLM-5.3 checkpoints on gfx950 | `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml`, `test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml` |
| 2026-12-04 | [#4094](https://github.com/lightseekorg/tokenspeed/pull/4094) | merged | perf(gfx950): faster GLM-5.3 DSA decode attention and MLA prologue | `python/tokenspeed/runtime/models/glm5.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `test/runtime/models/test_glm53_flash_models.py` |
| 2026-12-05 | [#4241](https://github.com/lightseekorg/tokenspeed/pull/4241) | merged | perf(gfx950): producer-quantized FP8 rows for GLM-5.3's block-FP8 projections | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-12-05 | [#4255](https://github.com/lightseekorg/tokenspeed/pull/4255) | merged | feat(glm5): padded prefill replay graphs for GLM-MoE-DSA | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-12-05 | [#4245](https://github.com/lightseekorg/tokenspeed/pull/4245) | merged | perf(gfx950): faster GLM-5.3 DSA indexer decode and prefill | `python/tokenspeed/runtime/models/glm5.py`, `test/runtime/test_glm5_decode_prologue.py` |
| 2026-12-06 | [#4259](https://github.com/lightseekorg/tokenspeed/pull/4259) | merged | perf(glm5): faster MTP draft step; fix the NextN draft embedding under TP | `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` |
| 2026-12-08 | [#4349](https://github.com/lightseekorg/tokenspeed/pull/4349) | merged | perf(glm53-flash): capture more of the prefill forward in the graph | `python/tokenspeed/runtime/models/glm53_flash.py` |
| 2026-12-08 | [#4348](https://github.com/lightseekorg/tokenspeed/pull/4348) | merged | perf(glm53-flash): fuse the decode mHC boundaries on gfx950 | `python/tokenspeed/runtime/models/glm53_flash.py`, `test/runtime/models/test_glm53_flash_models.py` |
| 2026-12-08 | [#4394](https://github.com/lightseekorg/tokenspeed/pull/4394) | merged | ci(amd-kernel): Benchmark GLM-5.3 sparse prefill over overlapping selections | `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json` |
| 2026-12-08 | [#4345](https://github.com/lightseekorg/tokenspeed/pull/4345) | merged | perf(dsa): split GLM-5.3-Flash KPool selection over attention-TP ranks | `test/runtime/models/test_glm53_flash_models.py`, `python/tokenspeed/runtime/layers/attention/kpool.py`, `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` |
| 2026-12-12 | [#4588](https://github.com/lightseekorg/tokenspeed/pull/4588) | merged | perf(gfx950): fuse the router and top-k for GLM-5.3-Flash's 288 experts | `python/tokenspeed/runtime/models/glm53_flash.py` |
| 2026-12-13 | [#4587](https://github.com/lightseekorg/tokenspeed/pull/4587) | merged | perf(glm53-flash): run the MXFP4 shared expert inside the routed A4W4 launch | `python/tokenspeed/runtime/models/glm53_flash.py` |
| 2026-12-13 | [#4611](https://github.com/lightseekorg/tokenspeed/pull/4611) | merged | fix(runtime): compile GLM-5.3-Flash's serving kernels at startup | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-12-13 | [#4614](https://github.com/lightseekorg/tokenspeed/pull/4614) | merged | perf(dcp): faster KV-parallel decode for GLM-5.3 on gfx950 | `python/tokenspeed/runtime/models/glm5.py` |
| 2026-12-22 | [#5006](https://github.com/lightseekorg/tokenspeed/pull/5006) | merged | feat(glm53-flash): gfx950 FFN-half decode monokernel with the DSA attention front | `python/tokenspeed/runtime/models/glm53_flash_monokernel.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/configs/glm53_flash_config.py` |
| 2026-12-22 | [#5008](https://github.com/lightseekorg/tokenspeed/pull/5008) | merged | feat(glm53-flash): draft through an FP8 copy of the shared LM head | `test/runtime/models/test_glm53_flash_models.py`, `python/tokenspeed/runtime/models/glm53_flash_nextn.py` |
| 2026-12-25 | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) | merged | feat(glm-5.4): add glm5.4 serving support for blackwell and cdna4 | `test/runtime/models/test_glm_loop.py`, `python/tokenspeed/runtime/models/glm_loop.py`, `python/tokenspeed/runtime/models/glm_loop_monokernel.py` |
| 2026-12-25 | [#5198](https://github.com/lightseekorg/tokenspeed/pull/5198) | merged | docs(glm-5.4): run 32 requests at a time in the sharded AMD recipe | `docs/recipes/glm-5-4.md` |
| 2026-12-25 | [#5178](https://github.com/lightseekorg/tokenspeed/pull/5178) | merged | perf(gfx950): faster MXFP8 experts and sharded DSA prefill | `test/runtime/models/test_glm_loop.py`, `python/tokenspeed/runtime/models/glm_loop.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm_loop_moe_ffn_gfx950.py` |
| 2026-12-25 | [#5179](https://github.com/lightseekorg/tokenspeed/pull/5179) | merged | perf(glm-5.4): run the draft layer in the decode monokernel | `test/runtime/models/test_glm_loop.py`, `python/tokenspeed/runtime/models/glm_loop_monokernel.py`, `python/tokenspeed/runtime/models/glm_loop.py` |
| 2026-12-25 | [#5220](https://github.com/lightseekorg/tokenspeed/pull/5220) | merged | perf(models): GLM-5.3-Flash MTP front without an exchange before eh_proj | `python/tokenspeed/runtime/models/glm53_flash_nextn.py`, `test/runtime/models/test_glm53_flash_models.py`, `python/tokenspeed/runtime/models/glm53_flash.py` |
| 2026-12-25 | [#5214](https://github.com/lightseekorg/tokenspeed/pull/5214) | merged | fix(dcp): gather the group value weight only for the tail's value width | `python/tokenspeed/runtime/models/glm5.py`, `test/runtime/distributed/test_glm_loop_dcp.py` |
| 2026-12-25 | [#5227](https://github.com/lightseekorg/tokenspeed/pull/5227) | merged | perf(monokernel): GLM-5.3-Flash MoE partials past two rows as zero-sentinel words | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/seam.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm53_flash_ffn_gfx950.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/README.md` |
| 2026-12-25 | [#5238](https://github.com/lightseekorg/tokenspeed/pull/5238) | merged | bench(gfx950): GLM-5.4 decode cases with the shapes of an agentic load | `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/gemm.json`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/glm_loop.py` |
| 2026-12-26 | [#5225](https://github.com/lightseekorg/tokenspeed/pull/5225) | merged | perf(glm-5.4): gather the RoPE rows once a forward | `test/runtime/models/test_glm_loop.py`, `python/tokenspeed/runtime/models/glm_loop.py`, `python/tokenspeed/runtime/models/glm_loop_monokernel.py` |

## 逐 PR diff 审计卡

### PR #348 - [Model] GLM-5 support: DSA sparse attention, MTP speculative decoding, CUDA graph decode

- 链接: https://github.com/lightseekorg/tokenspeed/pull/348
- 状态/时间: merged / 2026-06-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `1492030a2a02`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+5363/-50，可读 patch 5779 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` added +2108/-0 (2108 lines); hunks: -0,0 +1,2108; symbols: GlmDsaIndexerOutput, GlmDsaPrefillTopK, GlmDsaDecodeTopK, GlmDsaDecodeWindow，涉及 `GlmDsaIndexerOutput, GlmDsaPrefillTopK, GlmDsaDecodeTopK`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` added +2108/-0 (2108 lines); hunks: -0,0 +1,2108; symbols: GlmDsaIndexerOutput, GlmDsaPrefillTopK, GlmDsaDecodeTopK, GlmDsaDecodeWindow
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -0,0 +1,2108 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` added +2108/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_dp_sampling_routing_metadata.py`, `tokenspeed-kernel/test/test_kernel_api_selection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #509 - Fix: GLM5 DSA MTP TP4 IMA Error

- 链接: https://github.com/lightseekorg/tokenspeed/pull/509
- 状态/时间: merged / 2026-06-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `38ad3ed9b70f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+215/-39，可读 patch 423 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +17/-4 (21 lines); hunks: -1089,7 +1089,14 @@ def _compute_decode_topk_indices_deepgemm(; -1106,6 +1113,11 @@ def _compute_decode_topk_indices_deepgemm(; symbols: _compute_decode_topk_indices_deepgemm, forward，涉及 `_compute_decode_topk_indices_deepgemm, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +17/-4 (21 lines); hunks: -1089,7 +1089,14 @@ def _compute_decode_topk_indices_deepgemm(; -1106,6 +1113,11 @@ def _compute_decode_topk_indices_deepgemm(; symbols: _compute_decode_topk_indices_deepgemm, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -1089,7 +1089,14 @@ def _compute_decode_topk_indices_deepgemm(
-        if schedule_metadata is None:
+        schedule_shape = tuple(seq_lens_2d.shape)
+        if (
+            schedule_metadata is None
+            or getattr(decode_metadata, "_dsa_paged_mqa_schedule_q_len", None)
+            != q_len_per_req
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +17/-4
- 验证与风险: diff 自带测试面 `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #533 - fix(glm5.2): fix indexer_topk_prefil params for batched long prefill IMA

- 链接: https://github.com/lightseekorg/tokenspeed/pull/533
- 状态/时间: merged / 2026-06-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `3e7fd51bfb4a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+6/-4，可读 patch 30 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +6/-4 (10 lines); hunks: -1352,14 +1352,16 @@ def _compute_prefill_topk_indices_deepgemm(; -1370,8 +1372,8 @@ def _compute_prefill_topk_indices_deepgemm(; symbols: _compute_prefill_topk_indices_deepgemm，涉及 `_compute_prefill_topk_indices_deepgemm`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +6/-4 (10 lines); hunks: -1352,14 +1352,16 @@ def _compute_prefill_topk_indices_deepgemm(; -1370,8 +1372,8 @@ def _compute_prefill_topk_indices_deepgemm(; symbols: _compute_prefill_topk_indices_deepgemm
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -1352,14 +1352,16 @@ def _compute_prefill_topk_indices_deepgemm(
+        local_starts_i32 = torch.zeros_like(row_starts_i32)
+        causal_lens_i32 = causal_lens.to(torch.int32).contiguous()
-                row_starts_i32[start:end].contiguous(),
-                row_ends_i32[start:end].contiguous(),
+                row_starts_i32[start:end],
+                row_ends_i32[start:end],
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +6/-4
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #554 - fix(glm-5.2): remove unnecessary DSA KV-cache and flashmla DSA path

- 链接: https://github.com/lightseekorg/tokenspeed/pull/554
- 状态/时间: merged / 2026-06-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `8a9a2c656045`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+82/-693，可读 patch 1114 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +10/-18 (28 lines); hunks: -1036,8 +1036,8 @@ def _compute_decode_topk_indices_deepgemm(; -1118,14 +1118,12 @@ def _compute_decode_topk_indices_deepgemm(; symbols: _compute_decode_topk_indices_deepgemm, _compute_prefill_topk_indices, _compute_prefill_topk_indices_deepgemm，涉及 `_compute_decode_topk_indices_deepgemm, _compute_prefill_topk_indices, _compute_prefill_topk_indices_deepgemm`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +10/-18 (28 lines); hunks: -1036,8 +1036,8 @@ def _compute_decode_topk_indices_deepgemm(; -1118,14 +1118,12 @@ def _compute_decode_topk_indices_deepgemm(; symbols: _compute_decode_topk_indices_deepgemm, _compute_prefill_topk_indices, _compute_prefill_topk_indices_deepgemm
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -1036,8 +1036,8 @@ def _compute_decode_topk_indices_deepgemm(
-            not hasattr(ctx.token_to_kv_pool, "has_index_k_with_scale_buffer")
-            or not ctx.token_to_kv_pool.has_index_k_with_scale_buffer()
+            not hasattr(ctx.token_to_kv_pool, "has_index_k_buffer")
+            or not ctx.token_to_kv_pool.has_index_k_buffer()
@@ -1118,14 +1118,12 @@ def _compute_decode_topk_indices_deepgemm(
-        index_k_with_scale_cache = ctx.token_to_kv_pool.get_index_k_with_scale_buffer(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +10/-18
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/layers/attention/backends/base.py`, `python/tokenspeed/runtime/layers/attention/backends/dsa.py`, `python/tokenspeed/runtime/layers/attention/backends/tokenspeed_mla.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #528 - Initial glm 5.2 support on amd

- 链接: https://github.com/lightseekorg/tokenspeed/pull/528
- 状态/时间: merged / 2026-07-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `20e9dad7127a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+6435/-1291，可读 patch 8843 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +108/-320 (428 lines); hunks: -27,28 +27,18; -151,7 +141,7 @@ def _build_prefill_kv_workspace_slots(; symbols: _build_prefill_kv_workspace_slots, _glm_dsa_rope_scaling, _glm_dsa_hadamard_rotate，涉及 `_build_prefill_kv_workspace_slots, _glm_dsa_rope_scaling, _glm_dsa_hadamard_rotate`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +108/-320 (428 lines); hunks: -27,28 +27,18; -151,7 +141,7 @@ def _build_prefill_kv_workspace_slots(; symbols: _build_prefill_kv_workspace_slots, _glm_dsa_rope_scaling, _glm_dsa_hadamard_rotate
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -27,28 +27,18 @@
+from tokenspeed_kernel.ops.attention import (
+    dsa_decode_topk,
+    dsa_plan,
+    dsa_prefill_topk,
+)
-    local_topk_to_global_slots,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +108/-320
- 验证与风险: diff 自带测试面 `test/runtime/test_deepseek_v4_attention_ops.py`, `tokenspeed-kernel/test/ops/test_attention.py`, `tokenspeed-kernel/test/ops/test_attention_dsa.py`, `tokenspeed-kernel/test/ops/test_attention_mla.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #572 - feat(glm-5.2): support hierarchical (host/L2) KV cache for DSA

- 链接: https://github.com/lightseekorg/tokenspeed/pull/572
- 状态/时间: merged / 2026-07-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml`；关联提交 `99d20dd8270d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+412/-151，可读 patch 790 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml` modified +1/-1 (2 lines); hunks: -21,7 +21,7 @@ server:；`python/tokenspeed/runtime/layers/attention/kv_cache/dsa.py` modified +30/-53 (83 lines); hunks: -34,39 +34,32; -75,9 +68,7 @@ def _get_page_size_bytes(self):; symbols: DSATokenToKVPool, __init__, _get_page_size_bytes, get_kv_size_bytes，涉及 `DSATokenToKVPool, __init__, _get_page_size_bytes`；`python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +2/-3 (5 lines); hunks: -35,10 +35,9; symbols: dsa_index_k_row_bytes，涉及 `dsa_index_k_row_bytes`；`python/tokenspeed/runtime/cache/kv_cache_host.py` modified +129/-0 (129 lines); hunks: -34,6 +34,7; -797,3 +798,131 @@ def get_page_buffer_meta(self, indices):; symbols: get_page_buffer_meta, DSATokenToKVPoolHost, __init__, get_size_per_token，涉及 `get_page_buffer_meta, DSATokenToKVPoolHost, __init__`。
- 代码 diff 细节:
  - `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml` modified +1/-1 (2 lines); hunks: -21,7 +21,7 @@ server:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/dsa.py` modified +30/-53 (83 lines); hunks: -34,39 +34,32; -75,9 +68,7 @@ def _get_page_size_bytes(self):; symbols: DSATokenToKVPool, __init__, _get_page_size_bytes, get_kv_size_bytes
  - `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +2/-3 (5 lines); hunks: -35,10 +35,9; symbols: dsa_index_k_row_bytes
  - `python/tokenspeed/runtime/cache/kv_cache_host.py` modified +129/-0 (129 lines); hunks: -34,6 +34,7; -797,3 +798,131 @@ def get_page_buffer_meta(self, indices):; symbols: get_page_buffer_meta, DSATokenToKVPoolHost, __init__, get_size_per_token
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kvcacheio_transfer.cu` modified +62/-49 (111 lines); hunks: -108,14 +108,15 @@ inline void copy_token_span(; -203,7 +204,7 @@ __device__ __forceinline__ T* get_global_offset_ph(
- 关键代码摘录:

```diff
diff -- test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml
@@ -21,7 +21,7 @@ server:
-    --gpu-memory-utilization 0.9
+    --gpu-memory-utilization 0.95
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/dsa.py
@@ -34,39 +34,32 @@
-    # KVStore currently transfers only the base MLA KV rows. DSA also needs
-    # sparse/indexer cache rows to stay coherent with the reused KV pages.
-    supports_hierarchical_kv_cache = False
-        self.index_k_row_bytes = dsa_index_k_row_bytes(
-            self.index_head_dim,
-        )
diff -- python/tokenspeed/runtime/layers/attention/configs/dsa.py
@@ -35,10 +35,9 @@
-    if index_head_dim % _INDEX_K_FP8_GROUP_SIZE != 0:
+    if index_head_dim <= 0 or index_head_dim % _INDEX_K_FP8_GROUP_SIZE != 0:
-            "DSA index_head_dim must be divisible by "
-            f"{_INDEX_K_FP8_GROUP_SIZE}, got {index_head_dim}"
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml` modified +1/-1
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/dsa.py` modified +30/-53; `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +2/-3; `python/tokenspeed/runtime/cache/kv_cache_host.py` modified +129/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kvcacheio_transfer.cu` modified +62/-49; `python/tokenspeed/runtime/cache/executor/memory_executor.py` modified +26/-27; `python/tokenspeed/cli/serve_smg.py` modified +13/-18
- 验证与风险: diff 自带测试面 `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml`, `test/runtime/cache/test_dsa_kvstore_host.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #532 - test: glm-5.2 agentic bench

- 链接: https://github.com/lightseekorg/tokenspeed/pull/532
- 状态/时间: merged / 2026-07-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/glm5.2/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/glm5.2/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_tp4.sh`, `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_ep8.sh` 等 12 个文件；关联提交 `1f42267db0e4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 41 个文件，+617/-3，可读 patch 653 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +26/-0 (26 lines); hunks: -0,0 +1,26；`test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +26/-0 (26 lines); hunks: -0,0 +1,26；`test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_ep8.sh` added +26/-0 (26 lines); hunks: -0,0 +1,26；`test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_tp8.sh` added +26/-0 (26 lines); hunks: -0,0 +1,26。
- 代码 diff 细节:
  - `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +26/-0 (26 lines); hunks: -0,0 +1,26
  - `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +26/-0 (26 lines); hunks: -0,0 +1,26
  - `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_ep8.sh` added +26/-0 (26 lines); hunks: -0,0 +1,26
  - `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_tp8.sh` added +26/-0 (26 lines); hunks: -0,0 +1,26
  - `test/agentic_benchmark/glm5.2/trtllm/configs/attn_tp4_moe_ep4.yaml` added +13/-0 (13 lines); hunks: -0,0 +1,13
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_ep4.sh
@@ -0,0 +1,26 @@
+#!/usr/bin/bash
+set -euo pipefail
+exec ts serve \
+    --model nvidia/GLM-5.2-NVFP4 \
+    --attn-tp-size 4 \
+    --ep-size 4 \
diff -- test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_tp4.sh
@@ -0,0 +1,26 @@
+#!/usr/bin/bash
+set -euo pipefail
+exec ts serve \
+    --model nvidia/GLM-5.2-NVFP4 \
+    --attn-tp-size 4 \
+    --moe-tp-size 4 \
diff -- test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_ep8.sh
@@ -0,0 +1,26 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +26/-0; `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +26/-0; `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_ep8.sh` added +26/-0; `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp8_moe_tp8.sh` added +26/-0; `test/agentic_benchmark/glm5.2/trtllm/configs/attn_tp4_moe_ep4.yaml` added +13/-0; `test/agentic_benchmark/glm5.2/trtllm/configs/attn_tp4_moe_tp4.yaml` added +13/-0
- 验证与风险: diff 自带测试面 `test/agentic_benchmark/glm5.2/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/glm5.2/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/glm5.2/tokenspeed/configs/attn_tp4_moe_tp4.sh`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #581 - test: fix glm-5.2 agentic bench

- 链接: https://github.com/lightseekorg/tokenspeed/pull/581
- 状态/时间: merged / 2026-07-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/glm5.2/trtllm/agentic_bench.sh`；关联提交 `676f19eb57a6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-5，可读 patch 44 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/glm5.2/trtllm/agentic_bench.sh` modified +5/-5 (10 lines); hunks: -1,6 +1,6; -13,7 +13,7 @@ pip install "evalscope[perf] @ git+https://github.com/modelsco...。
- 代码 diff 细节:
  - `test/agentic_benchmark/glm5.2/trtllm/agentic_bench.sh` modified +5/-5 (10 lines); hunks: -1,6 +1,6; -13,7 +13,7 @@ pip install "evalscope[perf] @ git+https://github.com/modelsco...
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/glm5.2/trtllm/agentic_bench.sh
@@ -1,6 +1,6 @@
-# Tested on TensorRT-LLM commit: 70c5e43
+# Tested on TensorRT-LLM commit: 281acfd
@@ -13,7 +13,7 @@ pip install "evalscope[perf] @ git+https://github.com/modelscope/evalscope.git@$
-    --model zai-org/GLM-5.1 \
+    --model zai-org/GLM-5.2 \
@@ -37,7 +37,7 @@ SERVER_LOG=
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/glm5.2/trtllm/agentic_bench.sh` modified +5/-5
- 验证与风险: diff 自带测试面 `test/agentic_benchmark/glm5.2/trtllm/agentic_bench.sh`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #586 - perf(glm-5.2): drop full-topk path and hadamard transform, use flashinfer LayerNorm for DSA decode path

- 链接: https://github.com/lightseekorg/tokenspeed/pull/586
- 状态/时间: merged / 2026-07-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `4241bb9ba291`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+303/-1027，可读 patch 1576 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +42/-464 (506 lines); hunks: -32,10 +32,6; -44,7 +40,7; symbols: GlmDsaDecodeWindow, _glm_dsa_is_decode_token_mode, _glm_dsa_is_pure_decode_token_mode, _glm_dsa_skip_indexer_topk，涉及 `GlmDsaDecodeWindow, _glm_dsa_is_decode_token_mode, _glm_dsa_is_pure_decode_token_mode`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +42/-464 (506 lines); hunks: -32,10 +32,6; -44,7 +40,7; symbols: GlmDsaDecodeWindow, _glm_dsa_is_decode_token_mode, _glm_dsa_is_pure_decode_token_mode, _glm_dsa_skip_indexer_topk
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -32,10 +32,6 @@
-from tokenspeed_kernel.ops.attention.triton.dsa_sparse_layout import (
-    full_context_topk_to_global_slots,
-)
-from tokenspeed_kernel.ops.transform import hadamard_transform
@@ -44,7 +40,7 @@
-from tokenspeed.runtime.layers.layernorm import FusedRMSNorm, RMSNorm
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +42/-464
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_attention_dsa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #590 - chore(glm-5.2): cleanup bf16 index_k cache for DSA

- 链接: https://github.com/lightseekorg/tokenspeed/pull/590
- 状态/时间: merged / 2026-07-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `7b50e13f605f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+52/-762，可读 patch 1167 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +4/-28 (32 lines); hunks: -648,18 +648,8 @@ def _compute_decode_topk_indices_portable(; -687,7 +677,6 @@ def _compute_decode_topk_indices_portable(; symbols: _compute_decode_topk_indices_portable, _compute_prefill_topk_indices_portable，涉及 `_compute_decode_topk_indices_portable, _compute_prefill_topk_indices_portable`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +4/-28 (32 lines); hunks: -648,18 +648,8 @@ def _compute_decode_topk_indices_portable(; -687,7 +677,6 @@ def _compute_decode_topk_indices_portable(; symbols: _compute_decode_topk_indices_portable, _compute_prefill_topk_indices_portable
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -648,18 +648,8 @@ def _compute_decode_topk_indices_portable(
-        index_k_cache = (
-            ctx.token_to_kv_pool.get_index_k_buffer(self.attn_mqa.layer_id)
-            if hasattr(ctx.token_to_kv_pool, "get_index_k_buffer")
-            else None
-        )
-        index_k_with_scale_cache = (
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +4/-28
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_attention_dsa.py`, `tokenspeed-kernel/test/test_kernel_api_selection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #599 - perf(glm-5.2): remove per-token expansion of seq_lens and block_table for DSA decode path

- 链接: https://github.com/lightseekorg/tokenspeed/pull/599
- 状态/时间: merged / 2026-07-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `c8a92feb697b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+294/-306，可读 patch 1171 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +17/-99 (116 lines); hunks: -29,7 +29,6; -496,38 +495,6 @@ def _retire_decode_workspace(self, buffer: torch.Tensor) ->...; symbols: _retire_decode_workspace, _expand_decode_seq_lens_per_token, _check_decode_q_len_per_req, _compute_decode_topk_indices，涉及 `_retire_decode_workspace, _expand_decode_seq_lens_per_token, _check_decode_q_len_per_req`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +17/-99 (116 lines); hunks: -29,7 +29,6; -496,38 +495,6 @@ def _retire_decode_workspace(self, buffer: torch.Tensor) ->...; symbols: _retire_decode_workspace, _expand_decode_seq_lens_per_token, _check_decode_q_len_per_req, _compute_decode_topk_indices
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -29,7 +29,6 @@
-    dsa_plan,
@@ -496,38 +495,6 @@ def _retire_decode_workspace(self, buffer: torch.Tensor) -> None:
-    @staticmethod
-    def _expand_decode_seq_lens_per_token(
-        seq_lens: torch.Tensor,
-        q_len_per_req: int,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +17/-99
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_attention_dsa.py`, `tokenspeed-kernel/test/ops/test_dsa_topk.py`, `tokenspeed-kernel/test/test_kernel_api_selection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #835 - fix(glm5.2): dsa with bf16 kv cache on amd

- 链接: https://github.com/lightseekorg/tokenspeed/pull/835
- 状态/时间: merged / 2026-07-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `246fd901aeaf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +1/-1 (2 lines); hunks: -988,7 +988,7 @@ def forward_absorb_attn_v_proj(; symbols: forward_absorb_attn_v_proj，涉及 `forward_absorb_attn_v_proj`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +1/-1 (2 lines); hunks: -988,7 +988,7 @@ def forward_absorb_attn_v_proj(; symbols: forward_absorb_attn_v_proj
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -988,7 +988,7 @@ def forward_absorb_attn_v_proj(
-            K[..., : self.kv_lora_rank],
+            K[..., : self.kv_lora_rank] if K is not None else None,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1240 - perf(glm5): reuse DSA prefill plans across indexer layers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1240
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `327deb8096f5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+185/-45，可读 patch 386 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +74/-43 (117 lines); hunks: -87,6 +87,9 @@ class GlmDsaPrefillTopK:; -603,61 +606,112 @@ def _compute_prefill_topk_indices(; symbols: GlmDsaPrefillTopK, _compute_prefill_topk_indices, _compute_prefill_topk_indices_portable，涉及 `GlmDsaPrefillTopK, _compute_prefill_topk_indices, _compute_prefill_topk_indices_portable`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +74/-43 (117 lines); hunks: -87,6 +87,9 @@ class GlmDsaPrefillTopK:; -603,61 +606,112 @@ def _compute_prefill_topk_indices(; symbols: GlmDsaPrefillTopK, _compute_prefill_topk_indices, _compute_prefill_topk_indices_portable
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -87,6 +87,9 @@ class GlmDsaPrefillTopK:
+    row_starts: torch.Tensor
+    row_ends: torch.Tensor
+    candidate_lens_cpu: torch.Tensor
@@ -603,61 +606,112 @@ def _compute_prefill_topk_indices(
+        cached = ctx.dsa_prefill_topk
+        if (
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +74/-43
- 验证与风险: diff 自带测试面 `test/runtime/test_page_table_conversion.py`, `tokenspeed-kernel/test/test_kernel_api_selection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1259 - feat(glm-5.3-flash): add day-0 serving support

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1259
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/glm53_flash_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_glm53_flash.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py`, `python/tokenspeed/runtime/models/glm5.py`, `python/tokenspeed/runtime/models/glm53_flash.py` 等 13 个文件；关联提交 `268f06b30e40`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 120 个文件，+18860/-814，可读 patch 22699 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm53_flash.py` added +1933/-0 (1933 lines); hunks: -0,0 +1,1933; symbols: Glm53FlashVisionPatchEmbed, __init__, forward, Glm53FlashVisionRotaryEmbedding，涉及 `Glm53FlashVisionPatchEmbed, __init__, forward`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: Glm53FlashPoolOptions, tail_width, workspace_bytes, _require_non_negative_int，涉及 `Glm53FlashPoolOptions, tail_width, workspace_bytes`；`test/runtime/models/test_glm53_flash_models.py` added +426/-0 (426 lines); hunks: -0,0 +1,426; symbols: _FakeBackbone, __init__, get_input_embeddings, _FakeLanguageModel，涉及 `_FakeBackbone, __init__, get_input_embeddings`；`python/tokenspeed/runtime/configs/glm53_flash_config.py` added +386/-0 (386 lines); hunks: -0,0 +1,386; symbols: Glm53FlashVisionConfig, __init__, Glm53FlashTextConfig, is_kda_layer，涉及 `Glm53FlashVisionConfig, __init__, Glm53FlashTextConfig`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm53_flash.py` added +1933/-0 (1933 lines); hunks: -0,0 +1,1933; symbols: Glm53FlashVisionPatchEmbed, __init__, forward, Glm53FlashVisionRotaryEmbedding
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: Glm53FlashPoolOptions, tail_width, workspace_bytes, _require_non_negative_int
  - `test/runtime/models/test_glm53_flash_models.py` added +426/-0 (426 lines); hunks: -0,0 +1,426; symbols: _FakeBackbone, __init__, get_input_embeddings, _FakeLanguageModel
  - `python/tokenspeed/runtime/configs/glm53_flash_config.py` added +386/-0 (386 lines); hunks: -0,0 +1,386; symbols: Glm53FlashVisionConfig, __init__, Glm53FlashTextConfig, is_kda_layer
  - `python/tokenspeed/runtime/models/glm53_flash_nextn.py` added +336/-0 (336 lines); hunks: -0,0 +1,336; symbols: Glm53FlashModelNextN, __init__, forward, Glm53FlashForConditionalGenerationNextN
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -0,0 +1,1933 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py
@@ -0,0 +1,457 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_glm53_flash_models.py
@@ -0,0 +1,426 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm53_flash.py` added +1933/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` added +457/-0; `python/tokenspeed/runtime/configs/glm53_flash_config.py` added +386/-0; `python/tokenspeed/runtime/models/glm53_flash_nextn.py` added +336/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_glm53_flash.py` added +213/-0; `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` renamed +6/-61
  - tests: `test/runtime/models/test_glm53_flash_models.py` added +426/-0
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26-amd.yaml`, `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml`, `test/ci/eval/gpt-oss-120b-mxfp4-evalscope-gpqa-diamond.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1429 - perf(amd): Optimize GLM-5.3-Flash KPool decode and tail handling

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1429
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash.py`, `test/runtime/models/test_glm53_flash_models.py`；关联提交 `ae43c5bc5fa5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+463/-24，可读 patch 667 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_glm53_flash_models.py` modified +121/-0 (121 lines); hunks: -4,6 +4,7; -13,6 +14,8; symbols: _tiny_config, test_kpool_decode_forwards_configured_context_bound, fake_kpool_decode_topk, test_glm53_flash_decode_topk_skips_only_overwritten_workspace_fills，涉及 `_tiny_config, test_kpool_decode_forwards_configured_context_bound, fake_kpool_decode_topk`；`python/tokenspeed/runtime/models/glm53_flash.py` modified +3/-0 (3 lines); hunks: -1178,15 +1178,18 @@ def _compute_decode_topk_indices_portable(; symbols: _compute_decode_topk_indices_portable，涉及 `_compute_decode_topk_indices_portable`。
- 代码 diff 细节:
  - `test/runtime/models/test_glm53_flash_models.py` modified +121/-0 (121 lines); hunks: -4,6 +4,7; -13,6 +14,8; symbols: _tiny_config, test_kpool_decode_forwards_configured_context_bound, fake_kpool_decode_topk, test_glm53_flash_decode_topk_skips_only_overwritten_workspace_fills
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +3/-0 (3 lines); hunks: -1178,15 +1178,18 @@ def _compute_decode_topk_indices_portable(; symbols: _compute_decode_topk_indices_portable
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_glm53_flash_models.py
@@ -4,6 +4,7 @@
+import pytest
@@ -13,6 +14,8 @@
+from tokenspeed.runtime.layers.attention import kpool as kpool_runtime
+from tokenspeed.runtime.layers.attention.kpool import KPoolRuntime
@@ -22,6 +25,7 @@
+    Glm53FlashIndexerOutput,
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -1178,15 +1178,18 @@ def _compute_decode_topk_indices_portable(
+        writes_full_workspace = decode_start == 0 and num_decode_tokens == num_tokens
+            fill_value=None if writes_full_workspace else -1,
+            fill=not writes_full_workspace,
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_glm53_flash_models.py` modified +121/-0
  - runtime: `python/tokenspeed/runtime/models/glm53_flash.py` modified +3/-0
- 验证与风险: diff 自带测试面 `test/runtime/models/test_glm53_flash_models.py`, `tokenspeed-kernel/test/ops/test_kpool_cache.py`, `tokenspeed-kernel/test/ops/test_kpool_select.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1581 - Update SMG pins with GLM-5.3 Flash grammar compatibility

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1581
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml`；关联提交 `b7f46ff23f39`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+4/-3，可读 patch 21 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml` modified +1/-0 (1 lines); hunks: -31,6 +31,7 @@ server:；`python/pyproject.toml` modified +3/-3 (6 lines); hunks: -72,9 +72,9 @@ dependencies = [。
- 代码 diff 细节:
  - `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml` modified +1/-0 (1 lines); hunks: -31,6 +31,7 @@ server:
  - `python/pyproject.toml` modified +3/-3 (6 lines); hunks: -72,9 +72,9 @@ dependencies = [
- 关键代码摘录:

```diff
diff -- test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml
@@ -31,6 +31,7 @@ server:
+    --grammar-backend xgrammar
diff -- python/pyproject.toml
@@ -72,9 +72,9 @@ dependencies = [
-    "tokenspeed-smg==1.10.1.post20260913",
-    "tokenspeed-smg-grpc-proto==0.4.18.post20260913",
-    "tokenspeed-smg-grpc-servicer==0.9.1.post20260913",
+    "tokenspeed-smg==1.10.1.post20260915",
+    "tokenspeed-smg-grpc-proto==0.4.18.post20260915",
+    "tokenspeed-smg-grpc-servicer==0.9.1.post20260915",
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml` modified +1/-0
  - runtime: `python/pyproject.toml` modified +3/-3
- 验证与风险: diff 自带测试面 `test/ci/eval/glm-5.3-flash-fp8-mtp-evalscope-aime26.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1721 - ci(amd-kernel): Add GLM 5.3 Flash DSA Kernel Benchmarks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1721
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/kda.json`；关联提交 `297e1540e060`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+1879/-4，可读 patch 1949 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json` added +530/-0 (530 lines); hunks: -0,0 +1,530；`tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/kda.json` renamed +0/-0 (0 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json` added +530/-0 (530 lines); hunks: -0,0 +1,530
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/kda.json` renamed +0/-0 (0 lines)
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json
@@ -0,0 +1,530 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "glm53_flash_tp4",
+    "dtype": "bfloat16",
+    "kv_cache_dtype": "bfloat16",
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json` added +530/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/kda.json` renamed +0/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_ci.py`, `tokenspeed-kernel/test/test_benchmark_dsa_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1723 - ci(amd-kernel): Add GLM 5.3 Flash MoE Kernel Benchmarks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1723
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json`；关联提交 `a657e4770cb6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+1072/-1，可读 patch 1097 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json` added +283/-0 (283 lines); hunks: -0,0 +1,283。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json` added +283/-0 (283 lines); hunks: -0,0 +1,283
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json
@@ -0,0 +1,283 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "glm53_flash_tp4",
+    "num_experts": 288,
+    "topk": 8,
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json` added +283/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_moe_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1840 - fix(glm5): pass explicit batch invariance to DSA top-k

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1840
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `3dc3ca120384`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 16 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +2/-0 (2 lines); hunks: -627,6 +627,7 @@ def _compute_decode_topk_indices_portable(; -807,6 +808,7 @@ def _compute_prefill_topk_indices_portable(; symbols: _compute_decode_topk_indices_portable, _compute_prefill_topk_indices_portable，涉及 `_compute_decode_topk_indices_portable, _compute_prefill_topk_indices_portable`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +2/-0 (2 lines); hunks: -627,6 +627,7 @@ def _compute_decode_topk_indices_portable(; -807,6 +808,7 @@ def _compute_prefill_topk_indices_portable(; symbols: _compute_decode_topk_indices_portable, _compute_prefill_topk_indices_portable
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -627,6 +627,7 @@ def _compute_decode_topk_indices_portable(
+                batch_invariant=False,
@@ -807,6 +808,7 @@ def _compute_prefill_topk_indices_portable(
+                batch_invariant=False,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1942 - ci: make glm-5.2 nvfp4 aime26 eval manual only

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1942
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml`；关联提交 `80660378e929`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+0/-1，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml` modified +0/-1 (1 lines); hunks: -3,7 +3,6 @@ name: eval-glm-5.2-nvfp4-mtp-aime26。
- 代码 diff 细节:
  - `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml` modified +0/-1 (1 lines); hunks: -3,7 +3,6 @@ name: eval-glm-5.2-nvfp4-mtp-aime26
- 关键代码摘录:

```diff
diff -- test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml
@@ -3,7 +3,6 @@ name: eval-glm-5.2-nvfp4-mtp-aime26
-  - per-commit
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml` modified +0/-1
- 验证与风险: diff 自带测试面 `test/ci/eval/glm-5.2-nvfp4-mtp-evalscope-aime26.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2774 - fix(glm53): honor checkpoint MTP index sharing

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2774
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/glm53_flash_config.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/models/glm53_flash_nextn.py`, `test/runtime/models/test_glm53_flash_models.py`, `test/runtime/test_glm53_flash_config.py`；关联提交 `37e1b1f873c8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+124/-1，可读 patch 189 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_glm53_flash_models.py` modified +108/-0 (108 lines); hunks: -14,8 +14,14; -447,6 +453,108 @@ def test_text_and_nextn_model_hierarchies(monkeypatch) ->...; symbols: test_text_and_nextn_model_hierarchies, test_nextn_reuses_first_draft_selection_only_when_configured, select_topk, sparse_attention，涉及 `test_text_and_nextn_model_hierarchies, test_nextn_reuses_first_draft_selection_only_when_configured, select_topk`；`python/tokenspeed/runtime/models/glm53_flash.py` modified +3/-0 (3 lines); hunks: -1276,6 +1276,9 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/tokenspeed/runtime/configs/glm53_flash_config.py` modified +2/-0 (2 lines); hunks: -128,6 +128,7 @@ def __init__(; -242,6 +243,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/tokenspeed/runtime/models/glm53_flash_nextn.py` modified +1/-0 (1 lines); hunks: -151,6 +151,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `test/runtime/models/test_glm53_flash_models.py` modified +108/-0 (108 lines); hunks: -14,8 +14,14; -447,6 +453,108 @@ def test_text_and_nextn_model_hierarchies(monkeypatch) ->...; symbols: test_text_and_nextn_model_hierarchies, test_nextn_reuses_first_draft_selection_only_when_configured, select_topk, sparse_attention
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +3/-0 (3 lines); hunks: -1276,6 +1276,9 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/configs/glm53_flash_config.py` modified +2/-0 (2 lines); hunks: -128,6 +128,7 @@ def __init__(; -242,6 +243,7 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/models/glm53_flash_nextn.py` modified +1/-0 (1 lines); hunks: -151,6 +151,7 @@ def __init__(; symbols: __init__
  - `test/runtime/test_glm53_flash_config.py` modified +10/-1 (11 lines); hunks: -94,13 +94,18 @@ def test_top_level_materializes_text_and_vision(self):; -123,6 +128,10 @@ def test_legacy_checkpoint_metadata_loads_canonical_config(...; symbols: test_top_level_materializes_text_and_vision, test_legacy_checkpoint_metadata_loads_canonical_config, test_vision_swiglu_limit_precedence
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_glm53_flash_models.py
@@ -14,8 +14,14 @@
+from tokenspeed.runtime.execution.context import ForwardContext
+from tokenspeed.runtime.execution.drafter.eagle import Eagle
+from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
+from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
+from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
+from tokenspeed.runtime.layers.dense import unquant
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -1276,6 +1276,9 @@ def __init__(
+            if is_nextn and config.index_share_for_mtp_iteration:
+                # Later draft steps reuse the first step's sparse selection.
+                self.self_attn.skip_indexer_topk = True
diff -- python/tokenspeed/runtime/configs/glm53_flash_config.py
@@ -128,6 +128,7 @@ def __init__(
+        index_share_for_mtp_iteration: bool = False,
@@ -242,6 +243,7 @@ def __init__(
+        self.index_share_for_mtp_iteration = index_share_for_mtp_iteration
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_glm53_flash_models.py` modified +108/-0; `test/runtime/test_glm53_flash_config.py` modified +10/-1
  - runtime: `python/tokenspeed/runtime/models/glm53_flash.py` modified +3/-0; `python/tokenspeed/runtime/configs/glm53_flash_config.py` modified +2/-0; `python/tokenspeed/runtime/models/glm53_flash_nextn.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_glm53_flash_models.py`, `test/runtime/test_glm53_flash_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2986 - refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2986
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash.py`；关联提交 `17f57c78a666`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+197/-270，可读 patch 828 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm53_flash.py` modified +18/-62 (80 lines); hunks: -36,7 +36,7; -66,6 +66,7; symbols: Glm53FlashIndexerOutput, Glm53FlashMLP, __init__, forward，涉及 `Glm53FlashIndexerOutput, Glm53FlashMLP, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +18/-62 (80 lines); hunks: -36,7 +36,7; -66,6 +66,7; symbols: Glm53FlashIndexerOutput, Glm53FlashMLP, __init__, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -36,7 +36,7 @@
-from tokenspeed_kernel.ops.activation.triton import rmsnorm_gated_sigmoid, silu_and_mul
+from tokenspeed_kernel.ops.activation.triton import rmsnorm_gated_sigmoid
@@ -66,6 +66,7 @@
+from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
@@ -391,60 +392,6 @@ class Glm53FlashIndexerOutput:
-class Glm53FlashMLP(nn.Module):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm53_flash.py` modified +18/-62
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm53_flash.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2997 - refactor(moe): share one MoE block forward across DSV3, GLM-5.3-Flash and MiniMax-M3

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2997
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash.py`；关联提交 `0158b47b8e80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+381/-185，可读 patch 804 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm53_flash.py` modified +17/-17 (34 lines); hunks: -72,6 +72,7; -85,7 +86,6; symbols: Glm53FlashIndexerOutput, Glm53FlashMoE, __init__，涉及 `Glm53FlashIndexerOutput, Glm53FlashMoE, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +17/-17 (34 lines); hunks: -72,6 +72,7; -85,7 +86,6; symbols: Glm53FlashIndexerOutput, Glm53FlashMoE, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -72,6 +72,7 @@
+from tokenspeed.runtime.layers.moe.block import MoEBlock, MoEBlockFusion
@@ -85,7 +86,6 @@
-    DeepseekV3MoE,
@@ -104,7 +104,6 @@
-from tokenspeed.runtime.utils.cuda_stream import StreamFork
@@ -392,7 +391,7 @@ class Glm53FlashIndexerOutput:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm53_flash.py` modified +17/-17
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm53_flash.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3018 - fix(glm53-flash): dequantize an FP8 indexer wk into the fused projection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3018
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py`, `test/runtime/test_glm53_flash_indexer_wk_loading.py`；关联提交 `4f33edb7e5b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+194/-163，可读 patch 429 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +57/-141 (198 lines); hunks: -1799,6 +1799,57 @@ def pad_fused_qkv_a_proj_weight_for_fp8_blockscale(attn)...; -1856,144 +1907,6 @@ def end_weight_update(self) -> None:; symbols: pad_fused_qkv_a_proj_weight_for_fp8_blockscale, load_fused_indexer_projection, GlmMoeDsaForCausalLM, end_weight_update，涉及 `pad_fused_qkv_a_proj_weight_for_fp8_blockscale, load_fused_indexer_projection, GlmMoeDsaForCausalLM`；`python/tokenspeed/runtime/models/glm53_flash.py` modified +19/-19 (38 lines); hunks: -94,6 +94,7; -1535,6 +1536,7 @@ def load_glm53_flash_text_weights(; symbols: load_glm53_flash_text_weights, Glm53FlashForCausalLM，涉及 `load_glm53_flash_text_weights, Glm53FlashForCausalLM`；`python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +7/-3 (10 lines); hunks: -53,6 +53,7; -311,13 +312,16 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights，涉及 `load_weights`；`test/runtime/test_glm53_flash_indexer_wk_loading.py` added +111/-0 (111 lines); hunks: -0,0 +1,111; symbols: _param, _fused_loader, _Indexer, __init__，涉及 `_param, _fused_loader, _Indexer`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +57/-141 (198 lines); hunks: -1799,6 +1799,57 @@ def pad_fused_qkv_a_proj_weight_for_fp8_blockscale(attn)...; -1856,144 +1907,6 @@ def end_weight_update(self) -> None:; symbols: pad_fused_qkv_a_proj_weight_for_fp8_blockscale, load_fused_indexer_projection, GlmMoeDsaForCausalLM, end_weight_update
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +19/-19 (38 lines); hunks: -94,6 +94,7; -1535,6 +1536,7 @@ def load_glm53_flash_text_weights(; symbols: load_glm53_flash_text_weights, Glm53FlashForCausalLM
  - `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +7/-3 (10 lines); hunks: -53,6 +53,7; -311,13 +312,16 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights
  - `test/runtime/test_glm53_flash_indexer_wk_loading.py` added +111/-0 (111 lines); hunks: -0,0 +1,111; symbols: _param, _fused_loader, _Indexer, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -1799,6 +1799,57 @@ def pad_fused_qkv_a_proj_weight_for_fp8_blockscale(attn) -> None:
+def load_fused_indexer_projection(
+    name: str,
+    loaded_weight: torch.Tensor,
+    *,
+    params_dict: dict[str, torch.Tensor],
+    modules_dict: dict[str, nn.Module],
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -94,6 +94,7 @@
+    load_fused_indexer_projection,
@@ -1535,6 +1536,7 @@ def load_glm53_flash_text_weights(
+    pending_fp8_wk: dict[str, dict[str, torch.Tensor]] = {}
@@ -1579,25 +1581,17 @@ def load_glm53_flash_text_weights(
-            if name.endswith(".weight"):
-                if ".indexer.wk." in name:
diff -- python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py
@@ -53,6 +53,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +57/-141; `python/tokenspeed/runtime/models/glm53_flash.py` modified +19/-19; `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +7/-3
  - tests: `test/runtime/test_glm53_flash_indexer_wk_loading.py` added +111/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_glm53_flash_indexer_wk_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4069 - fix(amd): serve Quark MXFP4 GLM-5.3 checkpoints with block-FP8 layers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4069
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/models/glm53_flash_nextn.py`, `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py`, `test/runtime/models/test_glm53_flash_models.py`；关联提交 `8baef5a601d1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+1006/-60，可读 patch 1681 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_glm53_flash_models.py` modified +61/-0 (61 lines); hunks: -25,6 +25,7; -360,6 +361,28 @@ def test_glm53_flash_vision_loader_routes_checkpoint_weight...; symbols: test_glm53_flash_vision_loader_routes_checkpoint_weights, test_quark_block_fp8_scales_reach_the_text_loader_renamed, test_kda_checkpoint_input_weights_load_into_one_projection, test_nextn_checkpoint_prefix_preserves_bf16_kv_b_projection，涉及 `test_glm53_flash_vision_loader_routes_checkpoint_weights, test_quark_block_fp8_scales_reach_the_text_loader_renamed, test_kda_checkpoint_input_weights_load_into_one_projection`；`python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +11/-0 (11 lines); hunks: -39,6 +39,9; -56,6 +59,9; symbols: GlmMoeDsaModelNextN, forward, _nextn_param, load_weights，涉及 `GlmMoeDsaModelNextN, forward, _nextn_param`；`python/tokenspeed/runtime/models/glm53_flash_nextn.py` modified +9/-0 (9 lines); hunks: -40,6 +40,9; -255,6 +258,12 @@ def checkpoint_weight_name_filter(self, name: str) -> bool:; symbols: checkpoint_weight_name_filter, load_weights, nextn_weights，涉及 `checkpoint_weight_name_filter, load_weights, nextn_weights`；`python/tokenspeed/runtime/models/glm5.py` modified +8/-0 (8 lines); hunks: -84,6 +84,9; -2423,6 +2426,11 @@ def end_weight_update(self) -> None:; symbols: end_weight_update, load_weights，涉及 `end_weight_update, load_weights`。
- 代码 diff 细节:
  - `test/runtime/models/test_glm53_flash_models.py` modified +61/-0 (61 lines); hunks: -25,6 +25,7; -360,6 +361,28 @@ def test_glm53_flash_vision_loader_routes_checkpoint_weight...; symbols: test_glm53_flash_vision_loader_routes_checkpoint_weights, test_quark_block_fp8_scales_reach_the_text_loader_renamed, test_kda_checkpoint_input_weights_load_into_one_projection, test_nextn_checkpoint_prefix_preserves_bf16_kv_b_projection
  - `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +11/-0 (11 lines); hunks: -39,6 +39,9; -56,6 +59,9; symbols: GlmMoeDsaModelNextN, forward, _nextn_param, load_weights
  - `python/tokenspeed/runtime/models/glm53_flash_nextn.py` modified +9/-0 (9 lines); hunks: -40,6 +40,9; -255,6 +258,12 @@ def checkpoint_weight_name_filter(self, name: str) -> bool:; symbols: checkpoint_weight_name_filter, load_weights, nextn_weights
  - `python/tokenspeed/runtime/models/glm5.py` modified +8/-0 (8 lines); hunks: -84,6 +84,9; -2423,6 +2426,11 @@ def end_weight_update(self) -> None:; symbols: end_weight_update, load_weights
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +8/-0 (8 lines); hunks: -76,6 +76,9; -1841,6 +1844,11 @@ def post_load_weights(self) -> None:; symbols: post_load_weights, load_weights
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_glm53_flash_models.py
@@ -25,6 +25,7 @@
+from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
@@ -360,6 +361,28 @@ def test_glm53_flash_vision_loader_routes_checkpoint_weights(monkeypatch) -> Non
+def test_quark_block_fp8_scales_reach_the_text_loader_renamed(monkeypatch) -> None:
+    """Quark stores block-FP8 scales as ``weight_scale``; the text loader
+    reads ``weight_scale_inv``."""
+    o_proj = "model.language_model.layers.3.self_attn.o_proj"
diff -- python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py
@@ -39,6 +39,9 @@
+from tokenspeed.runtime.layers.quantization.mxfp4 import (
+    preprocess_mxfp4_checkpoint_weights,
+)
@@ -56,6 +59,9 @@
+    # Quark MXFP4 checkpoints list the draft layer's block-FP8 attention
+    # modules by checkpoint name (``model.layers.78.self_attn.*``).
diff -- python/tokenspeed/runtime/models/glm53_flash_nextn.py
@@ -40,6 +40,9 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_glm53_flash_models.py` modified +61/-0
  - runtime: `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +11/-0; `python/tokenspeed/runtime/models/glm53_flash_nextn.py` modified +9/-0; `python/tokenspeed/runtime/models/glm5.py` modified +8/-0; `python/tokenspeed/runtime/models/glm53_flash.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_glm53_flash_models.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4123 - ci(amd-kernel): add GLM-5.3 gfx950 benchmarks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4123
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/moe.json`；关联提交 `b2a18c76279b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+961/-42，可读 patch 1244 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json` added +148/-0 (148 lines); hunks: -0,0 +1,148；`tokenspeed-kernel/benchmarks/amd/gfx950/glm53/moe.json` added +145/-0 (145 lines); hunks: -0,0 +1,145；`tokenspeed-kernel/benchmarks/amd/gfx950/glm53/gemm.json` added +81/-0 (81 lines); hunks: -0,0 +1,81；`tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md` added +55/-0 (55 lines); hunks: -0,0 +1,55。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json` added +148/-0 (148 lines); hunks: -0,0 +1,148
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/moe.json` added +145/-0 (145 lines); hunks: -0,0 +1,145
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/gemm.json` added +81/-0 (81 lines); hunks: -0,0 +1,81
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md` added +55/-0 (55 lines); hunks: -0,0 +1,55
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json
@@ -0,0 +1,148 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "glm53_tp4",
+    "dtype": "bfloat16",
+    "kv_cache_dtype": "float8_e4m3fn",
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm53/moe.json
@@ -0,0 +1,145 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "num_experts": 256,
+    "num_local_experts": 256,
+    "topk": 8,
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm53/gemm.json
@@ -0,0 +1,81 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json` added +148/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/moe.json` added +145/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/gemm.json` added +81/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md` added +55/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/moe.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/gemm.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4154 - ci: gate the AMD Quark GLM-5.3 checkpoints on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4154
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml`, `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml`；关联提交 `6da51ecedbb5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+72/-10，可读 patch 126 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml` added +60/-0 (60 lines); hunks: -0,0 +1,60；`test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml` renamed +9/-8 (17 lines); hunks: -1,5 +1,5; -20,14 +20,15 @@ install:。
- 代码 diff 细节:
  - `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml` added +60/-0 (60 lines); hunks: -0,0 +1,60
  - `test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml` renamed +9/-8 (17 lines); hunks: -1,5 +1,5; -20,14 +20,15 @@ install:
- 关键代码摘录:

```diff
diff -- test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml
@@ -0,0 +1,60 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-glm-5.3-mxfp4-mtp-gsm8k-amd
+type: eval
+workflow_stage: model-test
+# Not on pull requests: a run holds a 4-GPU MI35x runner for about 12 minutes.
+triggers:
diff -- test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml
@@ -1,5 +1,5 @@
-name: eval-glm-5.3-flash-fp8-mtp-aime26-amd
+name: eval-glm-5.3-flash-mxfp4-mtp-aime26-amd
@@ -20,14 +20,15 @@ install:
-    --model zai-org/GLM-5.3-Flash
-    --served-model-name glm-5.3-flash-fp8-mtp
+    --model amd/GLM-5.3-Flash-Quark-MXFP4
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml` added +60/-0; `test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml` renamed +9/-8
- 验证与风险: 选中的变更文件包含测试 `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml`, `test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4094 - perf(gfx950): faster GLM-5.3 DSA decode attention and MLA prologue

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4094
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `test/runtime/models/test_glm53_flash_models.py`, `test/runtime/test_glm5_decode_prologue.py`；关联提交 `eb83435e622c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+2567/-170，可读 patch 3416 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +121/-9 (130 lines); hunks: -37,12 +37,17; -193,6 +198,9 @@ class GlmDsaPrefillTopK:; symbols: GlmDsaPrefillTopK, _compute_prefill_topk_indices_portable, _index_launch_prologue, _absorbing_decode_prologue，涉及 `GlmDsaPrefillTopK, _compute_prefill_topk_indices_portable, _index_launch_prologue`；`python/tokenspeed/runtime/models/glm53_flash.py` modified +5/-0 (5 lines); hunks: -37,6 +37,7; -1191,6 +1192,10 @@ def _compute_prefill_topk_indices(; symbols: _compute_prefill_topk_indices，涉及 `_compute_prefill_topk_indices`；`test/runtime/models/test_glm53_flash_models.py` modified +3/-0 (3 lines); hunks: -678,6 +678,9 @@ def test_nextn_keeps_flat_kv_prefill_slots_when_compacting_t...; symbols: test_nextn_keeps_flat_kv_prefill_slots_when_compacting_topk，涉及 `test_nextn_keeps_flat_kv_prefill_slots_when_compacting_topk`；`test/runtime/test_glm5_decode_prologue.py` added +165/-0 (165 lines); hunks: -0,0 +1,165; symbols: _attention, _ctx, _rows, test_one_launch_decode_prologue_matches_absorption_then_prologue，涉及 `_attention, _ctx, _rows`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +121/-9 (130 lines); hunks: -37,12 +37,17; -193,6 +198,9 @@ class GlmDsaPrefillTopK:; symbols: GlmDsaPrefillTopK, _compute_prefill_topk_indices_portable, _index_launch_prologue, _absorbing_decode_prologue
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +5/-0 (5 lines); hunks: -37,6 +37,7; -1191,6 +1192,10 @@ def _compute_prefill_topk_indices(; symbols: _compute_prefill_topk_indices
  - `test/runtime/models/test_glm53_flash_models.py` modified +3/-0 (3 lines); hunks: -678,6 +678,9 @@ def test_nextn_keeps_flat_kv_prefill_slots_when_compacting_t...; symbols: test_nextn_keeps_flat_kv_prefill_slots_when_compacting_topk
  - `test/runtime/test_glm5_decode_prologue.py` added +165/-0 (165 lines); hunks: -0,0 +1,165; symbols: _attention, _ctx, _rows, test_one_launch_decode_prologue_matches_absorption_then_prologue
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -37,12 +37,17 @@
-from tokenspeed_kernel.ops.attention.dsv41.triton import mla_query_absorb_folds
+from tokenspeed_kernel.ops.attention.dsv41.triton import (
+    mla_absorb_prologue_folds,
+    mla_absorb_rope_set_kv_buffer,
+    mla_query_absorb_folds,
+)
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -37,6 +37,7 @@
+from tokenspeed_kernel.ops.attention.dsa.triton import workspace_topk_to_global_slots
@@ -1191,6 +1192,10 @@ def _compute_prefill_topk_indices(
+            topk_slots=workspace_topk_to_global_slots(
+                workspace_indices=selected.workspace_indices,
+                kv_workspace_slots=selected.kv_workspace_slots,
+            ),
diff -- test/runtime/models/test_glm53_flash_models.py
@@ -678,6 +678,9 @@ def test_nextn_keeps_flat_kv_prefill_slots_when_compacting_topk() -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +121/-9; `python/tokenspeed/runtime/models/glm53_flash.py` modified +5/-0
  - tests: `test/runtime/models/test_glm53_flash_models.py` modified +3/-0; `test/runtime/test_glm5_decode_prologue.py` added +165/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_glm53_flash_models.py`, `test/runtime/test_glm5_decode_prologue.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4241 - perf(gfx950): producer-quantized FP8 rows for GLM-5.3's block-FP8 projections

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4241
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `408d4a9eb282`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+986/-26，可读 patch 1452 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +126/-12 (138 lines); hunks: -49,6 +49,7; -83,6 +84,11; symbols: forward, forward_dsa_core，涉及 `forward, forward_dsa_core`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +126/-12 (138 lines); hunks: -49,6 +49,7; -83,6 +84,11; symbols: forward, forward_dsa_core
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -49,6 +49,7 @@
+from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into
@@ -83,6 +84,11 @@
+from tokenspeed.runtime.layers.dense.fp8 import (
+    GroupFp8Rows,
+    apply_on_rows,
+    takes_group_fp8_rows,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +126/-12
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4255 - feat(glm5): padded prefill replay graphs for GLM-MoE-DSA

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4255
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `2c665a674e9f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+264/-17，可读 patch 385 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +50/-10 (60 lines); hunks: -2359,7 +2359,6 @@ def input_takes_group_fp8_rows(self, rows: int) -> bool:; -2369,18 +2368,21 @@ def forward(; symbols: input_takes_group_fp8_rows, forward，涉及 `input_takes_group_fp8_rows, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +50/-10 (60 lines); hunks: -2359,7 +2359,6 @@ def input_takes_group_fp8_rows(self, rows: int) -> bool:; -2369,18 +2368,21 @@ def forward(; symbols: input_takes_group_fp8_rows, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -2359,7 +2359,6 @@ def input_takes_group_fp8_rows(self, rows: int) -> bool:
-    @break_point
@@ -2369,18 +2368,21 @@ def forward(
-        """GLM-5 DSA attention, one COARSE breakable-graph break point.
+        """GLM-5 DSA attention with a NARROW prefill-graph break.
-        Like DeepSeek V4.1 it does cache-group writes, a data-dependent indexer
-        -> top-k stage and the FlashMLA sparse kernel (plus pre-attn
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +50/-10
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4245 - perf(gfx950): faster GLM-5.3 DSA indexer decode and prefill

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4245
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`, `test/runtime/test_glm5_decode_prologue.py`；关联提交 `1047630abb6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+3576/-236，可读 patch 4707 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm5.py` modified +184/-22 (206 lines); hunks: -29,6 +29,7; -48,12 +49,15; symbols: _prefill_query_requests, scorers_take_quantized_index_queries, GlmDsaIndexerOutput, query_rows，涉及 `_prefill_query_requests, scorers_take_quantized_index_queries, GlmDsaIndexerOutput`；`test/runtime/test_glm5_decode_prologue.py` modified +5/-3 (8 lines); hunks: -57,16 +57,18 @@ def _attention(*, absorption_kernel_plan) -> glm5.GlmMoeDsaA...; symbols: _attention，涉及 `_attention`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm5.py` modified +184/-22 (206 lines); hunks: -29,6 +29,7; -48,12 +49,15; symbols: _prefill_query_requests, scorers_take_quantized_index_queries, GlmDsaIndexerOutput, query_rows
  - `test/runtime/test_glm5_decode_prologue.py` modified +5/-3 (8 lines); hunks: -57,16 +57,18 @@ def _attention(*, absorption_kernel_plan) -> glm5.GlmMoeDsaA...; symbols: _attention
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -29,6 +29,7 @@
+    MXFP4_INDEX_QUERY_FORMAT,
@@ -48,12 +49,15 @@
+    Rotary,
+from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
+from tokenspeed_kernel.signature import dense_tensor_format, format_signature
@@ -175,19 +179,57 @@ def _prefill_query_requests(
diff -- test/runtime/test_glm5_decode_prologue.py
@@ -57,16 +57,18 @@ def _attention(*, absorption_kernel_plan) -> glm5.GlmMoeDsaAttention:
+    # GLM keeps its RoPE (no skip_rope): the layer and its core share one.
+    attention.rotary_emb = get_rope(
+        _ROPE, rotary_dim=_ROPE, max_position=4096, base=10000, is_neox_style=False
+    ).cuda()
-        rotary_emb=get_rope(
-            _ROPE, rotary_dim=_ROPE, max_position=4096, base=10000, is_neox_style=False
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm5.py` modified +184/-22
  - tests: `test/runtime/test_glm5_decode_prologue.py` modified +5/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_glm5_decode_prologue.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4259 - perf(glm5): faster MTP draft step; fix the NextN draft embedding under TP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4259
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py`；关联提交 `07980bc6935a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+688/-41，可读 patch 956 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12 (22 lines); hunks: -70,22 +70,20 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12 (22 lines); hunks: -70,22 +70,20 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py
@@ -70,22 +70,20 @@ def forward(
-        hidden_states = self.embed_tokens(input_ids)
-        hidden_states = torch.where(positions.unsqueeze(-1) == 0, 0, hidden_states)
-            captured_hidden_states = hidden_states
-        hidden_states = self.eh_proj(
-            torch.cat(
-                (
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4349 - perf(glm53-flash): capture more of the prefill forward in the graph

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4349
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash.py`；关联提交 `a78d90a5e452`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+1318/-350，可读 patch 2573 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm53_flash.py` modified +82/-32 (114 lines); hunks: -389,7 +389,7 @@ def embed_media(self, items: list[MultimodalDataItem]) -> to...; -673,8 +673,8 @@ def forward(; symbols: embed_media, Glm53FlashIndexerOutput, forward, _prepare_absorbed_mla_weights，涉及 `embed_media, Glm53FlashIndexerOutput, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +82/-32 (114 lines); hunks: -389,7 +389,7 @@ def embed_media(self, items: list[MultimodalDataItem]) -> to...; -673,8 +673,8 @@ def forward(; symbols: embed_media, Glm53FlashIndexerOutput, forward, _prepare_absorbed_mla_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -389,7 +389,7 @@ def embed_media(self, items: list[MultimodalDataItem]) -> torch.Tensor:
-@dataclass
+@dataclass(frozen=True)
@@ -673,8 +673,8 @@ def forward(
-        if not ctx.forward_mode.is_decode():
-            mixed_qkv = mixed_qkv.contiguous()
+        # The KDA backend reads q, k and v as strided views of the projection
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm53_flash.py` modified +82/-32
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/glm53_flash.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4348 - perf(glm53-flash): fuse the decode mHC boundaries on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4348
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash.py`, `test/runtime/models/test_glm53_flash_models.py`；关联提交 `a292181981f8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+1507/-296，可读 patch 2287 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/glm53_flash.py` modified +212/-46 (258 lines); hunks: -38,7 +38,11; -49,7 +53,13; symbols: forward, Glm53FlashIndexer，涉及 `forward, Glm53FlashIndexer`；`test/runtime/models/test_glm53_flash_models.py` modified +2/-0 (2 lines); hunks: -574,6 +574,8 @@ def sparse_attention(_positions, _q, _latent, _ctx, _slots,...; symbols: sparse_attention，涉及 `sparse_attention`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/glm53_flash.py` modified +212/-46 (258 lines); hunks: -38,7 +38,11; -49,7 +53,13; symbols: forward, Glm53FlashIndexer
  - `test/runtime/models/test_glm53_flash_models.py` modified +2/-0 (2 lines); hunks: -574,6 +574,8 @@ def sparse_attention(_positions, _q, _latent, _ctx, _slots,...; symbols: sparse_attention
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -38,7 +38,11 @@
-from tokenspeed_kernel.ops.residual import mhc_post, mhc_pre
+from tokenspeed_kernel.ops.residual import (
+    mhc_post,
+    mhc_pre,
+    try_mhc_pre_quantize_fp8,
+)
diff -- test/runtime/models/test_glm53_flash_models.py
@@ -574,6 +574,8 @@ def sparse_attention(_positions, _q, _latent, _ctx, _slots, out, **kwargs):
+            hidden_fp8=None,
+            out=None,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/glm53_flash.py` modified +212/-46
  - tests: `test/runtime/models/test_glm53_flash_models.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_glm53_flash_models.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4394 - ci(amd-kernel): Benchmark GLM-5.3 sparse prefill over overlapping selections

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4394
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json`；关联提交 `ffa70194212e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+550/-32，可读 patch 771 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json` modified +98/-7 (105 lines); hunks: -84,35 +84,60; -124,7 +149,7；`tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md` modified +25/-0 (25 lines); hunks: -25,6 +25,31 @@ the corpus's median turn of about 1,600 tokens. Decode contex...；`tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json` modified +10/-5 (15 lines); hunks: -165,7 +165,8; -186,7 +187,8；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +1/-1 (2 lines); hunks: -1582,7 +1582,7 @@ row), and walks the union of their selections in 128-key t...。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json` modified +98/-7 (105 lines); hunks: -84,35 +84,60; -124,7 +149,7
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md` modified +25/-0 (25 lines); hunks: -25,6 +25,31 @@ the corpus's median turn of about 1,600 tokens. Decode contex...
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json` modified +10/-5 (15 lines); hunks: -165,7 +165,8; -186,7 +187,8
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +1/-1 (2 lines); hunks: -1582,7 +1582,7 @@ row), and walks the union of their selections in 128-key t...
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json
@@ -84,35 +84,60 @@
-      "comparison_epoch": 1,
+      "comparison_epoch": 2,
-          "query_tokens_per_sequence": 8192
+          "query_tokens_per_sequence": 8192,
+          "selection": "overlapping"
-        "max_regression_absolute_us": 50.0
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md
@@ -25,6 +25,31 @@ the corpus's median turn of about 1,600 tokens. Decode contexts use the
+## Sparse prefill attention
+The `dsa_prefill` cases follow AgentX's prefill forwards at TP4 and TP8:
+cold 8192-token chunks (a first turn), extends of 2048 and 8192 tokens over a
+cached prefix (almost every turn extends one, and most prefill tokens run in
+full chunks), and appended turns of 64 and 256 tokens (about one forward in
+seven is under 512 tokens). The sparse cores read only the selected keys, so
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json
@@ -165,7 +165,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json` modified +98/-7; `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md` modified +25/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json` modified +10/-5; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/dsa.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4345 - perf(dsa): split GLM-5.3-Flash KPool selection over attention-TP ranks

- 状态/时间: merged / 2026-12-08T02:19:13Z

各 attention-TP rank 原先都在整个索引缓存上重复执行 KPool 选择。大 prefill 拆分行并收集选中的池 ID，decode 将各 rank 带分候选合并。单 rank 与较小 prefill 保持本地选择。应对照复制执行的参考值核验全局选择，并覆盖阈值、并列分数等边界。

`_PREFILL_ROW_SPLIT_MIN_ROWS = 1024` · [改动源码: `python/tokenspeed/runtime/layers/attention/kpool.py`](https://github.com/lightseekorg/tokenspeed/blob/84d05a71a67bb6da43cef39655caddddddf1a7b2/python/tokenspeed/runtime/layers/attention/kpool.py) · [完整补丁 925 行，6 个文件，+757/−23](https://github.com/lightseekorg/tokenspeed/pull/4345/files)

### PR #4588 - perf(gfx950): fuse the router and top-k for GLM-5.3-Flash's 288 experts

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4588
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash.py`；关联提交 `16c0a5fe67af`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+408/-189，可读补丁 918 行。

- `python/tokenspeed/runtime/models/glm53_flash.py` modified +1/-1 (2 lines); hunks: -483,7 +483,7 @@ def __init__(; symbols: __init__

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -483,7 +483,7 @@ def __init__(
-            fusions=(MoEBlockFusion.FINALIZE_ADD_SHARED,),
+            fusions=(MoEBlockFusion.FINALIZE_ADD_SHARED, MoEBlockFusion.ROUTER_TOPK),
```

### PR #4587 - perf(glm53-flash): run the MXFP4 shared expert inside the routed A4W4 launch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4587
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash.py`；关联提交 `a5e52f545947`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+239/-35，可读补丁 444 行。

- `python/tokenspeed/runtime/models/glm53_flash.py` modified +17/-4 (21 lines); hunks: -413,7 +413,12 @@ class Glm53FlashIndexerOutput:; -483,7 +488,11 @@ def __init__(; symbols: Glm53FlashIndexerOutput, Glm53FlashMoE, __init__, _attn_fp8_consumer

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -413,7 +413,12 @@ class Glm53FlashIndexerOutput:
-    """DeepSeek routing with GLM-5.3-Flash's clamped SwiGLU experts."""
+    """DeepSeek routing with GLM-5.3-Flash's clamped SwiGLU experts.
+    An MXFP4 checkpoint's shared expert runs inside the routed experts'
+    launch where the selected kernel takes it (the gfx950 A4W4 MoE); other
+    checkpoints and kernels keep the separate shared expert.
+    """
```

### PR #4611 - fix(runtime): compile GLM-5.3-Flash's serving kernels at startup

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4611
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `5cf7fb42c543`
- 自动提取（不是人工审计）: GitHub files API，46 个文件，+1858/-383，可读补丁 3092 行。

- `python/tokenspeed/runtime/models/glm5.py` modified +16/-1 (17 lines); hunks: -57,6 +57,7; -2338,9 +2339,10 @@ def forward_dsa_sparse_prefill(; symbols: forward_dsa_sparse_prefill

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -57,6 +57,7 @@
+from tokenspeed_kernel.ops.tuning import is_warming_up
@@ -2338,9 +2339,10 @@ def forward_dsa_sparse_prefill(
+        writes_every_row = cache_num_tokens in (None, q.shape[0])
-            if cache_num_tokens in (None, q.shape[0])
+            if writes_every_row
@@ -2352,6 +2354,19 @@ def forward_dsa_sparse_prefill(
```

### PR #4614 - perf(dcp): faster KV-parallel decode for GLM-5.3 on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4614
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`；关联提交 `7da8bb8c0262`
- 自动提取（不是人工审计）: GitHub files API，20 个文件，+996/-116，可读补丁 1675 行。

- `python/tokenspeed/runtime/models/glm5.py` modified +68/-0 (68 lines); hunks: -22,6 +22,7; -30,6 +31,8; symbols: _prefill_query_requests, _dcp_decode_records_bytes, scorers_take_quantized_index_queries, _quantizes_fp8_index_query

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -22,6 +22,7 @@
+import functools
@@ -30,6 +31,8 @@
+    dsa_decode_dcp_records_supported,
+    dsa_decode_dcp_records_workspace_bytes,
@@ -180,6 +183,31 @@ def _prefill_query_requests(
+@functools.cache
```

### PR #5006 - feat(glm53-flash): gfx950 FFN-half decode monokernel with the DSA attention front

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5006
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/glm53_flash_config.py`, `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/models/glm53_flash_monokernel.py`, `test/runtime/distributed/test_glm53_flash_monokernel_memory.py`, `test/runtime/test_glm53_flash_monokernel_seam.py` 等 19 个文件；关联提交 `b4619b82ed5c`
- 自动提取（不是人工审计）: GitHub files API，24 个文件，+6865/-80，可读补丁 7148 行。

- `python/tokenspeed/runtime/models/glm53_flash_monokernel.py` added +484/-0 (484 lines); hunks: -0,0 +1,484; symbols: served_rows, takes_monokernel, monokernel_layer_ids, Glm53FlashMonokernel
- `python/tokenspeed/runtime/models/glm53_flash.py` modified +264/-59 (323 lines); hunks: -37,6 +37,11; -69,6 +74,7; symbols: _prepare_absorbed_mla_weights, ensure_absorbed_mla_weights, _dsa_backend, monokernel_front_tensors
- `python/tokenspeed/runtime/configs/glm53_flash_config.py` modified +4/-0 (4 lines); hunks: -154,6 +154,7 @@ def __init__(; -282,6 +283,9 @@ def __init__(; symbols: __init__
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/dsa.py` added +1232/-0 (1232 lines); hunks: -0,0 +1,1232; symbols: DsaDims, __post_init__, min_tail, ik_width
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm53_flash_ffn_gfx950.py` added +903/-0 (903 lines); hunks: -0,0 +1,903; symbols: _Bank, __init__, _experts, _hc
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/experts.py` added +703/-0 (703 lines); hunks: -0,0 +1,703; symbols: up_blocks, down_blocks, cmb_blocks, regions
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/glm53_flash/monokernel/gluon.py` added +603/-0 (603 lines); hunks: -0,0 +1,603; symbols: _require, _Weights, _pack_dsa, _pack
- `test/runtime/distributed/test_glm53_flash_monokernel_memory.py` added +494/-0 (494 lines); hunks: -0,0 +1,494; symbols: _ordinary_bytes, _pools, _MoELayer, __init__

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash_monokernel.py
@@ -0,0 +1,484 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -37,6 +37,11 @@
+from tokenspeed_kernel.ops.attention.prologue import KVCacheFormat, LatentKVCache
+from tokenspeed_kernel.ops.model.glm53_flash.monokernel import (
+    Glm53FlashDsaCaches,
+    Glm53FlashDsaFront,
+)
@@ -69,6 +74,7 @@
diff -- python/tokenspeed/runtime/configs/glm53_flash_config.py
@@ -154,6 +154,7 @@ def __init__(
```

### PR #5008 - feat(glm53-flash): draft through an FP8 copy of the shared LM head

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5008
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash_nextn.py`, `test/runtime/models/test_glm53_flash_models.py`；关联提交 `06ff128ec677`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+320/-24，可读补丁 496 行。

- `test/runtime/models/test_glm53_flash_models.py` modified +71/-0 (71 lines); hunks: -44,9 +44,12; -63,6 +66,11; symbols: _FakeBackbone, weight_loader, test_nextn_drafts_through_an_fp8_copy_of_the_shared_head, test_glm53_flash_mtp_takes_only_the_draft_head_quantization
- `python/tokenspeed/runtime/models/glm53_flash_nextn.py` modified +16/-0 (16 lines); hunks: -36,6 +36,7; -198,6 +199,21 @@ def set_embed_and_head(; symbols: set_embed_and_head, quantize_lm_head

```diff
diff -- test/runtime/models/test_glm53_flash_models.py
@@ -44,9 +44,12 @@
+from tokenspeed.runtime.layers.dense.fp8_weight_only import Fp8WeightOnlyLMHead
+from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
+from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
@@ -63,6 +66,11 @@
+from tokenspeed.runtime.utils.server_args import (
+    DRAFT_LM_HEAD_QUANTIZATION_ARCHITECTURES,
diff -- python/tokenspeed/runtime/models/glm53_flash_nextn.py
@@ -36,6 +36,7 @@
+from tokenspeed.runtime.layers.dense.fp8_weight_only import Fp8WeightOnlyLMHead
@@ -198,6 +199,21 @@ def set_embed_and_head(
+    def quantize_lm_head(self, quantization: str) -> None:
+        """Project the draft steps through a quantized copy of the shared head.
+        Under ``--speculative-draft-lm-head-quantization fp8_weight_only``,
+        called once after the target shares its head (``set_embed_and_head``):
```

### PR #5090 - feat(glm-5.4): add glm5.4 serving support for blackwell and cdna4

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5090
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/glm-5-4.md`, `python/tokenspeed/runtime/configs/glm_loop_config.py`, `python/tokenspeed/runtime/layers/attention/backends/glm_loop.py`, `python/tokenspeed/runtime/layers/attention/configs/glm_loop.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm_loop.py` 等 30 个文件；关联提交 `5c1a35113224`
- 自动提取（不是人工审计）: GitHub files API，180 个文件，+20276/-1259，可读补丁 26867 行。

- `test/runtime/models/test_glm_loop.py` added +1721/-0 (1721 lines); hunks: -0,0 +1,1721; symbols: _text_config, _one_layer_config, test_model_without_vision, test_loaders_derive_attention_weights
- `python/tokenspeed/runtime/models/glm_loop.py` added +886/-0 (886 lines); hunks: -0,0 +1,886; symbols: _prepare_prefill_all_reduce, window_slots, _loop_window, GlmLoopRotaryEmbedding
- `python/tokenspeed/runtime/models/glm_loop_monokernel.py` added +462/-0 (462 lines); hunks: -0,0 +1,462; symbols: _served, _weights, check, _front_weights
- `python/tokenspeed/runtime/models/glm5.py` modified +55/-32 (87 lines); hunks: -111,6 +111,7; -411,15 +412,19 @@ def __init__(; symbols: __init__, resolve_rotary_emb, set_wk_weights_proj_loaded, GlmDsaSparseAttentionMixin
- `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm_loop.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: GlmLoopRecipe, __init__, group_ids, groups
- `python/tokenspeed/runtime/layers/attention/backends/glm_loop.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: GlmLoopCacheGroupRouter, _sole_leaf, forward_row_shard_prefill_pair, forward_sparse_decode
- `python/tokenspeed/runtime/configs/glm_loop_config.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: GlmLoopConfig, __init__, cache_layer_types
- `python/tokenspeed/runtime/layers/attention/configs/glm_loop.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: GlmLoopDSAConfig, _spec_kwargs, GlmLoopAttentionConfig

```diff
diff -- test/runtime/models/test_glm_loop.py
@@ -0,0 +1,1721 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/glm_loop.py
@@ -0,0 +1,886 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/glm_loop_monokernel.py
@@ -0,0 +1,462 @@
```

### PR #5198 - docs(glm-5.4): run 32 requests at a time in the sharded AMD recipe

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5198
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/glm-5-4.md`；关联提交 `5d3bd783bb78`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+12/-9，可读补丁 36 行。

- `docs/recipes/glm-5-4.md` modified +9/-6 (15 lines); hunks: -60,13 +60,16 @@ the other requests, because they change the rounding. With t...

```diff
diff -- docs/recipes/glm-5-4.md
@@ -60,13 +60,16 @@ the other requests, because they change the rounding. With the sharded option it
-The sharded option runs at most 16 of the clients' requests at the same time
-(`--max-num-seqs 16`). The other requests wait in the queue. The two
+The sharded option runs at most 32 of the clients' requests at the same time
+(`--max-num-seqs 32`). The other requests wait in the queue. The two
-a long prompt does not stop the running answers. To run more requests at the
-same time, increase `--max-num-seqs` and add the new batch sizes to
```

### PR #5178 - perf(gfx950): faster MXFP8 experts and sharded DSA prefill

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5178
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm_loop.py`, `test/runtime/models/test_glm_loop.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/attn_layer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/moe_ffn.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm_loop_attn_front_gfx950.py` 等 6 个文件；关联提交 `729dd21b56ac`
- 自动提取（不是人工审计）: GitHub files API，26 个文件，+1702/-610，可读补丁 3185 行。

- `test/runtime/models/test_glm_loop.py` modified +17/-95 (112 lines); hunks: -18,7 +18,6; -42,11 +41,6; symbols: test_eager_prefill_after_full_chunk_startup, test_eager_prefill_warmup_covers_every_expert_row_class, weight, run
- `python/tokenspeed/runtime/models/glm_loop.py` modified +2/-8 (10 lines); hunks: -89,9 +89,6; -713,11 +710,8 @@ def eager_prefill_warmup_rows(; symbols: _prepare_prefill_all_reduce, eager_prefill_warmup_rows, get_multimodal_encoder_specs
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm_loop_moe_ffn_gfx950.py` modified +8/-4 (12 lines); hunks: -38,7 +38,7; -807,6 +807,9 @@ def test_regular_parity(rows, diagnostic, routed_bank):; symbols: test_regular_parity, launch
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/attn_layer.py` modified +2/-4 (6 lines); hunks: -953,11 +953,9 @@ def gluon_glm_loop_attn_front_gfx950(; symbols: gluon_glm_loop_attn_front_gfx950
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm_loop_attn_front_gfx950.py` modified +4/-2 (6 lines); hunks: -655,7 +655,9 @@ def test_regular_parity_on_dirty_scratch(rows, diagnostic, k...; -715,7 +717,7 @@ def test_regular_parity_on_dirty_scratch(rows, diagnostic, k...; symbols: test_regular_parity_on_dirty_scratch
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/moe_ffn.py` modified +2/-2 (4 lines); hunks: -199,7 +199,7 @@ def _start(scratch, counter, PLAN: gl.constexpr, stamps, stu...; -387,7 +387,7 @@ def gluon_glm_loop_moe_ffn_gfx950(; symbols: _start, gluon_glm_loop_moe_ffn_gfx950

```diff
diff -- test/runtime/models/test_glm_loop.py
@@ -18,7 +18,6 @@
-import importlib.util
@@ -42,11 +41,6 @@
-from tokenspeed_kernel.ops.moe._triton import block_scaled
-from tokenspeed_kernel.ops.moe.block_scaled import (
-    block_scaled_moe_routes,
-    block_scaled_moe_routes_plan,
diff -- python/tokenspeed/runtime/models/glm_loop.py
@@ -89,9 +89,6 @@
-# The MXFP8 expert kernels change variants at 512 and 1024 rows, and exactly
-# 1024 rows take one that no other row count does.
-_EXPERT_WARMUP_ROWS = (512, 1024)
@@ -713,11 +710,8 @@ def eager_prefill_warmup_rows(
-            for rows in (
-                *extra_warmup_forward_rows(max_num_tokens),
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm_loop_moe_ffn_gfx950.py
@@ -38,7 +38,7 @@
```

### PR #5179 - perf(glm-5.4): run the draft layer in the decode monokernel

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5179
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm_loop.py`, `python/tokenspeed/runtime/models/glm_loop_monokernel.py`, `test/runtime/models/test_glm_loop.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/README.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/attn_layer.py` 等 17 个文件；关联提交 `95ec4e0eb52a`
- 自动提取（不是人工审计）: GitHub files API，32 个文件，+3472/-650，可读补丁 5475 行。

- `test/runtime/models/test_glm_loop.py` modified +856/-86 (942 lines); hunks: -26,7 +26,7; -35,12 +35,16; symbols: _text_config, _one_layer_config, _small_config, test_model_without_vision
- `python/tokenspeed/runtime/models/glm_loop_monokernel.py` modified +192/-32 (224 lines); hunks: -27,16 +27,22; -203,7 +209,8 @@ def rotary(prefix, emb):; symbols: rotary, GlmLoopMonokernelAttention, __init__, repeat_query
- `python/tokenspeed/runtime/models/glm_loop.py` modified +130/-70 (200 lines); hunks: -22,7 +22,7; -34,6 +34,8; symbols: _prepare_prefill_all_reduce, window_slots, _loop_window, forward
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/routed_mlp.py` modified +274/-130 (404 lines); hunks: -25,7 +25,7; -37,6 +37,7; symbols: _Down, _chunk, _block_addresses, _row_addresses
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/draft_moe.py` added +318/-0 (318 lines); hunks: -0,0 +1,318; symbols: draft_moe_plan, _Inputs, _route_table, _launch_metadata
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/moe_ffn.py` modified +121/-85 (206 lines); hunks: -70,8 +70,14; -81,37 +87,43 @@ def moe_ffn_plan(rows: int, *, poll_timeout_shift: int | Non...; symbols: moe_ffn_plan, _topk, _route_table
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm_loop_draft_moe_gfx950.py` added +188/-0 (188 lines); hunks: -0,0 +1,188; symbols: test_plan, test_invalid_rows, test_regular_parity, launch
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm_loop/attn_layer.py` modified +105/-49 (154 lines); hunks: -21,6 +21,7; -31,7 +32,7; symbols: _operands_type, _write_codes, _projection

```diff
diff -- test/runtime/models/test_glm_loop.py
@@ -26,7 +26,7 @@
-from types import SimpleNamespace
+from types import MethodType, SimpleNamespace
@@ -35,12 +35,16 @@
-from tokenspeed_kernel.ops.attention.dsa import dsa_decode
+from tokenspeed_kernel.ops.attention.dsa import (
+    dsa_decode,
diff -- python/tokenspeed/runtime/models/glm_loop_monokernel.py
@@ -27,16 +27,22 @@
+    compile_glm_loop_attn_front,
+    compile_glm_loop_draft_moe,
+    glm_loop_draft_moe_decode,
+    prepare_glm_loop_draft_moe,
+from tokenspeed.runtime.execution.breakable_cuda_graph import break_point
+from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
diff -- python/tokenspeed/runtime/models/glm_loop.py
@@ -22,7 +22,7 @@
```

### PR #5220 - perf(models): GLM-5.3-Flash MTP front without an exchange before eh_proj

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5220
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm53_flash.py`, `python/tokenspeed/runtime/models/glm53_flash_nextn.py`, `test/runtime/distributed/test_glm53_flash_nextn_front.py`, `test/runtime/models/test_glm53_flash_models.py`, `test/runtime/test_glm53_flash_draft_front_memory.py`；关联提交 `b7c0aed322eb`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+614/-41，可读补丁 872 行。

- `python/tokenspeed/runtime/models/glm53_flash_nextn.py` modified +108/-21 (129 lines); hunks: -25,9 +25,15; -38,7 +44,7; symbols: Glm53FlashModelNextN, __init__, project_embedding_and_hidden, forward
- `test/runtime/models/test_glm53_flash_models.py` modified +63/-0 (63 lines); hunks: -510,6 +510,69 @@ def test_text_and_nextn_model_hierarchies(monkeypatch) -> N...; symbols: test_text_and_nextn_model_hierarchies, test_nextn_projects_normed_embedding_and_hidden, test_nextn_keeps_its_whole_token_table_and_shares_the_head
- `python/tokenspeed/runtime/models/glm53_flash.py` modified +3/-1 (4 lines); hunks: -38,6 +38,7; -900,7 +901,8 @@ def forward(; symbols: forward
- `test/runtime/distributed/test_glm53_flash_nextn_front.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: _kernel_names, _worker, check, front
- `test/runtime/test_glm53_flash_draft_front_memory.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: _ordinary_bytes, _pools, _check_front_placement, test_glm53_flash_draft_table_stays_in_the_weights_region

```diff
diff -- python/tokenspeed/runtime/models/glm53_flash_nextn.py
@@ -25,9 +25,15 @@
+from tokenspeed_kernel.ops.layernorm import nextn_input_rmsnorm
+from tokenspeed.runtime.distributed.comm_ops import (
+    acquire_all_reduce_outputs,
+    all_reduce,
+    can_acquire_all_reduce_outputs,
+)
diff -- test/runtime/models/test_glm53_flash_models.py
@@ -510,6 +510,69 @@ def test_text_and_nextn_model_hierarchies(monkeypatch) -> None:
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
+@pytest.mark.parametrize("rows", [0, 1, 3])
+def test_nextn_projects_normed_embedding_and_hidden(monkeypatch, rows) -> None:
+    """eh_proj of the concatenated enorm(embed(ids)), hnorm(hidden), the
+    draft's own whole token table gathered in the norm's launch (one rank:
+    the whole window)."""
diff -- python/tokenspeed/runtime/models/glm53_flash.py
@@ -38,6 +38,7 @@
```

### PR #5214 - fix(dcp): gather the group value weight only for the tail's value width

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5214
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`, `test/runtime/distributed/test_glm_loop_dcp.py`；关联提交 `ce60b0136e96`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+58/-14，可读补丁 131 行。

- `python/tokenspeed/runtime/models/glm5.py` modified +6/-5 (11 lines); hunks: -562,11 +562,12 @@ class GlmDsaSparseAttentionMixin:; symbols: GlmDsaSparseAttentionMixin
- `test/runtime/distributed/test_glm_loop_dcp.py` modified +33/-1 (34 lines); hunks: -342,9 +342,41 @@ def _run(stack) -> dict[str, tuple[torch.Tensor, torch.Tens...; symbols: _run, _check_value_weight, _case

```diff
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -562,11 +562,12 @@ class GlmDsaSparseAttentionMixin:
-    before graph capture where the group's decode value tail projects before
-    it merges. ``group_value_streams`` (default off) is set with it where that
-    tail serves any row count (``streams_group_value_projection``): decode
-    then hands it the value projection with or without an owned top-k, and
-    the sparse prefill projects through it. A re-derived ``w_vc`` refreshes it
+    before graph capture where the group's decode value tail projects values
diff -- test/runtime/distributed/test_glm_loop_dcp.py
@@ -342,9 +342,41 @@ def _run(stack) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
+def _check_value_weight(attention) -> None:
+    """The group's value tail asks for weights of its own width only, so GLM's
+    256-wide ones are not gathered."""
+    from tokenspeed.runtime.distributed.process_group_manager import (
+        process_group_manager,
+    )
```

### PR #5227 - perf(monokernel): GLM-5.3-Flash MoE partials past two rows as zero-sentinel words

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5227
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/README.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/experts.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/layer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/seam.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm53_flash_ffn_gfx950.py`；关联提交 `6e13a0f3d876`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+184/-73，可读补丁 417 行。

- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/seam.py` modified +111/-44 (155 lines); hunks: -44,14 +44,21; -91,6 +98,10; symbols: tasks, regions, fixed, stages
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm53_flash_ffn_gfx950.py` modified +30/-14 (44 lines); hunks: -173,23 +173,23 @@ def _partial(rows, launch, rank, device, same):; -365,7 +365,7 @@ def _check(rank, k, rows, tail, common, parts, outs, scratch...; symbols: _partial, _moe_partial, _mpz_words, _read_routes
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/README.md` modified +17/-7 (24 lines); hunks: -79,13 +79,23 @@ layers): the tail adds 19 us to a launch at 6 rows and 31 us...
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/experts.py` modified +10/-8 (18 lines); hunks: -132,7 +132,7 @@ def stages(; -644,8 +644,7 @@ def cmb_stage(mb, task, ops, H: gl.constexpr, RANK: gl.const...; symbols: stages, cmb_stage
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/layer.py` modified +16/-0 (16 lines); hunks: -66,6 +66,7; -162,6 +163,19 @@ def bases(*names):; symbols: bases

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/seam.py
@@ -44,14 +44,21 @@
-producer writes its partial as words into its own copy, waits for those local
-stores, and puts a flag into every rank's copy; a consumer polls its local
-flags and then loads each rank's words remotely. (Words written into the
-peers' copies would make the producer wait for the peers' acknowledgements,
-tens of microseconds while the peers stream weights; remote polls of the
-producers' own flags are slower still.) The mixes' projections add in
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm53_flash_ffn_gfx950.py
@@ -173,23 +173,23 @@ def _partial(rows, launch, rank, device, same):
-    ``parity`` of ``mpart``: up to ``PAIR_ROWS`` rows every rank's tagged
-    pairs, past them this rank's own words (the others pull them), in chunks
-    of ``CHUNK_ROWS`` rows, task-major (``seam.chunk_word``)."""
+    ``parity`` of ``mpart``, where every rank puts its tagged pairs up to
+    ``PAIR_ROWS`` rows. (Past them the joins zero the partials' zero-sentinel
+    words once they read them, and ``res''`` checks the fold.)"""
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/README.md
@@ -79,13 +79,23 @@ layers): the tail adds 19 us to a launch at 6 rows and 31 us at 12.
```

### PR #5238 - bench(gfx950): GLM-5.4 decode cases with the shapes of an agentic load

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5238
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/moe.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/monokernel.json` 等 8 个文件；关联提交 `585d148c0519`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+1687/-54，可读补丁 2255 行。

- `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/dsa.json` added +274/-0 (274 lines); hunks: -0,0 +1,274
- `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/gemm.json` added +255/-0 (255 lines); hunks: -0,0 +1,255
- `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/glm_loop.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: _integers, _prepared, _launch, _generator
- `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/projection.json` added +230/-0 (230 lines); hunks: -0,0 +1,230
- `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/monokernel.json` added +213/-0 (213 lines); hunks: -0,0 +1,213
- `tokenspeed-kernel/test/benchmark/test_benchmark_glm_loop_generator.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: _request, test_glm_loop_generators_reject_invalid_parameters, test_monokernel_cases_launch_their_kernel
- `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/moe.json` added +69/-0 (69 lines); hunks: -0,0 +1,69
- `tokenspeed-kernel/benchmarks/amd/gfx950/glm54/README.md` added +57/-0 (57 lines); hunks: -0,0 +1,57

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm54/dsa.json
@@ -0,0 +1,274 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "glm54_tp8",
+    "dtype": "bfloat16",
+    "kv_cache_dtype": "bfloat16",
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/glm54/gemm.json
@@ -0,0 +1,255 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "quant": "mxfp8",
+    "block_size": [
+      [
diff -- tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/glm_loop.py
@@ -0,0 +1,245 @@
```

### PR #5225 - perf(glm-5.4): gather the RoPE rows once a forward

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5225
- 状态/时间: merged / 2026-12-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/glm5.py`, `python/tokenspeed/runtime/models/glm_loop.py`, `python/tokenspeed/runtime/models/glm_loop_monokernel.py`, `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py`, `test/runtime/distributed/test_glm_loop_dcp.py` 等 6 个文件；关联提交 `eb8571a7da6a`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+390/-35，可读补丁 618 行。

- `test/runtime/models/test_glm_loop.py` modified +231/-5 (236 lines); hunks: -47,12 +47,17; -722,6 +727,218 @@ def test_glm_mrope_redistributes_pairs_after_temporal_axis...; symbols: test_glm_mrope_redistributes_pairs_after_temporal_axis_runs_out, _two_ropes, _GatherCount, __init__
- `python/tokenspeed/runtime/models/glm_loop.py` modified +96/-14 (110 lines); hunks: -21,7 +21,7; -199,16 +199,22 @@ def __init__(self, rope: RotaryEmbedding, sections: tuple[...; symbols: __init__, as_rotary, gather, forward
- `python/tokenspeed/runtime/models/glm_loop_monokernel.py` modified +16/-5 (21 lines); hunks: -330,11 +330,7 @@ def forward(; -347,6 +343,21 @@ def forward(; symbols: forward, front_serves, layer_positions, front_kind
- `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +5/-1 (6 lines); hunks: -66,6 +66,10 @@ class GlmMoeDsaModelNextN(DeepseekModelNextN):; -93,7 +97,7 @@ def forward(; symbols: GlmMoeDsaModelNextN, decoder_positions, forward
- `python/tokenspeed/runtime/models/glm5.py` modified +1/-1 (2 lines); hunks: -2121,7 +2121,7 @@ def forward_dsa_core(; symbols: forward_dsa_core
- `test/runtime/distributed/test_glm_loop_dcp.py` modified +37/-9 (46 lines); hunks: -49,6 +49,7; -315,6 +316,8 @@ def _rounds():; symbols: _rounds, _run

```diff
diff -- test/runtime/models/test_glm_loop.py
@@ -47,12 +47,17 @@
+from torch.utils._python_dispatch import TorchDispatchMode
+from tokenspeed.runtime.execution.breakable_cuda_graph import (
+    BreakableCapture,
+    break_point,
+)
@@ -722,6 +727,218 @@ def test_glm_mrope_redistributes_pairs_after_temporal_axis_runs_out():
diff -- python/tokenspeed/runtime/models/glm_loop.py
@@ -21,7 +21,7 @@
-from dataclasses import replace
+from dataclasses import dataclass, replace
@@ -199,16 +199,22 @@ def __init__(self, rope: RotaryEmbedding, sections: tuple[int, ...]) -> None:
-    def as_rotary(self, positions: torch.Tensor) -> Rotary:
-        if positions.ndim == 1:
-            return self.rope.as_rotary(positions)
diff -- python/tokenspeed/runtime/models/glm_loop_monokernel.py
@@ -330,11 +330,7 @@ def forward(
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
