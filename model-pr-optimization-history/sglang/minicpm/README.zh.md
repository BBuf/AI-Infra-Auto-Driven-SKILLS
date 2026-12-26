# SGLang MiniCPM / MiniCPM-V / MiniCPM-o 模型 PR 优化历史

## MiniCPM-V 4.5 的视觉重采样与思考模板

[MiniCPM-V PR #55849](https://github.com/sgl-project/sglang/pull/55849) 于 2026-12-07 UTC 合并。已读完全部 345 行 diff，共 6 个文件，+218/−10，涉及视觉重采样、对话模板、OpenAI 聊天渲染及三个对应的 CPU 测试文件。

原来的 `Resampler4_5.forward` 把二维位置编码加进 value，导致混合后的视觉 token 直接带上位置向量。补丁改为 `k = x + pos_embed_2d`、`v = x`，位置通过 attention 分数生效。另一处修改按配置版本或模型路径选择 4.5 模板，并按请求生成思考前缀；未显式设置时取决于 reasoning parser。4.6 和 4.7 继续使用各自 tokenizer 的模板。回归测试在两个不同尺寸的 patch 网格上直接检查 key 和 value，并逐个比较开启、关闭、未指定 thinking 时的 prompt。分析 OCR 或 MMMU 下降时，这两种输入都应先核对。[重采样](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/minicpmv.py#L518-L530) · [模板选择](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/parser/conversation.py#L1215-L1239) · [聊天渲染](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/entrypoints/openai/serving_chat.py#L2398-L2421)

### B300 重采样器验证，2026-12-07

在单张 NVIDIA B300 SXM6 AC、PyTorch 2.14.1+cu130 上，用合成视觉特征运行固定版本的 `Resampler4_5.forward` 及其真实交叉注意力层。输入投影为恒等映射，宽度 64，4 个头、8 个查询。独立 CPU FP64 参考实现去掉填充补丁，逐头计算 Q/K/V 投影和 softmax。输入两张不同大小的图像（2×3、2×2 个补丁），FP32 与 BF16 的最大绝对输出误差分别为 9.27×10⁻⁷ 和 0.01361。同批放入一张图像及一段两帧视频（3×2、2×2、1×3），误差分别为 8.43×10⁻⁷ 和 0.01748。

固定权重和输入，换用 #55849 合入前的实现，四组最大误差均在 3.31 至 3.47 之间。只扰动填充补丁时，修复版逐元素输出差为零。注意力层的输入输出以及 ATen 的批量矩阵乘法和 softmax 均在 `cuda:0` 上。这里测量的是重采样器的视觉 token 输出。[修复版实现](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/minicpmv.py#L465-L570) · [修复前实现](https://github.com/sgl-project/sglang/blob/85484dbc277ed10d83891711510734bf08313696/python/sglang/srt/models/minicpmv.py#L518-L530)

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` | [#32123](https://github.com/sgl-project/sglang/pull/32123), [#38295](https://github.com/sgl-project/sglang/pull/38295), [#38404](https://github.com/sgl-project/sglang/pull/38404), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#51074](https://github.com/sgl-project/sglang/pull/51074), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324), [#58989](https://github.com/sgl-project/sglang/pull/58989), [#61279](https://github.com/sgl-project/sglang/pull/61279) |
| `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` | [#43829](https://github.com/sgl-project/sglang/pull/43829), [#44310](https://github.com/sgl-project/sglang/pull/44310), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#59225](https://github.com/sgl-project/sglang/pull/59225) |
| `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` | [#38295](https://github.com/sgl-project/sglang/pull/38295), [#43829](https://github.com/sgl-project/sglang/pull/43829), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` | [#43829](https://github.com/sgl-project/sglang/pull/43829), [#44310](https://github.com/sgl-project/sglang/pull/44310), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#57391](https://github.com/sgl-project/sglang/pull/57391) |
| `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx` | [#43829](https://github.com/sgl-project/sglang/pull/43829), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `docs/src/snippets/configs/openbmb/minicpm-v-4_6.jsx` | [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` | [#38295](https://github.com/sgl-project/sglang/pull/38295), [#38375](https://github.com/sgl-project/sglang/pull/38375), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#51951](https://github.com/sgl-project/sglang/pull/51951), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` | [#38295](https://github.com/sgl-project/sglang/pull/38295), [#38375](https://github.com/sgl-project/sglang/pull/38375), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#51951](https://github.com/sgl-project/sglang/pull/51951), [#56374](https://github.com/sgl-project/sglang/pull/56374), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-1B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-FP8.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-int4.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106), [#51951](https://github.com/sgl-project/sglang/pull/51951) |
| `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` | [#30360](https://github.com/sgl-project/sglang/pull/30360), [#47300](https://github.com/sgl-project/sglang/pull/47300), [#50787](https://github.com/sgl-project/sglang/pull/50787) |
| `python/sglang/kernels/ops/attention/minicpm_sala/__init__.py` | [#41243](https://github.com/sgl-project/sglang/pull/41243), [#50805](https://github.com/sgl-project/sglang/pull/50805) |
| `python/sglang/kernels/ops/attention/minicpm_sala/get_block_table.py` | [#41243](https://github.com/sgl-project/sglang/pull/41243) |
| `python/sglang/srt/arg_groups/model_overrides/minicpm.py` | [#37087](https://github.com/sgl-project/sglang/pull/37087), [#37436](https://github.com/sgl-project/sglang/pull/37436), [#40971](https://github.com/sgl-project/sglang/pull/40971), [#41818](https://github.com/sgl-project/sglang/pull/41818), [#49300](https://github.com/sgl-project/sglang/pull/49300), [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `python/sglang/srt/arg_groups/model_overrides/minicpmv.py` | [#37087](https://github.com/sgl-project/sglang/pull/37087), [#40971](https://github.com/sgl-project/sglang/pull/40971), [#41993](https://github.com/sgl-project/sglang/pull/41993) |
| `python/sglang/srt/configs/minicpm.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360) |
| `python/sglang/srt/configs/minicpm5.py` | [#52071](https://github.com/sgl-project/sglang/pull/52071) |
| `python/sglang/srt/configs/minicpmv4_6.py` | [#24855](https://github.com/sgl-project/sglang/pull/24855), [#41993](https://github.com/sgl-project/sglang/pull/41993) |
| `python/sglang/srt/configs/minicpmv4_7.py` | [#41993](https://github.com/sgl-project/sglang/pull/41993) |
| `python/sglang/srt/entrypoints/openai/responses_tools/minicpm.py` | [#52072](https://github.com/sgl-project/sglang/pull/52072) |
| `python/sglang/srt/function_call/minicpm5_detector.py` | [#25600](https://github.com/sgl-project/sglang/pull/25600), [#28370](https://github.com/sgl-project/sglang/pull/28370), [#36626](https://github.com/sgl-project/sglang/pull/36626), [#52072](https://github.com/sgl-project/sglang/pull/52072) |
| `python/sglang/srt/layers/attention/minicpm/__init__.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360) |
| `python/sglang/srt/layers/attention/minicpm/attention_adapter.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360), [#45112](https://github.com/sgl-project/sglang/pull/45112) |
| `python/sglang/srt/layers/attention/minicpm/backend.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360), [#36178](https://github.com/sgl-project/sglang/pull/36178), [#36704](https://github.com/sgl-project/sglang/pull/36704), [#37086](https://github.com/sgl-project/sglang/pull/37086), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#38049](https://github.com/sgl-project/sglang/pull/38049), [#41243](https://github.com/sgl-project/sglang/pull/41243), [#44399](https://github.com/sgl-project/sglang/pull/44399), [#46990](https://github.com/sgl-project/sglang/pull/46990), [#53185](https://github.com/sgl-project/sglang/pull/53185), [#53249](https://github.com/sgl-project/sglang/pull/53249), [#53314](https://github.com/sgl-project/sglang/pull/53314), ... (13 total) |
| `python/sglang/srt/layers/attention/minicpm/cache.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360), [#53249](https://github.com/sgl-project/sglang/pull/53249) |
| `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360) |
| `python/sglang/srt/layers/attention/minicpm/sparse_kernels.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360) |
| `python/sglang/srt/layers/attention/minicpm/sparse_utils.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360), [#46990](https://github.com/sgl-project/sglang/pull/46990), [#53348](https://github.com/sgl-project/sglang/pull/53348) |
| `python/sglang/srt/models/minicpm.py` | [#602](https://github.com/sgl-project/sglang/pull/602), [#619](https://github.com/sgl-project/sglang/pull/619), [#628](https://github.com/sgl-project/sglang/pull/628), [#790](https://github.com/sgl-project/sglang/pull/790), [#807](https://github.com/sgl-project/sglang/pull/807), [#953](https://github.com/sgl-project/sglang/pull/953), [#1057](https://github.com/sgl-project/sglang/pull/1057), [#1201](https://github.com/sgl-project/sglang/pull/1201), [#1242](https://github.com/sgl-project/sglang/pull/1242), [#1253](https://github.com/sgl-project/sglang/pull/1253), [#1305](https://github.com/sgl-project/sglang/pull/1305), [#1392](https://github.com/sgl-project/sglang/pull/1392), ... (36 total) |
| `python/sglang/srt/models/minicpm3.py` | [#1305](https://github.com/sgl-project/sglang/pull/1305), [#1371](https://github.com/sgl-project/sglang/pull/1371), [#1392](https://github.com/sgl-project/sglang/pull/1392), [#1420](https://github.com/sgl-project/sglang/pull/1420), [#1447](https://github.com/sgl-project/sglang/pull/1447), [#1543](https://github.com/sgl-project/sglang/pull/1543), [#1596](https://github.com/sgl-project/sglang/pull/1596), [#1658](https://github.com/sgl-project/sglang/pull/1658), [#1856](https://github.com/sgl-project/sglang/pull/1856), [#2077](https://github.com/sgl-project/sglang/pull/2077), [#2215](https://github.com/sgl-project/sglang/pull/2215), [#2285](https://github.com/sgl-project/sglang/pull/2285), ... (35 total) |
| `python/sglang/srt/models/minicpm5.py` | [#52071](https://github.com/sgl-project/sglang/pull/52071), [#55847](https://github.com/sgl-project/sglang/pull/55847) |
| `python/sglang/srt/models/minicpmo.py` | [#3023](https://github.com/sgl-project/sglang/pull/3023), [#4754](https://github.com/sgl-project/sglang/pull/4754), [#4859](https://github.com/sgl-project/sglang/pull/4859), [#5349](https://github.com/sgl-project/sglang/pull/5349), [#5888](https://github.com/sgl-project/sglang/pull/5888), [#6187](https://github.com/sgl-project/sglang/pull/6187), [#6355](https://github.com/sgl-project/sglang/pull/6355), [#6603](https://github.com/sgl-project/sglang/pull/6603), [#7612](https://github.com/sgl-project/sglang/pull/7612), [#8075](https://github.com/sgl-project/sglang/pull/8075), [#8416](https://github.com/sgl-project/sglang/pull/8416), [#11479](https://github.com/sgl-project/sglang/pull/11479), ... (26 total) |
| `python/sglang/srt/models/minicpmv.py` | [#2785](https://github.com/sgl-project/sglang/pull/2785), [#2975](https://github.com/sgl-project/sglang/pull/2975), [#2977](https://github.com/sgl-project/sglang/pull/2977), [#3023](https://github.com/sgl-project/sglang/pull/3023), [#3790](https://github.com/sgl-project/sglang/pull/3790), [#4229](https://github.com/sgl-project/sglang/pull/4229), [#4466](https://github.com/sgl-project/sglang/pull/4466), [#4661](https://github.com/sgl-project/sglang/pull/4661), [#4754](https://github.com/sgl-project/sglang/pull/4754), [#5764](https://github.com/sgl-project/sglang/pull/5764), [#5888](https://github.com/sgl-project/sglang/pull/5888), [#6494](https://github.com/sgl-project/sglang/pull/6494), ... (37 total) |
| `python/sglang/srt/models/minicpmv_vit.py` | [#24013](https://github.com/sgl-project/sglang/pull/24013), [#24855](https://github.com/sgl-project/sglang/pull/24855), [#48781](https://github.com/sgl-project/sglang/pull/48781) |
| `python/sglang/srt/multimodal/processors/minicpm.py` | [#5888](https://github.com/sgl-project/sglang/pull/5888), [#6003](https://github.com/sgl-project/sglang/pull/6003), [#7581](https://github.com/sgl-project/sglang/pull/7581), [#7629](https://github.com/sgl-project/sglang/pull/7629), [#7924](https://github.com/sgl-project/sglang/pull/7924), [#8075](https://github.com/sgl-project/sglang/pull/8075), [#8107](https://github.com/sgl-project/sglang/pull/8107), [#14644](https://github.com/sgl-project/sglang/pull/14644), [#15911](https://github.com/sgl-project/sglang/pull/15911), [#16152](https://github.com/sgl-project/sglang/pull/16152), [#19614](https://github.com/sgl-project/sglang/pull/19614), [#19749](https://github.com/sgl-project/sglang/pull/19749), ... (18 total) |
| `python/sglang/srt/multimodal/processors/minicpmv4_6.py` | [#24751](https://github.com/sgl-project/sglang/pull/24751), [#24855](https://github.com/sgl-project/sglang/pull/24855), [#41993](https://github.com/sgl-project/sglang/pull/41993), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#60237](https://github.com/sgl-project/sglang/pull/60237) |
| `python/sglang/srt/multimodal/processors/minicpmv4_7.py` | [#41993](https://github.com/sgl-project/sglang/pull/41993) |
| `test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py` | [#41243](https://github.com/sgl-project/sglang/pull/41243), [#48053](https://github.com/sgl-project/sglang/pull/48053) |
| `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py` | [#41243](https://github.com/sgl-project/sglang/pull/41243), [#48053](https://github.com/sgl-project/sglang/pull/48053), [#51524](https://github.com/sgl-project/sglang/pull/51524) |
| `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` | [#41243](https://github.com/sgl-project/sglang/pull/41243), [#48053](https://github.com/sgl-project/sglang/pull/48053), [#51524](https://github.com/sgl-project/sglang/pull/51524) |
| `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` | [#31952](https://github.com/sgl-project/sglang/pull/31952), [#33685](https://github.com/sgl-project/sglang/pull/33685), [#50874](https://github.com/sgl-project/sglang/pull/50874) |
| `test/registered/unit/function_call/test_minicpm5_detector.py` | [#25600](https://github.com/sgl-project/sglang/pull/25600), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#52072](https://github.com/sgl-project/sglang/pull/52072), [#53957](https://github.com/sgl-project/sglang/pull/53957) |
| `test/registered/unit/layers/test_minicpm_sparse_cache.py` | [#30360](https://github.com/sgl-project/sglang/pull/30360), [#36721](https://github.com/sgl-project/sglang/pull/36721), [#36982](https://github.com/sgl-project/sglang/pull/36982), [#37078](https://github.com/sgl-project/sglang/pull/37078), [#37094](https://github.com/sgl-project/sglang/pull/37094), [#37146](https://github.com/sgl-project/sglang/pull/37146), [#37167](https://github.com/sgl-project/sglang/pull/37167), [#37636](https://github.com/sgl-project/sglang/pull/37636), [#38113](https://github.com/sgl-project/sglang/pull/38113), [#38238](https://github.com/sgl-project/sglang/pull/38238), [#42295](https://github.com/sgl-project/sglang/pull/42295), [#42354](https://github.com/sgl-project/sglang/pull/42354), ... (26 total) |
| `test/registered/unit/models/test_minicpmv_resampler.py` | [#55849](https://github.com/sgl-project/sglang/pull/55849) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 178
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 179
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2024-07-09 | [#602](https://github.com/sgl-project/sglang/pull/602) | merged | add minicpm support | `python/sglang/srt/models/minicpm.py` |
| 2024-07-14 | [#619](https://github.com/sgl-project/sglang/pull/619) | merged | Optimize mem indices mangement | `python/sglang/srt/models/minicpm.py` |
| 2024-07-16 | [#628](https://github.com/sgl-project/sglang/pull/628) | merged | Fix model forward grad | `python/sglang/srt/models/minicpm.py` |
| 2024-07-28 | [#790](https://github.com/sgl-project/sglang/pull/790) | merged | chore: add copyright for srt | `python/sglang/srt/models/minicpm.py` |
| 2024-07-30 | [#807](https://github.com/sgl-project/sglang/pull/807) | merged | Code structure refactor | `python/sglang/srt/models/minicpm.py` |
| 2024-08-07 | [#953](https://github.com/sgl-project/sglang/pull/953) | merged | Organize code (rename, movement) | `python/sglang/srt/models/minicpm.py` |
| 2024-08-12 | [#1057](https://github.com/sgl-project/sglang/pull/1057) | merged | feat: replace all rmsnorm and silu | `python/sglang/srt/models/minicpm.py` |
| 2024-08-26 | [#1201](https://github.com/sgl-project/sglang/pull/1201) | merged | Move sampler into CUDA graph | `python/sglang/srt/models/minicpm.py` |
| 2024-08-28 | [#1242](https://github.com/sgl-project/sglang/pull/1242) | merged | hotfix: revert sampler CUDA Graph | `python/sglang/srt/models/minicpm.py` |
| 2024-08-29 | [#1253](https://github.com/sgl-project/sglang/pull/1253) | merged | Sampler cudagraph | `python/sglang/srt/models/minicpm.py` |
| 2024-09-10 | [#1371](https://github.com/sgl-project/sglang/pull/1371) | merged | Support MiniCPM3 | `python/sglang/srt/models/minicpm3.py` |
| 2024-09-14 | [#1392](https://github.com/sgl-project/sglang/pull/1392) | merged | Optimize conflicts between CUDA graph and vocab mask tensors | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2024-09-17 | [#1420](https://github.com/sgl-project/sglang/pull/1420) | merged | [Feature, Hardware] Enable SGLang on AMD GPUs via PyTorch for ROCm | `python/sglang/srt/models/minicpm3.py` |
| 2024-09-17 | [#1447](https://github.com/sgl-project/sglang/pull/1447) | merged | Enable MLA by default | `python/sglang/srt/models/minicpm3.py` |
| 2024-09-19 | [#1305](https://github.com/sgl-project/sglang/pull/1305) | merged | feat: update linear deps 1/N | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2024-09-30 | [#1543](https://github.com/sgl-project/sglang/pull/1543) | merged | Rename InputMetadata -> ForwardBatch | `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py` |
| 2024-10-07 | [#1596](https://github.com/sgl-project/sglang/pull/1596) | merged | Use is_flashinfer_available to replace is_hip for flashinfer check | `python/sglang/srt/models/minicpm3.py` |
| 2024-10-14 | [#1658](https://github.com/sgl-project/sglang/pull/1658) | merged | [1/N] Remove `CacheConfig` import in all model files | `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py` |
| 2024-11-01 | [#1856](https://github.com/sgl-project/sglang/pull/1856) | merged | Update vocab embedding deps and add TP switch | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2024-11-22 | [#2077](https://github.com/sgl-project/sglang/pull/2077) | merged | docs: fix module docstrings and copyright headers | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2024-11-30 | [#2215](https://github.com/sgl-project/sglang/pull/2215) | merged | [FEAT] Support GGUF format | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2024-12-01 | [#2285](https://github.com/sgl-project/sglang/pull/2285) | merged | Revert "[FEAT] Support GGUF format" | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2024-12-01 | [#2287](https://github.com/sgl-project/sglang/pull/2287) | merged | Revert "Revert "[FEAT] Support GGUF format"" | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2024-12-02 | [#2318](https://github.com/sgl-project/sglang/pull/2318) | merged | Update model_loader deps and qqq quantization deps (#2220) | `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py` |
| 2025-01-17 | [#2907](https://github.com/sgl-project/sglang/pull/2907) | merged | feat: remove vllm distributed | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2025-01-17 | [#2948](https://github.com/sgl-project/sglang/pull/2948) | merged | cleanup models dependencies 1/n | `python/sglang/srt/models/minicpm3.py` |
| 2025-01-18 | [#2964](https://github.com/sgl-project/sglang/pull/2964) | merged | feat: remove vllm get_rope | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2025-01-18 | [#2785](https://github.com/sgl-project/sglang/pull/2785) | merged | [Feature] Support minicpmv v2.6 | `python/sglang/srt/models/minicpmv.py` |
| 2025-01-19 | [#2975](https://github.com/sgl-project/sglang/pull/2975) | merged | fix deepseek v2 with cpu device | `python/sglang/srt/models/minicpmv.py` |
| 2025-01-27 | [#3179](https://github.com/sgl-project/sglang/pull/3179) | merged | feat: use sgl-kernel 0.0.3 in sglang | `python/sglang/srt/models/minicpm3.py` |
| 2025-01-28 | [#2977](https://github.com/sgl-project/sglang/pull/2977) | merged | [Fix] Address remaining issues of supporting MiniCPMV | `python/sglang/srt/models/minicpmv.py` |
| 2025-02-22 | [#3766](https://github.com/sgl-project/sglang/pull/3766) | merged | Fix weight loader error when LM head weights are tied | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2025-03-05 | [#3790](https://github.com/sgl-project/sglang/pull/3790) | merged | [QUANT] Add GPTQModel Dynamic Quantization + `lm_head` Quantization | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py` |
| 2025-03-11 | [#4229](https://github.com/sgl-project/sglang/pull/4229) | merged | refactor: move image processors to separate files | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/managers/image_processors/minicpmv.py` |
| 2025-03-16 | [#4466](https://github.com/sgl-project/sglang/pull/4466) | merged | [Fix] use `torch.cat` instead of `torch.concat` to prevent entering the `Autograd` backends. | `python/sglang/srt/models/minicpmv.py` |
| 2025-03-23 | [#4661](https://github.com/sgl-project/sglang/pull/4661) | merged | refactor: bug fixes and refactor for vlm | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/managers/image_processors/minicpmv.py` |
| 2025-03-25 | [#3023](https://github.com/sgl-project/sglang/pull/3023) | merged | model: Minicpmo | `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/managers/image_processors/minicpmv.py` |
| 2025-03-31 | [#4754](https://github.com/sgl-project/sglang/pull/4754) | merged | refactor: multimodal data | `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py` |
| 2025-04-08 | [#4686](https://github.com/sgl-project/sglang/pull/4686) | merged | Fix loading KV quantization scale; Enable modelopt kv cache | `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py` |
| 2025-04-17 | [#5481](https://github.com/sgl-project/sglang/pull/5481) | merged | Deprecate disable-mla | `python/sglang/srt/models/minicpm3.py` |
| 2025-04-21 | [#4859](https://github.com/sgl-project/sglang/pull/4859) | merged | Fix one more issue reported by torchfix | `python/sglang/srt/models/minicpmo.py` |
| 2025-04-21 | [#5319](https://github.com/sgl-project/sglang/pull/5319) | merged | [misc] remove is_cuda_available | `python/sglang/srt/models/minicpm3.py` |
| 2025-04-24 | [#5349](https://github.com/sgl-project/sglang/pull/5349) | merged | vlm: enable radix cache for qwen-vl models | `python/sglang/srt/models/minicpmo.py` |
| 2025-05-08 | [#5764](https://github.com/sgl-project/sglang/pull/5764) | merged | [Feature] Add FlashAttention3 as a backend for VisionAttention | `python/sglang/srt/models/minicpmv.py` |
| 2025-05-18 | [#6187](https://github.com/sgl-project/sglang/pull/6187) | merged | refactor: minor refactors regarding multimodal processing | `python/sglang/srt/models/minicpmo.py` |
| 2025-05-23 | [#6355](https://github.com/sgl-project/sglang/pull/6355) | merged | [VLM] Support chunk prefill for VLM | `python/sglang/srt/models/minicpmo.py` |
| 2025-05-25 | [#6494](https://github.com/sgl-project/sglang/pull/6494) | merged | Support Phi-4 Multi-Modal (text + vision only) | `python/sglang/srt/models/minicpmv.py` |
| 2025-05-27 | [#6603](https://github.com/sgl-project/sglang/pull/6603) | merged | follow-up: move Idefics2 to a shared location to eliminate unexpected dependency. | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py` |
| 2025-06-27 | [#7581](https://github.com/sgl-project/sglang/pull/7581) | merged | Move multimodal processors into a separate folder | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2025-06-28 | [#7612](https://github.com/sgl-project/sglang/pull/7612) | merged | Fix: Minicpm | `python/sglang/srt/models/minicpmo.py` |
| 2025-07-01 | [#7629](https://github.com/sgl-project/sglang/pull/7629) | merged | Refactor mm processors and Enable mixed modality processing | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2025-07-10 | [#5888](https://github.com/sgl-project/sglang/pull/5888) | merged | vlm: support video as an input modality | `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py` |
| 2025-07-15 | [#8022](https://github.com/sgl-project/sglang/pull/8022) | merged | fix: remove redundant rotary embedding cache recomputation in MiniCPM | `python/sglang/srt/models/minicpm.py` |
| 2025-07-17 | [#8075](https://github.com/sgl-project/sglang/pull/8075) | merged | refactor: unify names of the feature field of MultimodalDataItem | `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/models/minicpmv.py` |
| 2025-07-18 | [#7924](https://github.com/sgl-project/sglang/pull/7924) | merged | refactor: simply MultimodalTokens logic | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2025-07-21 | [#8107](https://github.com/sgl-project/sglang/pull/8107) | merged | [Refactor] simplify multimodal data processing | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2025-07-26 | [#6003](https://github.com/sgl-project/sglang/pull/6003) | merged | vlm: optimize tensor transport | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2025-07-28 | [#8416](https://github.com/sgl-project/sglang/pull/8416) | merged | chore: bump transformer to 4.54.0 | `python/sglang/srt/models/minicpmo.py` |
| 2025-08-15 | [#8849](https://github.com/sgl-project/sglang/pull/8849) | merged | [6/N] MoE Refactor: Cleanup MoE-related configs | `python/sglang/srt/models/minicpm3.py` |
| 2025-09-02 | [#8747](https://github.com/sgl-project/sglang/pull/8747) | merged | [model] support MiniCPM-V 4.0 | `python/sglang/srt/models/minicpmv.py` |
| 2025-10-12 | [#11479](https://github.com/sgl-project/sglang/pull/11479) | merged | [chore][2/N] Avoid using default mutable parameters | `python/sglang/srt/models/minicpmo.py` |
| 2025-10-17 | [#11685](https://github.com/sgl-project/sglang/pull/11685) | merged | [Lint] Add `python/sglang` to ruff F401 checks and remove unused imports in files | `python/sglang/srt/models/minicpmo.py` |
| 2025-12-20 | [#14091](https://github.com/sgl-project/sglang/pull/14091) | merged | vlm: Refactor engine vlm params and support precessor output as input | `python/sglang/srt/models/minicpmo.py` |
| 2025-12-26 | [#14644](https://github.com/sgl-project/sglang/pull/14644) | merged | [VLM] Refactor load_mm_data to improve performance | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2025-12-26 | [#15911](https://github.com/sgl-project/sglang/pull/15911) | merged | Revert "[VLM] Refactor load_mm_data to improve performance" | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2026-01-18 | [#16152](https://github.com/sgl-project/sglang/pull/16152) | merged | [VLM][Reland] Refactor load_mm_data to improve performance | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2026-01-24 | [#16866](https://github.com/sgl-project/sglang/pull/16866) | merged | [NPU]support model MiniCPM3-4B for npu | `python/sglang/srt/models/minicpm3.py` |
| 2026-02-01 | [#9610](https://github.com/sgl-project/sglang/pull/9610) | merged | [model] Support MiniCPM-V 4.5 | `python/sglang/srt/models/minicpmv.py` |
| 2026-03-02 | [#16331](https://github.com/sgl-project/sglang/pull/16331) | merged | Piecewise Cuda Graph set default | `python/sglang/srt/models/minicpm3.py` |
| 2026-03-04 | [#19614](https://github.com/sgl-project/sglang/pull/19614) | merged | [vlm][minicpm] support input formats of processor output and embedding | `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py` |
| 2026-03-13 | [#20476](https://github.com/sgl-project/sglang/pull/20476) | merged | Fix chunked prefill and KV cache leaks for streaming sessions | `test/registered/sessions/test_streaming_session_leak.py`, `python/sglang/srt/mem_cache/session_aware_cache.py`, `python/sglang/srt/mem_cache/memory_pool.py` |
| 2026-03-18 | [#17784](https://github.com/sgl-project/sglang/pull/17784) | merged | Upgrade transformers==5.3.0 | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2026-03-26 | [#21135](https://github.com/sgl-project/sglang/pull/21135) | merged | fix: use get_rope_config() to support models without rope_parameters | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2026-03-29 | [#19749](https://github.com/sgl-project/sglang/pull/19749) | merged | [Feature] Optimizations for JPEG input on NVIDIA GPU | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2026-04-03 | [#21899](https://github.com/sgl-project/sglang/pull/21899) | merged | [VLM] Enable per-image MM splitting by default and remove MULTI_IMAGES modality | `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/models/minicpmv.py` |
| 2026-04-03 | [#21738](https://github.com/sgl-project/sglang/pull/21738) | merged | refactor: replace mm_inputs dict with MultimodalProcessorOutput | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2026-05-10 | [#24855](https://github.com/sgl-project/sglang/pull/24855) | merged | [Model] Add MiniCPM-V 4.6 support | `python/sglang/srt/multimodal/processors/minicpmv4_6.py`, `python/sglang/srt/models/minicpmv_vit.py`, `python/sglang/srt/models/minicpmv.py` |
| 2026-05-22 | [#24751](https://github.com/sgl-project/sglang/pull/24751) | merged | fix(mm): make multimodal data loading non-blocking to prevent health check stalls | `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/multimodal/processors/minicpmv4_6.py` |
| 2026-05-22 | [#25600](https://github.com/sgl-project/sglang/pull/25600) | merged | Add MiniCPM5 tool call parser for XML-style function calls | `python/sglang/srt/function_call/minicpm5_detector.py`, `test/registered/unit/function_call/test_minicpm5_detector.py` |
| 2026-05-29 | [#26257](https://github.com/sgl-project/sglang/pull/26257) | merged | [XPU] Fix Device Assignment | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2026-06-30 | [#29393](https://github.com/sgl-project/sglang/pull/29393) | merged | [Deps] Bump transformers to 5.12.1 | `python/sglang/srt/models/minicpmo.py` |
| 2026-07-18 | [#24013](https://github.com/sgl-project/sglang/pull/24013) | merged | [VLM] Batch cross-request ViT encoding and reuse attention metadata | `python/sglang/srt/models/minicpmv_vit.py` |
| 2026-07-21 | [#31202](https://github.com/sgl-project/sglang/pull/31202) | merged | Delete sgl-kernel AOT `bmm_fp8`, use `flashinfer.bmm_fp8` | `python/sglang/srt/models/minicpm3.py` |
| 2026-07-28 | [#28370](https://github.com/sgl-project/sglang/pull/28370) | merged | Fix invalid escape warnings in tool parsers | `python/sglang/srt/function_call/minicpm5_detector.py` |
| 2026-08-01 | [#31952](https://github.com/sgl-project/sglang/pull/31952) | merged | Add pr tests | `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` |
| 2026-08-03 | [#32123](https://github.com/sgl-project/sglang/pull/32123) | merged | [Docs] Rename docs_new/ to docs/ | `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/src/snippets/autoregressive/minicpm-v-4_6-deployment.jsx`, `python/sglang/lang/api.py` |
| 2026-08-08 | [#33889](https://github.com/sgl-project/sglang/pull/33889) | merged | moe: the shared-experts-fusion decision is a per-runner value the loader installs | `python/sglang/srt/models/minicpmv.py` |
| 2026-08-18 | [#33685](https://github.com/sgl-project/sglang/pull/33685) | merged | [NPU CI] Reorganize test output/log directory structure with workflow context | `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` |
| 2026-08-24 | [#30360](https://github.com/sgl-project/sglang/pull/30360) | merged | [Feature] Add MiniCPM-SALA support | `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/layers/attention/minicpm/sparse_utils.py`, `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py` |
| 2026-08-24 | [#36178](https://github.com/sgl-project/sglang/pull/36178) | merged | [Fix] Keep the MiniCPM-SALA config reads visible to the resolution ratchets | `python/sglang/srt/layers/attention/minicpm/backend.py` |
| 2026-08-27 | [#35342](https://github.com/sgl-project/sglang/pull/35342) | merged | [VLM] Route every multimodal processor through the worker pool's call site | `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2026-08-28 | [#36626](https://github.com/sgl-project/sglang/pull/36626) | merged | [Fix] Resolve tool argument types through top-level anyOf/oneOf/allOf | `python/sglang/srt/function_call/minicpm5_detector.py` |
| 2026-08-28 | [#36704](https://github.com/sgl-project/sglang/pull/36704) | merged | Refactor JIT kernel and expert-pack directory layout | `python/sglang/srt/layers/attention/minicpm/backend.py` |
| 2026-08-30 | [#36982](https://github.com/sgl-project/sglang/pull/36982) | merged | [mem_cache] Move `cache_protected_len` and `swa_evict_floor` into `ReqKvInfo` | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/session/streaming_session.py`, `python/sglang/srt/managers/schedule_batch.py` |
| 2026-08-30 | [#37078](https://github.com/sgl-project/sglang/pull/37078) | merged | [mem_cache] Move `kv_committed_len` into `ReqKvInfo` | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/managers/schedule_batch.py`, `python/sglang/srt/session/streaming_session.py` |
| 2026-08-30 | [#37086](https://github.com/sgl-project/sglang/pull/37086) | merged | [Config] Round 5.1: the published-side readers ask the bags, and a platform fact gets one address | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/trtllm_mha_backend.py`, `python/sglang/srt/layers/attention/minicpm/backend.py` |
| 2026-08-30 | [#37087](https://github.com/sgl-project/sglang/pull/37087) | merged | [Config] Round 5.2: the per-model declarations get their own modules | `python/sglang/srt/arg_groups/model_overrides/minicpm.py`, `python/sglang/srt/arg_groups/model_overrides/minicpmv.py` |
| 2026-08-30 | [#37094](https://github.com/sgl-project/sglang/pull/37094) | merged | [mem_cache] Move `req_pool_idx` into `ReqKvInfo` | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/managers/hisparse_coordinator.py`, `python/sglang/srt/session/streaming_session.py` |
| 2026-08-31 | [#37167](https://github.com/sgl-project/sglang/pull/37167) | merged | [mem_cache] Make release, row-reuse asserts, and presence checks read the KV record | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/mem_cache/memory_pool.py`, `python/sglang/srt/disaggregation/decode.py` |
| 2026-09-01 | [#36721](https://github.com/sgl-project/sglang/pull/36721) | merged | [mem_cache] Add `free_kv_row` to release a request's kv row by row range | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/mem_cache/common.py`, `python/sglang/srt/mem_cache/swa_radix_cache.py` |
| 2026-09-02 | [#37146](https://github.com/sgl-project/sglang/pull/37146) | merged | [PD] Optimize paged allocator free-list release | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/mem_cache/allocator/paged.py`, `python/sglang/srt/managers/scheduler_components/invariant_checker.py` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/layers/attention/flashinfer_backend.py`, `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/attention/xpu_backend.py` |
| 2026-09-04 | [#37636](https://github.com/sgl-project/sglang/pull/37636) | merged | [Metrics] Export scheduler stage wall time | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/observability/scheduler_stage_metrics.py`, `python/sglang/srt/managers/scheduler.py` |
| 2026-09-07 | [#38238](https://github.com/sgl-project/sglang/pull/38238) | merged | chore: update CI test est_time values | `test/registered/unit/layers/test_minicpm_sparse_cache.py` |
| 2026-09-07 | [#38049](https://github.com/sgl-project/sglang/pull/38049) | merged | [Config] Round 6.4: the runtime reads the bags, not the record | `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/attention/triton_backend.py`, `python/sglang/srt/layers/attention/minicpm/backend.py` |
| 2026-09-07 | [#38113](https://github.com/sgl-project/sglang/pull/38113) | merged | [Config] Round 6.5: a namespace declares what it derives, next to what it derives it from | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/model_executor/model_runner_components/load_model_utils.py` |
| 2026-09-07 | [#37436](https://github.com/sgl-project/sglang/pull/37436) | merged | [Test] Consolidate test cleanup and CI taxonomy (net -11.4K lines) | `python/sglang/srt/arg_groups/model_overrides/minicpm.py` |
| 2026-09-07 | [#38295](https://github.com/sgl-project/sglang/pull/38295) | merged | Add MiniCPM5-2B cookbook | `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` |
| 2026-09-08 | [#38375](https://github.com/sgl-project/sglang/pull/38375) | merged | [Config] Retire get_global_server_args, and clear the deprecated flags that have a replacement | `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `python/sglang/srt/layers/moe/mega_moe.py` |
| 2026-09-10 | [#38404](https://github.com/sgl-project/sglang/pull/38404) | merged | [Deps] Retire the CUDA 12 lane | `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `python/sglang/kernels/aot/rename_wheels.sh`, `python/sglang/kernels/aot/python/sgl_kernel/load_utils.py` |
| 2026-09-22 | [#40357](https://github.com/sgl-project/sglang/pull/40357) | merged | [MM] Keep scheduler padding in packed token arrays | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py` |
| 2026-09-23 | [#40971](https://github.com/sgl-project/sglang/pull/40971) | merged | [Refactor] Trim server configuration and runtime context comments | `python/sglang/srt/arg_groups/model_overrides/minicpm.py`, `python/sglang/srt/arg_groups/model_overrides/minicpmv.py` |
| 2026-09-26 | [#41243](https://github.com/sgl-project/sglang/pull/41243) | merged | [Refactor] Restore logical kernel groups and test organization | `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/layers/communication/__init__.py`, `python/sglang/kernels/ops/gemm/__init__.py` |
| 2026-09-30 | [#41818](https://github.com/sgl-project/sglang/pull/41818) | merged | [Feature] Add --attn-dp-size and deprecate --enable-dp-attention | `python/sglang/srt/arg_groups/model_overrides/minicpm.py` |
| 2026-10-03 | [#42295](https://github.com/sgl-project/sglang/pull/42295) | merged | [Session] Run streaming sessions only on `UnifiedRadixCache`; reject unverified tree caches | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/session/streaming_session.py`, `python/sglang/srt/mem_cache/registry.py` |
| 2026-10-03 | [#42354](https://github.com/sgl-project/sglang/pull/42354) | merged | [mem_cache] Run mamba models on `UnifiedRadixCache` when the radix cache is disabled | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/hardware_backend/mlx/kv_cache/auxiliary_state.py`, `python/sglang/srt/mem_cache/registry.py` |
| 2026-10-05 | [#42539](https://github.com/sgl-project/sglang/pull/42539) | merged | [Session] Count streaming session KV by owner in pool accounting | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/managers/scheduler_components/invariant_checker.py`, `python/sglang/srt/session/streaming_session.py` |
| 2026-10-06 | [#42686](https://github.com/sgl-project/sglang/pull/42686) | merged | [mem_cache] Hold a request's tree lock as one `TreeLock` | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/mem_cache/unified_radix_cache.py`, `python/sglang/srt/session/streaming_session.py` |
| 2026-10-07 | [#42588](https://github.com/sgl-project/sglang/pull/42588) | merged | [Refactor] Retain process groups in parallel linear layers | `python/sglang/srt/models/minicpm.py` |
| 2026-10-13 | [#43829](https://github.com/sgl-project/sglang/pull/43829) | merged | docs: add MiniCPM-V 4.7 cookbook | `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` |
| 2026-10-16 | [#41993](https://github.com/sgl-project/sglang/pull/41993) | merged | [Feat] MiniCPM-V-4.7: add model support | `python/sglang/srt/multimodal/processors/minicpmv4_7.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpmv4_6.py` |
| 2026-10-16 | [#44310](https://github.com/sgl-project/sglang/pull/44310) | merged | [Doc] cookbook: refresh MiniCPM-V 4.7 DSPARK benchmarks at the final model PR head | `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` |
| 2026-10-17 | [#44845](https://github.com/sgl-project/sglang/pull/44845) | merged | [Refactor] multimodal: Replace padding strategies with helpers | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py` |
| 2026-10-20 | [#45112](https://github.com/sgl-project/sglang/pull/45112) | merged | [Refactor] kernels: Regroup operators by computation and dissolve ops/muse_spark | `python/sglang/srt/layers/attention/minicpm/attention_adapter.py` |
| 2026-10-26 | [#46481](https://github.com/sgl-project/sglang/pull/46481) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/layers/test_minicpm_sparse_cache.py` |
| 2026-10-28 | [#46980](https://github.com/sgl-project/sglang/pull/46980) | merged | [Refactor] mem-cache: Centralize recurrent state ownership and access | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/qwen4_exp.py` |
| 2026-10-28 | [#46989](https://github.com/sgl-project/sglang/pull/46989) | merged | [Refactor] kv-cache: Share storage interfaces across runtime consumers | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/mem_cache/static_kv_storage.py`, `python/sglang/srt/disaggregation/utils.py` |
| 2026-10-28 | [#46990](https://github.com/sgl-project/sglang/pull/46990) | merged | [Refactor] attention: Use typed KV views and shared layer routing | `python/sglang/srt/layers/attention/flashinfer_backend.py`, `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/triton_backend.py` |
| 2026-10-29 | [#45434](https://github.com/sgl-project/sglang/pull/45434) | merged | [Feat] cp: Add KV layout hooks and padded storage accounting | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/layers/cp/utils.py`, `python/sglang/srt/layers/cp/base.py` |
| 2026-10-30 | [#47300](https://github.com/sgl-project/sglang/pull/47300) | merged | [Fix] TensorMatcher: keep symbol device/dtype options; use kDLGPU aliases | `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` |
| 2026-11-02 | [#43903](https://github.com/sgl-project/sglang/pull/43903) | merged | [Refactor] scheduler: Hold a launched prefill in one list until its next holder takes it | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/managers/scheduler_components/running_reqs.py`, `python/sglang/srt/managers/scheduler.py` |
| 2026-11-02 | [#47731](https://github.com/sgl-project/sglang/pull/47731) | merged | [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler | `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2026-11-03 | [#43906](https://github.com/sgl-project/sglang/pull/43906) | merged | [Fix] scheduler: Tell a step's middle chunk from the batch's chunked request, not a per-request counter | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/managers/scheduler_components/batch_result_processor.py`, `python/sglang/srt/managers/scheduler.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `python/sglang/srt/models/minicpmv.py`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` |
| 2026-11-03 | [#48087](https://github.com/sgl-project/sglang/pull/48087) | merged | [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch | `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py` |
| 2026-11-05 | [#48053](https://github.com/sgl-project/sglang/pull/48053) | merged | [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small | `test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` |
| 2026-11-06 | [#48758](https://github.com/sgl-project/sglang/pull/48758) | merged | [Refactor] utils: Move domain-dependent modules out of `srt.utils` | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmv_vit.py` |
| 2026-11-06 | [#44399](https://github.com/sgl-project/sglang/pull/44399) | merged | [Feat] gemma4: per-layer attention backend | `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/hardware_backend/sail/attention/flashattention_backend.py` |
| 2026-11-07 | [#48997](https://github.com/sgl-project/sglang/pull/48997) | merged | [Feat] scheduler: Run the state checks in the PD and PP loops and after a flush | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/managers/scheduler_components/invariant_checker.py`, `python/sglang/srt/managers/scheduler_components/state_check.py` |
| 2026-11-10 | [#49300](https://github.com/sgl-project/sglang/pull/49300) | merged | [Refactor] mem_cache: Ask unified memory every capacity question as a demand | `python/sglang/srt/arg_groups/model_overrides/minicpm.py` |
| 2026-11-13 | [#49189](https://github.com/sgl-project/sglang/pull/49189) | merged | [Refactor] cleanup: Prune dead code and env vars, fix silent failures found by the code-cleanup skill | `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py` |
| 2026-11-17 | [#50874](https://github.com/sgl-project/sglang/pull/50874) | merged | [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check | `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py`, `.github/workflows/pr-test-multimodal-gen.yml` |
| 2026-11-18 | [#51074](https://github.com/sgl-project/sglang/pull/51074) | merged | [Refactor] server_args: Remove deprecated flags, choice values and environment variables | `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `python/sglang/srt/entrypoints/http_server.py`, `python/sglang/srt/layers/attention/attention_registry.py` |
| 2026-11-18 | [#50805](https://github.com/sgl-project/sglang/pull/50805) | merged | [Refactor] kernels: Fix silent failures and prune dead code in the kernels package (3/4) | `python/sglang/kernels/ops/attention/cute_utils/__init__.py`, `python/sglang/kernels/ops/attention/minicpm_sala/__init__.py`, `python/sglang/kernels/ops/attention/dsa/__init__.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json`, `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-1B.json`, `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-FP8.json` |
| 2026-11-24 | [#51951](https://github.com/sgl-project/sglang/pull/51951) | merged | [Doc] cookbook: Use one hardware id, rtxpro6000, for the RTX PRO 6000 | `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json` |
| 2026-11-25 | [#50804](https://github.com/sgl-project/sglang/pull/50804) | merged | [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4) | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py`, `test/registered/unit/models/test_minicpmv.py` |
| 2026-11-25 | [#53185](https://github.com/sgl-project/sglang/pull/53185) | merged | [Fix] attention: Size per-request tables from the req_to_token row width | `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`, `python/sglang/srt/layers/attention/aiter_backend.py` |
| 2026-11-26 | [#53249](https://github.com/sgl-project/sglang/pull/53249) | merged | [Refactor] mem_cache: Own the req_to_token row width on the pool as row_width | `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/layers/attention/flashinfer_backend.py` |
| 2026-11-26 | [#53314](https://github.com/sgl-project/sglang/pull/53314) | merged | [Refactor] attention: Derive each backend's KV table bounds once from the pool | `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/layers/attention/xpu_backend.py` |
| 2026-11-27 | [#53348](https://github.com/sgl-project/sglang/pull/53348) | merged | [Fix] attention: Size the remaining KV row bounds by the req_to_token row width | `python/sglang/srt/layers/attention/minicpm/sparse_utils.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/triton_backend.py` |
| 2026-11-27 | [#51524](https://github.com/sgl-project/sglang/pull/51524) | merged | [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does | `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` |
| 2026-11-28 | [#50787](https://github.com/sgl-project/sglang/pull/50787) | merged | [Fix] jit: Correctness and host-check fixes across JIT CUDA kernels | `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` |
| 2026-11-30 | [#53964](https://github.com/sgl-project/sglang/pull/53964) | merged | [Test] unit: Trim the per-commit CPU unit suite to high-signal tests | `test/registered/unit/layers/test_minicpm_sparse_cache.py` |
| 2026-11-30 | [#52071](https://github.com/sgl-project/sglang/pull/52071) | merged | [Feat] minicpm5: Add MiniCPM5-15B-A2.5B support | `python/sglang/srt/models/minicpm5.py`, `python/sglang/srt/configs/minicpm5.py` |
| 2026-11-30 | [#54065](https://github.com/sgl-project/sglang/pull/54065) | merged | [Refactor] scheduler: Move Req into managers/req.py | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/model_executor/model_runner_components/ngram_embedding_manager.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` |
| 2026-11-30 | [#50277](https://github.com/sgl-project/sglang/pull/50277) | merged | [Fix] minicpmv: Set loader attributes such as shared_experts_config on the inner model | `python/sglang/srt/models/minicpmv.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` |
| 2026-12-03 | [#52072](https://github.com/sgl-project/sglang/pull/52072) | merged | [Fix] minicpm5: Recover XML calls and preserve Responses tools | `python/sglang/srt/function_call/minicpm5_detector.py`, `test/registered/unit/function_call/test_minicpm5_detector.py`, `python/sglang/srt/entrypoints/openai/responses_tools/minicpm.py` |
| 2026-12-03 | [#54331](https://github.com/sgl-project/sglang/pull/54331) | merged | [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change | `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py` |
| 2026-12-04 | [#49863](https://github.com/sgl-project/sglang/pull/49863) | merged | [Refactor] scheduler: Give the PD queues and preemption the retirer explicitly, and read the PD role from config | `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/disaggregation/decode.py` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_minicpm5_detector.py`, `test/registered/unit/layers/test_minicpm_sparse_cache.py` |
| 2026-12-06 | [#55790](https://github.com/sgl-project/sglang/pull/55790) | merged | [Refactor] qwen: Decide shared-expert fusion once per model | `python/sglang/srt/models/minicpmv.py` |
| 2026-12-07 | [#55847](https://github.com/sgl-project/sglang/pull/55847) | merged | [Refactor] aiter: Decide whether AITER is on in one use_aiter() helper | `python/sglang/srt/models/minicpm5.py` |
| 2026-12-07 | [#55849](https://github.com/sgl-project/sglang/pull/55849) | merged | [Fix] minicpmv: Fix MiniCPM-V 4.5 Resampler4_5 2D pos_embed swap and chat template enable_thinking handling | `test/registered/unit/models/test_minicpmv_resampler.py`, `python/sglang/srt/models/minicpmv.py` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/minicpmv.py` |
| 2026-12-10 | [#56374](https://github.com/sgl-project/sglang/pull/56374) | merged | [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for LLaDA-2.1, Intern-S2-Mobius, MiniCPM5-2B, and LFM3 | `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` |
| 2026-12-12 | [#57391](https://github.com/sgl-project/sglang/pull/57391) | merged | [Refactor] benchmark: Rename the three entries and remove `offline_throughput` | `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` |
| 2026-12-13 | [#54831](https://github.com/sgl-project/sglang/pull/54831) | merged | [Doc] cookbook: Reorganize sidebar and add interactive model directory | `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/src/snippets/configs/openbmb/minicpm-v-4_6.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx` |
| 2026-12-18 | [#59225](https://github.com/sgl-project/sglang/pull/59225) | merged | [Doc] docs: Polish site-wide layout, accessibility, icons, and configs | `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpmv.py` |
| 2026-12-22 | [#60237](https://github.com/sgl-project/sglang/pull/60237) | merged | [Fix] multimodal: Fix MiniCPM-V 4.6/4.7 video preprocessing CUDA/CPU device mismatch | `python/sglang/srt/multimodal/processors/minicpmv4_6.py` |
| 2026-12-24 | [#60271](https://github.com/sgl-project/sglang/pull/60271) | merged | [Refactor] env: Remove redundant runtime switches and unused private arguments | `python/sglang/srt/arg_groups/model_overrides/minicpm.py` |
| 2026-12-24 | [#61279](https://github.com/sgl-project/sglang/pull/61279) | merged | [Doc] docs: Migrate python -m sglang.launch_server examples to sglang serve | `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` |

## 逐 PR diff 审计卡

### PR #602 - add minicpm support

- 链接: https://github.com/sgl-project/sglang/pull/602
- 状态/时间: merged / 2024-07-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `710f614ebe26`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+373/-0，可读 patch 374 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` added +373/-0 (373 lines); hunks: -0,0 +1,373; symbols: MiniCPMMLP, __init__, forward, MiniCPMAttention，涉及 `MiniCPMMLP, __init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` added +373/-0 (373 lines); hunks: -0,0 +1,373; symbols: MiniCPMMLP, __init__, forward, MiniCPMAttention
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -0,0 +1,373 @@
+"""Inference-only MiniCPM model compatible with HuggingFace weights."""
+import math
+from typing import Any, Dict, Iterable, Optional, Tuple
+import torch
+from torch import nn
+from vllm.config import CacheConfig
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` added +373/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #619 - Optimize mem indices mangement

- 链接: https://github.com/sgl-project/sglang/pull/619
- 状态/时间: merged / 2024-07-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `564a898ad975`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+254/-181，可读 patch 922 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-8 (9 lines); hunks: -5,12 +5,9; -31,7 +28,6; symbols: MiniCPMMLP, __init__, forward, MiniCPMAttention，涉及 `MiniCPMMLP, __init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-8 (9 lines); hunks: -5,12 +5,9; -31,7 +28,6; symbols: MiniCPMMLP, __init__, forward, MiniCPMAttention
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -5,12 +5,9 @@
@@ -31,7 +28,6 @@
@@ -67,7 +63,6 @@ def forward(self, x):
@@ -152,7 +147,6 @@ def forward(
@@ -217,7 +211,6 @@ def forward(
@@ -274,7 +267,7 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #628 - Fix model forward grad

- 链接: https://github.com/sgl-project/sglang/pull/628
- 状态/时间: merged / 2024-07-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `c9ee3d355971`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+14/-0，可读 patch 112 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-0 (1 lines); hunks: -283,6 +283,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-0 (1 lines); hunks: -283,6 +283,7 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -283,6 +283,7 @@ def __init__(
+    @torch.no_grad()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #790 - chore: add copyright for srt

- 链接: https://github.com/sgl-project/sglang/pull/790
- 状态/时间: merged / 2024-07-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `dd7e8b9421f3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 61 个文件，+915/-0，可读 patch 1159 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +15/-0 (15 lines); hunks: -1,3 +1,18。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +15/-0 (15 lines); hunks: -1,3 +1,18
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -1,3 +1,18 @@
+"""
+Copyright 2023-2024 SGLang Team
+Licensed under the Apache License, Version 2.0 (the "License");
+you may not use this file except in compliance with the License.
+You may obtain a copy of the License at
+    http://www.apache.org/licenses/LICENSE-2.0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +15/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #807 - Code structure refactor

- 链接: https://github.com/sgl-project/sglang/pull/807
- 状态/时间: merged / 2024-07-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `cdcbde5fc315`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 41 个文件，+105/-104，可读 patch 588 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7; symbols: MiniCPMMLP，涉及 `MiniCPMMLP`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7; symbols: MiniCPMMLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -39,7 +39,7 @@
-from sglang.srt.managers.controller.model_runner import InputMetadata
+from sglang.srt.model_executor.model_runner import InputMetadata
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #953 - Organize code (rename, movement)

- 链接: https://github.com/sgl-project/sglang/pull/953
- 状态/时间: merged / 2024-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `87e8c090e910`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+304/-289，可读 patch 938 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7; symbols: MiniCPMMLP，涉及 `MiniCPMMLP`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7; symbols: MiniCPMMLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -39,7 +39,7 @@
-from sglang.srt.model_executor.model_runner import InputMetadata
+from sglang.srt.model_executor.forward_batch_info import InputMetadata
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1057 - feat: replace all rmsnorm and silu

- 链接: https://github.com/sgl-project/sglang/pull/1057
- 状态/时间: merged / 2024-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `6a38efa8342e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+20/-20，可读 patch 225 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +2/-2 (4 lines); hunks: -22,8 +22,6; -37,6 +35,8。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +2/-2 (4 lines); hunks: -22,8 +22,6; -37,6 +35,8
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -22,8 +22,6 @@
-from vllm.model_executor.layers.activation import SiluAndMul
-from vllm.model_executor.layers.layernorm import RMSNorm
@@ -37,6 +35,8 @@
+from sglang.srt.layers.activation import SiluAndMul
+from sglang.srt.layers.layernorm import RMSNorm
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1201 - Move sampler into CUDA graph

- 链接: https://github.com/sgl-project/sglang/pull/1201
- 状态/时间: merged / 2024-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `75ce37f40139`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+336/-110，可读 patch 1208 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +5/-1 (6 lines); hunks: -39,6 +39,7; -297,6 +298,7 @@ def __init__(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +5/-1 (6 lines); hunks: -39,6 +39,7; -297,6 +298,7 @@ def __init__(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -39,6 +39,7 @@
+from sglang.srt.layers.sampler import Sampler
@@ -297,6 +298,7 @@ def __init__(
+        self.sampler = Sampler()
@@ -314,9 +316,11 @@ def forward(
-        return self.logits_processor(
+        logits_output = self.logits_processor(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1242 - hotfix: revert sampler CUDA Graph

- 链接: https://github.com/sgl-project/sglang/pull/1242
- 状态/时间: merged / 2024-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `f25f4dfde5af`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+119/-348，可读 patch 1262 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-5 (6 lines); hunks: -39,7 +39,6; -298,7 +297,6 @@ def __init__(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-5 (6 lines); hunks: -39,7 +39,6; -298,7 +297,6 @@ def __init__(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -39,7 +39,6 @@
-from sglang.srt.layers.sampler import Sampler
@@ -298,7 +297,6 @@ def __init__(
-        self.sampler = Sampler()
@@ -316,11 +314,9 @@ def forward(
-        logits_output = self.logits_processor(
+        return self.logits_processor(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1253 - Sampler cudagraph

- 链接: https://github.com/sgl-project/sglang/pull/1253
- 状态/时间: merged / 2024-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `381dd57bd69f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+342/-116，可读 patch 1223 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +5/-1 (6 lines); hunks: -39,6 +39,7; -297,6 +298,7 @@ def __init__(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +5/-1 (6 lines); hunks: -39,6 +39,7; -297,6 +298,7 @@ def __init__(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -39,6 +39,7 @@
+from sglang.srt.layers.sampler import Sampler
@@ -297,6 +298,7 @@ def __init__(
+        self.sampler = Sampler()
@@ -314,9 +316,11 @@ def forward(
-        return self.logits_processor(
+        logits_output = self.logits_processor(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1371 - Support MiniCPM3

- 链接: https://github.com/sgl-project/sglang/pull/1371
- 状态/时间: merged / 2024-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `e72275cf7f6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+683/-2，可读 patch 723 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` added +669/-0 (669 lines); hunks: -0,0 +1,669; symbols: MiniCPM3MLP, __init__, forward, input_to_float8，涉及 `MiniCPM3MLP, __init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` added +669/-0 (669 lines); hunks: -0,0 +1,669; symbols: MiniCPM3MLP, __init__, forward, input_to_float8
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -0,0 +1,669 @@
+"""
+Copyright 2023-2024 SGLang Team
+Licensed under the Apache License, Version 2.0 (the "License");
+you may not use this file except in compliance with the License.
+You may obtain a copy of the License at
+    http://www.apache.org/licenses/LICENSE-2.0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` added +669/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1392 - Optimize conflicts between CUDA graph and vocab mask tensors

- 链接: https://github.com/sgl-project/sglang/pull/1392
- 状态/时间: merged / 2024-09-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `70b680298219`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 32 个文件，+103/-224，可读 patch 1062 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-5 (6 lines); hunks: -39,7 +39,6; -298,7 +297,6 @@ def __init__(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`；`python/sglang/srt/models/minicpm3.py` modified +1/-5 (6 lines); hunks: -42,7 +42,6; -572,7 +571,6 @@ def __init__(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-5 (6 lines); hunks: -39,7 +39,6; -298,7 +297,6 @@ def __init__(; symbols: __init__, forward, load_weights
  - `python/sglang/srt/models/minicpm3.py` modified +1/-5 (6 lines); hunks: -42,7 +42,6; -572,7 +571,6 @@ def __init__(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -39,7 +39,6 @@
-from sglang.srt.layers.sampler import Sampler
@@ -298,7 +297,6 @@ def __init__(
-        self.sampler = Sampler()
@@ -316,11 +314,9 @@ def forward(
-        logits_output = self.logits_processor(
+        return self.logits_processor(
diff -- python/sglang/srt/models/minicpm3.py
@@ -42,7 +42,6 @@
-from sglang.srt.layers.sampler import Sampler
@@ -572,7 +571,6 @@ def __init__(
-        self.sampler = Sampler()
@@ -590,11 +588,9 @@ def forward(
-        logits_output = self.logits_processor(
+        return self.logits_processor(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-5; `python/sglang/srt/models/minicpm3.py` modified +1/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1420 - [Feature, Hardware] Enable SGLang on AMD GPUs via PyTorch for ROCm

- 链接: https://github.com/sgl-project/sglang/pull/1420
- 状态/时间: merged / 2024-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `3a6e04185b8d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+104/-24，可读 patch 295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +5/-1 (6 lines); hunks: -19,7 +19,6; -44,6 +43,11; symbols: MiniCPM3MLP，涉及 `MiniCPM3MLP`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +5/-1 (6 lines); hunks: -19,7 +19,6; -44,6 +43,11; symbols: MiniCPM3MLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -19,7 +19,6 @@
-from flashinfer import bmm_fp8
@@ -44,6 +43,11 @@
+from sglang.srt.utils import is_hip
+# ROCm: flashinfer available later
+if not is_hip():
+    from flashinfer import bmm_fp8
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1447 - Enable MLA by default

- 链接: https://github.com/sgl-project/sglang/pull/1447
- 状态/时间: merged / 2024-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `c6b6d2e71b2b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+16/-18，可读 patch 144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -419,7 +419,7 @@ def __init__(; -653,7 +653,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Te...; symbols: __init__, load_weights，涉及 `__init__, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -419,7 +419,7 @@ def __init__(; -653,7 +653,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Te...; symbols: __init__, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -419,7 +419,7 @@ def __init__(
-        if global_server_args_dict["enable_mla"]:
+        if not global_server_args_dict["disable_mla"]:
@@ -653,7 +653,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
-        if global_server_args_dict["enable_mla"]:
+        if not global_server_args_dict["disable_mla"]:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1305 - feat: update linear deps 1/N

- 链接: https://github.com/sgl-project/sglang/pull/1305
- 状态/时间: merged / 2024-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `b4408b0d1667`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+1483/-131，可读 patch 2028 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +6/-6 (12 lines); hunks: -22,12 +22,6; -37,7 +31,13；`python/sglang/srt/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -29,7 +29,6; -40,6 +39,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +6/-6 (12 lines); hunks: -22,12 +22,6; -37,7 +31,13
  - `python/sglang/srt/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -29,7 +29,6; -40,6 +39,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -22,12 +22,6 @@
-from vllm.model_executor.layers.linear import (
-    MergedColumnParallelLinear,
-    QKVParallelLinear,
-    RowParallelLinear,
-)
-from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
diff -- python/sglang/srt/models/minicpm3.py
@@ -29,7 +29,6 @@
-from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
@@ -40,6 +39,7 @@
+from sglang.srt.layers.quantization.base_config import QuantizationConfig
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +6/-6; `python/sglang/srt/models/minicpm3.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1543 - Rename InputMetadata -> ForwardBatch

- 链接: https://github.com/sgl-project/sglang/pull/1543
- 状态/时间: merged / 2024-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `36d5acfca54f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+435/-433，可读 patch 2900 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +12/-12 (24 lines); hunks: -42,7 +42,7; -193,7 +193,7 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/minicpm.py` modified +10/-10 (20 lines); hunks: -39,7 +39,7; -148,15 +148,15 @@ def forward(; symbols: MiniCPMMLP, forward，涉及 `MiniCPMMLP, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +12/-12 (24 lines); hunks: -42,7 +42,7; -193,7 +193,7 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/minicpm.py` modified +10/-10 (20 lines); hunks: -39,7 +39,7; -148,15 +148,15 @@ def forward(; symbols: MiniCPMMLP, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -42,7 +42,7 @@
-from sglang.srt.model_executor.forward_batch_info import InputMetadata
+from sglang.srt.model_executor.forward_batch_info import ForwardBatch
@@ -193,7 +193,7 @@ def forward(
-        input_metadata: InputMetadata,
+        forward_batch: ForwardBatch,
@@ -230,7 +230,7 @@ def forward(
diff -- python/sglang/srt/models/minicpm.py
@@ -39,7 +39,7 @@
-from sglang.srt.model_executor.forward_batch_info import InputMetadata
+from sglang.srt.model_executor.forward_batch_info import ForwardBatch
@@ -148,15 +148,15 @@ def forward(
-        input_metadata: InputMetadata,
+        forward_batch: ForwardBatch,
-        attn_output = self.attn(q, k, v, input_metadata)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +12/-12; `python/sglang/srt/models/minicpm.py` modified +10/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1596 - Use is_flashinfer_available to replace is_hip for flashinfer check

- 链接: https://github.com/sgl-project/sglang/pull/1596
- 状态/时间: merged / 2024-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `6a5b352aaf1e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+29/-28，可读 patch 157 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +2/-3 (5 lines); hunks: -43,10 +43,9。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +2/-3 (5 lines); hunks: -43,10 +43,9
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -43,10 +43,9 @@
-from sglang.srt.utils import is_hip
+from sglang.srt.utils import is_flashinfer_available
-# ROCm: flashinfer available later
-if not is_hip():
+if is_flashinfer_available():
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1658 - [1/N] Remove `CacheConfig` import in all model files

- 链接: https://github.com/sgl-project/sglang/pull/1658
- 状态/时间: merged / 2024-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `56503d9bc93a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+64/-91，可读 patch 792 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +5/-6 (11 lines); hunks: -21,7 +21,6; -108,7 +107,7 @@ def __init__(; symbols: __init__, MiniCPM3Model，涉及 `__init__, MiniCPM3Model`；`python/sglang/srt/models/minicpm.py` modified +1/-2 (3 lines); hunks: -20,7 +20,6; -278,7 +277,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +5/-6 (11 lines); hunks: -21,7 +21,6; -108,7 +107,7 @@ def __init__(; symbols: __init__, MiniCPM3Model
  - `python/sglang/srt/models/minicpm.py` modified +1/-2 (3 lines); hunks: -20,7 +20,6; -278,7 +277,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -21,7 +21,6 @@
-from vllm.config import CacheConfig
@@ -108,7 +107,7 @@ def __init__(
-        cache_config: Optional[CacheConfig] = None,
+        cache_config=None,
@@ -252,7 +251,7 @@ def __init__(
-        cache_config: Optional[CacheConfig] = None,
diff -- python/sglang/srt/models/minicpm.py
@@ -20,7 +20,6 @@
-from vllm.config import CacheConfig
@@ -278,7 +277,7 @@ def __init__(
-        cache_config: Optional[CacheConfig] = None,
+        cache_config=None,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +5/-6; `python/sglang/srt/models/minicpm.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1856 - Update vocab embedding deps and add TP switch

- 链接: https://github.com/sgl-project/sglang/pull/1856
- 状态/时间: merged / 2024-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `16eb33ffe2af`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+602/-101，可读 patch 1112 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +4/-4 (8 lines); hunks: -22,10 +22,6; -38,6 +34,10；`python/sglang/srt/models/minicpm3.py` modified +4/-4 (8 lines); hunks: -29,17 +29,17。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +4/-4 (8 lines); hunks: -22,10 +22,6; -38,6 +34,10
  - `python/sglang/srt/models/minicpm3.py` modified +4/-4 (8 lines); hunks: -29,17 +29,17
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -22,10 +22,6 @@
-from vllm.model_executor.layers.vocab_parallel_embedding import (
-    ParallelLMHead,
-    VocabParallelEmbedding,
-)
@@ -38,6 +34,10 @@
+from sglang.srt.layers.vocab_parallel_embedding import (
diff -- python/sglang/srt/models/minicpm3.py
@@ -29,17 +29,17 @@
-from vllm.model_executor.layers.vocab_parallel_embedding import (
-    ParallelLMHead,
-    VocabParallelEmbedding,
-)
+from sglang.srt.layers.vocab_parallel_embedding import (
+    ParallelLMHead,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +4/-4; `python/sglang/srt/models/minicpm3.py` modified +4/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2077 - docs: fix module docstrings and copyright headers

- 链接: https://github.com/sgl-project/sglang/pull/2077
- 状态/时间: merged / 2024-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `62a4a339ebc1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 83 个文件，+1104/-1212，可读 patch 2766 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +13/-15 (28 lines); hunks: -1,18 +1,16；`python/sglang/srt/models/minicpm3.py` modified +13/-15 (28 lines); hunks: -1,18 +1,16。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +13/-15 (28 lines); hunks: -1,18 +1,16
  - `python/sglang/srt/models/minicpm3.py` modified +13/-15 (28 lines); hunks: -1,18 +1,16
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -1,18 +1,16 @@
-"""
-Copyright 2023-2024 SGLang Team
-Licensed under the Apache License, Version 2.0 (the "License");
-you may not use this file except in compliance with the License.
-You may obtain a copy of the License at
-    http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/minicpm3.py
@@ -1,18 +1,16 @@
-"""
-Copyright 2023-2024 SGLang Team
-Licensed under the Apache License, Version 2.0 (the "License");
-you may not use this file except in compliance with the License.
-You may obtain a copy of the License at
-    http://www.apache.org/licenses/LICENSE-2.0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +13/-15; `python/sglang/srt/models/minicpm3.py` modified +13/-15
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2215 - [FEAT] Support GGUF format

- 链接: https://github.com/sgl-project/sglang/pull/2215
- 状态/时间: merged / 2024-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `883c955489d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 39 个文件，+180/-89，可读 patch 740 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +3/-5 (8 lines); hunks: -308,12 +308,10 @@ def forward(; symbols: forward, load_weights，涉及 `forward, load_weights`；`python/sglang/srt/models/minicpm3.py` modified +3/-5 (8 lines); hunks: -585,12 +585,10 @@ def forward(; symbols: forward, load_weights，涉及 `forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +3/-5 (8 lines); hunks: -308,12 +308,10 @@ def forward(; symbols: forward, load_weights
  - `python/sglang/srt/models/minicpm3.py` modified +3/-5 (8 lines); hunks: -585,12 +585,10 @@ def forward(; symbols: forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -308,12 +308,10 @@ def forward(
-            lm_head_weight = self.model.embed_tokens.weight
+            lm_head = self.model.embed_tokens
-            lm_head_weight = self.lm_head.weight
-        return self.logits_processor(
-            input_ids, hidden_states, lm_head_weight, forward_batch
-        )
diff -- python/sglang/srt/models/minicpm3.py
@@ -585,12 +585,10 @@ def forward(
-            lm_head_weight = self.model.embed_tokens.weight
+            lm_head = self.model.embed_tokens
-            lm_head_weight = self.lm_head.weight
-        return self.logits_processor(
-            input_ids, hidden_states, lm_head_weight, forward_batch
-        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +3/-5; `python/sglang/srt/models/minicpm3.py` modified +3/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2285 - Revert "[FEAT] Support GGUF format"

- 链接: https://github.com/sgl-project/sglang/pull/2285
- 状态/时间: merged / 2024-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `7e4c6dd8dac5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 39 个文件，+89/-180，可读 patch 740 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +5/-3 (8 lines); hunks: -308,10 +308,12 @@ def forward(; symbols: forward, load_weights，涉及 `forward, load_weights`；`python/sglang/srt/models/minicpm3.py` modified +5/-3 (8 lines); hunks: -585,10 +585,12 @@ def forward(; symbols: forward, load_weights，涉及 `forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +5/-3 (8 lines); hunks: -308,10 +308,12 @@ def forward(; symbols: forward, load_weights
  - `python/sglang/srt/models/minicpm3.py` modified +5/-3 (8 lines); hunks: -585,10 +585,12 @@ def forward(; symbols: forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -308,10 +308,12 @@ def forward(
-            lm_head = self.model.embed_tokens
+            lm_head_weight = self.model.embed_tokens.weight
-            lm_head = self.lm_head
-        return self.logits_processor(input_ids, hidden_states, lm_head, forward_batch)
+            lm_head_weight = self.lm_head.weight
+        return self.logits_processor(
diff -- python/sglang/srt/models/minicpm3.py
@@ -585,10 +585,12 @@ def forward(
-            lm_head = self.model.embed_tokens
+            lm_head_weight = self.model.embed_tokens.weight
-            lm_head = self.lm_head
-        return self.logits_processor(input_ids, hidden_states, lm_head, forward_batch)
+            lm_head_weight = self.lm_head.weight
+        return self.logits_processor(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +5/-3; `python/sglang/srt/models/minicpm3.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2287 - Revert "Revert "[FEAT] Support GGUF format""

- 链接: https://github.com/sgl-project/sglang/pull/2287
- 状态/时间: merged / 2024-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `4936be8accdf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 41 个文件，+231/-134，可读 patch 868 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +3/-5 (8 lines); hunks: -308,12 +308,10 @@ def forward(; symbols: forward, load_weights，涉及 `forward, load_weights`；`python/sglang/srt/models/minicpm3.py` modified +3/-5 (8 lines); hunks: -585,12 +585,10 @@ def forward(; symbols: forward, load_weights，涉及 `forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +3/-5 (8 lines); hunks: -308,12 +308,10 @@ def forward(; symbols: forward, load_weights
  - `python/sglang/srt/models/minicpm3.py` modified +3/-5 (8 lines); hunks: -585,12 +585,10 @@ def forward(; symbols: forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -308,12 +308,10 @@ def forward(
-            lm_head_weight = self.model.embed_tokens.weight
+            lm_head = self.model.embed_tokens
-            lm_head_weight = self.lm_head.weight
-        return self.logits_processor(
-            input_ids, hidden_states, lm_head_weight, forward_batch
-        )
diff -- python/sglang/srt/models/minicpm3.py
@@ -585,12 +585,10 @@ def forward(
-            lm_head_weight = self.model.embed_tokens.weight
+            lm_head = self.model.embed_tokens
-            lm_head_weight = self.lm_head.weight
-        return self.logits_processor(
-            input_ids, hidden_states, lm_head_weight, forward_batch
-        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +3/-5; `python/sglang/srt/models/minicpm3.py` modified +3/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2318 - Update model_loader deps and qqq quantization deps (#2220)

- 链接: https://github.com/sgl-project/sglang/pull/2318
- 状态/时间: merged / 2024-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `85e1a6f3aa5a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 58 个文件，+2363/-366，可读 patch 4298 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +3/-14 (17 lines); hunks: -27,7 +27,6; -40,6 +39,7; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/minicpm.py` modified +1/-2 (3 lines); hunks: -20,7 +20,6; -37,6 +36,7; symbols: MiniCPMMLP, __init__，涉及 `MiniCPMMLP, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +3/-14 (17 lines); hunks: -27,7 +27,6; -40,6 +39,7; symbols: __init__
  - `python/sglang/srt/models/minicpm.py` modified +1/-2 (3 lines); hunks: -20,7 +20,6; -37,6 +36,7; symbols: MiniCPMMLP, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -27,7 +27,6 @@
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
@@ -40,6 +39,7 @@
+from sglang.srt.model_loader.weight_utils import default_weight_loader
@@ -105,7 +105,6 @@ def __init__(
-        cache_config=None,
@@ -249,7 +248,6 @@ def __init__(
diff -- python/sglang/srt/models/minicpm.py
@@ -20,7 +20,6 @@
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
@@ -37,6 +36,7 @@
+from sglang.srt.model_loader.weight_utils import default_weight_loader
@@ -275,7 +275,6 @@ def __init__(
-        cache_config=None,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +3/-14; `python/sglang/srt/models/minicpm.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2907 - feat: remove vllm distributed

- 链接: https://github.com/sgl-project/sglang/pull/2907
- 状态/时间: merged / 2025-01-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `5dc54f1a627a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 45 个文件，+111/-102，可读 patch 713 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -18,9 +18,9；`python/sglang/srt/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -19,7 +19,6; -28,6 +27,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -18,9 +18,9
  - `python/sglang/srt/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -19,7 +19,6; -28,6 +27,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -18,9 +18,9 @@
-from vllm.distributed import get_tensor_model_parallel_world_size
+from sglang.srt.distributed import get_tensor_model_parallel_world_size
diff -- python/sglang/srt/models/minicpm3.py
@@ -19,7 +19,6 @@
-from vllm.distributed import get_tensor_model_parallel_world_size
@@ -28,6 +27,7 @@
+from sglang.srt.distributed import get_tensor_model_parallel_world_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-1; `python/sglang/srt/models/minicpm3.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2948 - cleanup models dependencies 1/n

- 链接: https://github.com/sgl-project/sglang/pull/2948
- 状态/时间: merged / 2025-01-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `033c715b4662`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+36/-46，可读 patch 223 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +6/-6 (12 lines); hunks: -19,17 +19,17。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +6/-6 (12 lines); hunks: -19,17 +19,17
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -19,17 +19,17 @@
-from vllm.model_executor.layers.linear import (
-    ColumnParallelLinear,
-    MergedColumnParallelLinear,
-    ReplicatedLinear,
-    RowParallelLinear,
-)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +6/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2964 - feat: remove vllm get_rope

- 链接: https://github.com/sgl-project/sglang/pull/2964
- 状态/时间: merged / 2025-01-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `2add697d7a5f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+1026/-217，可读 patch 1739 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -18,7 +18,6; -31,6 +30,7；`python/sglang/srt/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -19,7 +19,6; -33,6 +32,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -18,7 +18,6; -31,6 +30,7
  - `python/sglang/srt/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -19,7 +19,6; -33,6 +32,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -18,7 +18,6 @@
-from vllm.model_executor.layers.rotary_embedding import get_rope
@@ -31,6 +30,7 @@
+from sglang.srt.layers.rotary_embedding import get_rope
diff -- python/sglang/srt/models/minicpm3.py
@@ -19,7 +19,6 @@
-from vllm.model_executor.layers.rotary_embedding import get_rope
@@ -33,6 +32,7 @@
+from sglang.srt.layers.rotary_embedding import get_rope
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-1; `python/sglang/srt/models/minicpm3.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2785 - [Feature] Support minicpmv v2.6

- 链接: https://github.com/sgl-project/sglang/pull/2785
- 状态/时间: merged / 2025-01-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `3d93f84a00e2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+1715/-139，可读 patch 2196 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` added +1238/-0 (1238 lines); hunks: -0,0 +1,1238; symbols: Idefics2VisionMLP, __init__, forward, Idefics2EncoderLayer，涉及 `Idefics2VisionMLP, __init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` added +1238/-0 (1238 lines); hunks: -0,0 +1,1238; symbols: Idefics2VisionMLP, __init__, forward, Idefics2EncoderLayer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -0,0 +1,1238 @@
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
+# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` added +1238/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2975 - fix deepseek v2 with cpu device

- 链接: https://github.com/sgl-project/sglang/pull/2975
- 状态/时间: merged / 2025-01-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `5a176c92dfa1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+115/-5，可读 patch 177 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -39,12 +39,12。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -39,12 +39,12
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -39,12 +39,12 @@
-from vllm.distributed import divide, get_tensor_model_parallel_world_size
+from sglang.srt.distributed import divide, get_tensor_model_parallel_world_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3179 - feat: use sgl-kernel 0.0.3 in sglang

- 链接: https://github.com/sgl-project/sglang/pull/3179
- 状态/时间: merged / 2025-01-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `2f79f58873b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+21/-25，可读 patch 108 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +3/-3 (6 lines); hunks: -40,10 +40,10; symbols: MiniCPM3MLP，涉及 `MiniCPM3MLP`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +3/-3 (6 lines); hunks: -40,10 +40,10; symbols: MiniCPM3MLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -40,10 +40,10 @@
-from sglang.srt.utils import is_flashinfer_available
+from sglang.srt.utils import is_cuda_available
-if is_flashinfer_available():
-    from flashinfer import bmm_fp8
+if is_cuda_available():
+    from sgl_kernel import bmm_fp8
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2977 - [Fix] Address remaining issues of supporting MiniCPMV

- 链接: https://github.com/sgl-project/sglang/pull/2977
- 状态/时间: merged / 2025-01-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `9f635ea50de9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+708/-223，可读 patch 1421 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +129/-76 (205 lines); hunks: -1,6 +1,6; -20,7 +20,7; symbols: get_1d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed, Idefics2VisionMLP，涉及 `get_1d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +129/-76 (205 lines); hunks: -1,6 +1,6; -20,7 +20,7; symbols: get_1d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed, Idefics2VisionMLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -1,6 +1,6 @@
-# Copyright 2023 The vLLM team.
+# Copyright 2023 The SGLang team.
@@ -20,7 +20,7 @@
-from functools import cached_property, partial
+from functools import partial
@@ -33,16 +33,13 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +129/-76
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3766 - Fix weight loader error when LM head weights are tied

- 链接: https://github.com/sgl-project/sglang/pull/3766
- 状态/时间: merged / 2025-02-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `a3339d8cac8a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+16/-0，可读 patch 72 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +2/-0 (2 lines); hunks: -339,6 +339,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Te...; symbols: load_weights，涉及 `load_weights`；`python/sglang/srt/models/minicpm3.py` modified +2/-0 (2 lines); hunks: -603,6 +603,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Te...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +2/-0 (2 lines); hunks: -339,6 +339,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Te...; symbols: load_weights
  - `python/sglang/srt/models/minicpm3.py` modified +2/-0 (2 lines); hunks: -603,6 +603,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Te...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -339,6 +339,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            if self.config.tie_word_embeddings and "lm_head.weight" in name:
+                continue
diff -- python/sglang/srt/models/minicpm3.py
@@ -603,6 +603,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            if self.config.tie_word_embeddings and "lm_head.weight" in name:
+                continue
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +2/-0; `python/sglang/srt/models/minicpm3.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3790 - [QUANT] Add GPTQModel Dynamic Quantization + `lm_head` Quantization

- 链接: https://github.com/sgl-project/sglang/pull/3790
- 状态/时间: merged / 2025-03-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `56a724eba301`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+1988/-282，可读 patch 6516 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +45/-14 (59 lines); hunks: -56,6 +56,7; -158,14 +159,14 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`；`python/sglang/srt/models/minicpm3.py` modified +37/-3 (40 lines); hunks: -40,7 +40,7; -53,19 +53,22 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`；`python/sglang/srt/models/minicpm.py` modified +24/-2 (26 lines); hunks: -37,6 +37,7; -46,19 +47,22 @@ def __init__(; symbols: MiniCPMMLP, __init__，涉及 `MiniCPMMLP, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +45/-14 (59 lines); hunks: -56,6 +56,7; -158,14 +159,14 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/models/minicpm3.py` modified +37/-3 (40 lines); hunks: -40,7 +40,7; -53,19 +53,22 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/models/minicpm.py` modified +24/-2 (26 lines); hunks: -37,6 +37,7; -46,19 +47,22 @@ def __init__(; symbols: MiniCPMMLP, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -56,6 +56,7 @@
+from sglang.srt.utils import add_prefix
@@ -158,14 +159,14 @@ def __init__(
-            prefix=f"{prefix}.fc1",
+            prefix=add_prefix("fc1", prefix),
-            prefix=f"{prefix}.fc2",
+            prefix=add_prefix("fc2", prefix),
diff -- python/sglang/srt/models/minicpm3.py
@@ -40,7 +40,7 @@
-from sglang.srt.utils import is_cuda_available
+from sglang.srt.utils import add_prefix, is_cuda_available
@@ -53,19 +53,22 @@ def __init__(
+        prefix: str = "",
+            prefix=add_prefix("gate_up_proj", prefix),
+            prefix=add_prefix("down_proj", prefix),
diff -- python/sglang/srt/models/minicpm.py
@@ -37,6 +37,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +45/-14; `python/sglang/srt/models/minicpm3.py` modified +37/-3; `python/sglang/srt/models/minicpm.py` modified +24/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4229 - refactor: move image processors to separate files

- 链接: https://github.com/sgl-project/sglang/pull/4229
- 状态/时间: merged / 2025-03-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `ff2ce0b86fe8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+1087/-957，可读 patch 2639 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +28/-89 (117 lines); hunks: -41,7 +41,6; -51,6 +50,9; symbols: __init__, _get_image_bounds, forward, get_vision_hidden_states，涉及 `__init__, _get_image_bounds, forward`；`python/sglang/srt/managers/image_processors/minicpmv.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: MiniCPMVImageProcessor, __init__, _process_images_task, _process_images，涉及 `MiniCPMVImageProcessor, __init__, _process_images_task`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +28/-89 (117 lines); hunks: -41,7 +41,6; -51,6 +50,9; symbols: __init__, _get_image_bounds, forward, get_vision_hidden_states
  - `python/sglang/srt/managers/image_processors/minicpmv.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: MiniCPMVImageProcessor, __init__, _process_images_task, _process_images
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -41,7 +41,6 @@
-from sglang.srt.distributed import divide, get_tensor_model_parallel_world_size
@@ -51,6 +50,9 @@
+from sglang.srt.managers.multi_modality_padding import (
+    MultiModalityDataPaddingPatternTokenPairs,
+)
@@ -186,19 +188,16 @@ def __init__(
diff -- python/sglang/srt/managers/image_processors/minicpmv.py
@@ -0,0 +1,86 @@
+import asyncio
+from typing import List, Union
+from sglang.srt.managers.image_processor import BaseImageProcessor
+from sglang.srt.managers.image_processors.base_image_processor import (
+    get_global_processor,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +28/-89; `python/sglang/srt/managers/image_processors/minicpmv.py` added +86/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/managers/image_processors/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4466 - [Fix] use `torch.cat` instead of `torch.concat` to prevent entering the `Autograd` backends.

- 链接: https://github.com/sgl-project/sglang/pull/4466
- 状态/时间: merged / 2025-03-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `1a3fa75f2f4e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+20/-20，可读 patch 171 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -828,7 +828,7 @@ def _parse_and_validate_inputs(; symbols: _parse_and_validate_inputs，涉及 `_parse_and_validate_inputs`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -828,7 +828,7 @@ def _parse_and_validate_inputs(; symbols: _parse_and_validate_inputs
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -828,7 +828,7 @@ def _parse_and_validate_inputs(
-                image_embeds = torch.concat(image_embeds)
+                image_embeds = torch.cat(image_embeds)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4661 - refactor: bug fixes and refactor for vlm

- 链接: https://github.com/sgl-project/sglang/pull/4661
- 状态/时间: merged / 2025-03-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `11577cedb709`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+767/-732，可读 patch 2427 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +68/-131 (199 lines); hunks: -50,8 +50,9; -399,7 +400,7 @@ def __init__(; symbols: __init__, get_input_embeddings, compute_cu_seqlens, _get_image_bounds，涉及 `__init__, get_input_embeddings, compute_cu_seqlens`；`python/sglang/srt/managers/image_processors/minicpmv.py` modified +45/-5 (50 lines); hunks: -1,6 +1,8; -9,6 +11,8; symbols: MiniCPMVImageProcessor, __init__, process_images_async，涉及 `MiniCPMVImageProcessor, __init__, process_images_async`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +68/-131 (199 lines); hunks: -50,8 +50,9; -399,7 +400,7 @@ def __init__(; symbols: __init__, get_input_embeddings, compute_cu_seqlens, _get_image_bounds
  - `python/sglang/srt/managers/image_processors/minicpmv.py` modified +45/-5 (50 lines); hunks: -1,6 +1,8; -9,6 +11,8; symbols: MiniCPMVImageProcessor, __init__, process_images_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -50,8 +50,9 @@
-from sglang.srt.managers.multi_modality_padding import (
+from sglang.srt.managers.mm_utils import (
+    embed_image_inputs,
@@ -399,7 +400,7 @@ def __init__(
-    def get_input_embeddings(self):
+    def get_input_embeddings(self) -> nn.Embedding:
diff -- python/sglang/srt/managers/image_processors/minicpmv.py
@@ -1,6 +1,8 @@
+import torch
@@ -9,6 +11,8 @@
+    models = [MiniCPMV]
@@ -69,21 +73,57 @@ async def process_images_async(
+        im_token_id = tokenizer.unk_token_id
+        pixel_values = res["pixel_values"]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +68/-131; `python/sglang/srt/managers/image_processors/minicpmv.py` modified +45/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/managers/image_processors/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3023 - model: Minicpmo

- 链接: https://github.com/sgl-project/sglang/pull/3023
- 状态/时间: merged / 2025-03-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `1e86457c90b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 40 个文件，+2906/-493，可读 patch 4789 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` added +1995/-0 (1995 lines); hunks: -0,0 +1,1995; symbols: apply_spk_emb, ConditionalChatTTSGenerationOutput, for, make_streaming_chunk_mask_generation，涉及 `apply_spk_emb, ConditionalChatTTSGenerationOutput, for`；`python/sglang/srt/models/minicpmv.py` modified +11/-23 (34 lines); hunks: -52,9 +52,9; -862,24 +862,12 @@ def forward(; symbols: forward, get_vision_embedding, get_image_features，涉及 `forward, get_vision_embedding, get_image_features`；`python/sglang/srt/managers/image_processors/minicpmv.py` removed +0/-129 (129 lines); hunks: -1,129 +0,0; symbols: MiniCPMVImageProcessor, __init__, _process_images_task, _process_images，涉及 `MiniCPMVImageProcessor, __init__, _process_images_task`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` added +1995/-0 (1995 lines); hunks: -0,0 +1,1995; symbols: apply_spk_emb, ConditionalChatTTSGenerationOutput, for, make_streaming_chunk_mask_generation
  - `python/sglang/srt/models/minicpmv.py` modified +11/-23 (34 lines); hunks: -52,9 +52,9; -862,24 +862,12 @@ def forward(; symbols: forward, get_vision_embedding, get_image_features
  - `python/sglang/srt/managers/image_processors/minicpmv.py` removed +0/-129 (129 lines); hunks: -1,129 +0,0; symbols: MiniCPMVImageProcessor, __init__, _process_images_task, _process_images
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -0,0 +1,1995 @@
+# Copied and adapted from: https://huggingface.co/openbmb/MiniCPM-o-2_6/blob/main/modeling_minicpmo.py
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/models/minicpmv.py
@@ -52,9 +52,9 @@
-    embed_image_inputs,
+    general_mm_embed_routine,
-from sglang.srt.managers.schedule_batch import ImageInputs
+from sglang.srt.managers.schedule_batch import MultimodalInputs
@@ -862,24 +862,12 @@ def forward(
-        if (
diff -- python/sglang/srt/managers/image_processors/minicpmv.py
@@ -1,129 +0,0 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` added +1995/-0; `python/sglang/srt/models/minicpmv.py` modified +11/-23; `python/sglang/srt/managers/image_processors/minicpmv.py` removed +0/-129
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/managers/image_processors/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4754 - refactor: multimodal data

- 链接: https://github.com/sgl-project/sglang/pull/4754
- 状态/时间: merged / 2025-03-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `5cb552b1d461`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+989/-1138，可读 patch 3484 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +63/-147 (210 lines); hunks: -40,16 +40,19; -1409,7 +1412,7 @@ def forward(self, audio_features):; symbols: forward, MiniCPMO, __init__, _get_feat_extract_output_lengths，涉及 `forward, MiniCPMO, __init__`；`python/sglang/srt/models/minicpmv.py` modified +17/-27 (44 lines); hunks: -54,12 +54,12; -661,7 +661,7 @@ def get_version_by_config(config: PretrainedConfig) -> Tuple...; symbols: get_version_by_config, MiniCPMVBaseModel, MiniCPMBaseModel, of，涉及 `get_version_by_config, MiniCPMVBaseModel, MiniCPMBaseModel`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +63/-147 (210 lines); hunks: -40,16 +40,19; -1409,7 +1412,7 @@ def forward(self, audio_features):; symbols: forward, MiniCPMO, __init__, _get_feat_extract_output_lengths
  - `python/sglang/srt/models/minicpmv.py` modified +17/-27 (44 lines); hunks: -54,12 +54,12; -661,7 +661,7 @@ def get_version_by_config(config: PretrainedConfig) -> Tuple...; symbols: get_version_by_config, MiniCPMVBaseModel, MiniCPMBaseModel, of
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -40,16 +40,19 @@
-    embed_mm_inputs,
-    get_multimodal_data_bounds,
+    general_mm_embed_routine,
-from sglang.srt.managers.schedule_batch import MultimodalInputs
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
+from sglang.srt.managers.schedule_batch import (
diff -- python/sglang/srt/models/minicpmv.py
@@ -54,12 +54,12 @@
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.schedule_batch import MultimodalDataItem, MultimodalInputs
-from sglang.srt.utils import add_prefix
+from sglang.srt.utils import add_prefix, flatten_nested_list
@@ -661,7 +661,7 @@ def get_version_by_config(config: PretrainedConfig) -> Tuple[int, ...]:
-class MiniCPMVBaseModel(nn.Module):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +63/-147; `python/sglang/srt/models/minicpmv.py` modified +17/-27
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4686 - Fix loading KV quantization scale; Enable modelopt kv cache

- 链接: https://github.com/sgl-project/sglang/pull/4686
- 状态/时间: merged / 2025-04-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `2695ab053754`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+153/-78，可读 patch 692 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +2/-0 (2 lines); hunks: -192,6 +192,7 @@ def __init__(; -343,6 +344,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/minicpm.py` modified +1/-0 (1 lines); hunks: -146,6 +146,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +2/-0 (2 lines); hunks: -192,6 +192,7 @@ def __init__(; -343,6 +344,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/minicpm.py` modified +1/-0 (1 lines); hunks: -146,6 +146,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -192,6 +192,7 @@ def __init__(
+            quant_config=quant_config,
@@ -343,6 +344,7 @@ def __init__(
+            quant_config=quant_config,
diff -- python/sglang/srt/models/minicpm.py
@@ -146,6 +146,7 @@ def __init__(
+            quant_config=quant_config,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +2/-0; `python/sglang/srt/models/minicpm.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #5481 - Deprecate disable-mla

- 链接: https://github.com/sgl-project/sglang/pull/5481
- 状态/时间: merged / 2025-04-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `4fb05583ef38`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+188/-575，可读 patch 879 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +29/-201 (230 lines); hunks: -93,158 +93,6 @@ def input_to_float8(x, dtype=torch.float8_e4m3fn):; -434,44 +282,25 @@ def __init__(; symbols: input_to_float8, MiniCPM3Attention, __init__, forward，涉及 `input_to_float8, MiniCPM3Attention, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +29/-201 (230 lines); hunks: -93,158 +93,6 @@ def input_to_float8(x, dtype=torch.float8_e4m3fn):; -434,44 +282,25 @@ def __init__(; symbols: input_to_float8, MiniCPM3Attention, __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -93,158 +93,6 @@ def input_to_float8(x, dtype=torch.float8_e4m3fn):
-class MiniCPM3Attention(nn.Module):
-    def __init__(
-        self,
-        config: PretrainedConfig,
-        hidden_size: int,
-        num_heads: int,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +29/-201
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4859 - Fix one more issue reported by torchfix

- 链接: https://github.com/sgl-project/sglang/pull/4859
- 状态/时间: merged / 2025-04-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `b868526d94f7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+17/-6，可读 patch 45 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +17/-6 (23 lines); hunks: -25,7 +25,7; -585,7 +585,7 @@ def __init__(self, config: PretrainedConfig):; symbols: __init__, load_weights，涉及 `__init__, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +17/-6 (23 lines); hunks: -25,7 +25,7; -585,7 +585,7 @@ def __init__(self, config: PretrainedConfig):; symbols: __init__, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -25,7 +25,7 @@
-from torch.nn.utils import weight_norm
+from torch.nn.utils import parametrizations
@@ -585,7 +585,7 @@ def __init__(self, config: PretrainedConfig):
-                weight_norm(
+                parametrizations.weight_norm(
@@ -1859,11 +1859,22 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +17/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #5319 - [misc] remove is_cuda_available

- 链接: https://github.com/sgl-project/sglang/pull/5319
- 状态/时间: merged / 2025-04-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `97cb762bb65e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+42/-47，可读 patch 250 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -40,9 +40,9。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -40,9 +40,9
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -40,9 +40,9 @@
-from sglang.srt.utils import add_prefix, is_cuda_available
+from sglang.srt.utils import add_prefix, is_cuda
-if is_cuda_available():
+if is_cuda():
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #5349 - vlm: enable radix cache for qwen-vl models

- 链接: https://github.com/sgl-project/sglang/pull/5349
- 状态/时间: merged / 2025-04-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `c998d04b4692`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+435/-337，可读 patch 1363 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +5/-1 (6 lines); hunks: -43,6 +43,7; -1834,7 +1835,10 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +5/-1 (6 lines); hunks: -43,6 +43,7; -1834,7 +1835,10 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -43,6 +43,7 @@
+    Modality,
@@ -1834,7 +1835,10 @@ def forward(
-            placeholder_token_ids=placeholder_token_ids,
+            placeholder_tokens={
+                Modality.IMAGE: placeholder_token_ids,
+                Modality.AUDIO: placeholder_token_ids,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #5764 - [Feature] Add FlashAttention3 as a backend for VisionAttention

- 链接: https://github.com/sgl-project/sglang/pull/5764
- 状态/时间: merged / 2025-05-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `fa7d7fd9e5ec`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+325/-183，可读 patch 716 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -197,7 +197,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -197,7 +197,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -197,7 +197,7 @@ def __init__(
-            use_context_forward=False,
+            qkv_backend="sdpa",
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #6187 - refactor: minor refactors regarding multimodal processing

- 链接: https://github.com/sgl-project/sglang/pull/6187
- 状态/时间: merged / 2025-05-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `01dd39bac1b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+140/-98，可读 patch 489 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +5/-2 (7 lines); hunks: -1520,12 +1520,15 @@ def pad_input_ids(self, input_ids: List[int], mm_input:...; symbols: pad_input_ids，涉及 `pad_input_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +5/-2 (7 lines); hunks: -1520,12 +1520,15 @@ def pad_input_ids(self, input_ids: List[int], mm_input:...; symbols: pad_input_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -1520,12 +1520,15 @@ def pad_input_ids(self, input_ids: List[int], mm_input: MultimodalInputs):
-        media_token_pairs = [
+        data_token_pairs = [
-        pattern = MultiModalityDataPaddingPatternTokenPairs(media_token_pairs)
+        data_start_token_ids = [im_start_id, mm_input.audio_start_id]
+        pattern = MultiModalityDataPaddingPatternTokenPairs(
+            data_token_pairs=data_token_pairs, data_start_token_ids=data_start_token_ids
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +5/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #6355 - [VLM] Support chunk prefill for VLM

- 链接: https://github.com/sgl-project/sglang/pull/6355
- 状态/时间: merged / 2025-05-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `4685fbb88834`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+513/-187，可读 patch 1083 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +0/-10 (10 lines); hunks: -1826,22 +1826,12 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +0/-10 (10 lines); hunks: -1826,22 +1826,12 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -1826,22 +1826,12 @@ def forward(
-        mm_input = forward_batch.merge_mm_inputs()
-        placeholder_token_ids = (
-            ([mm_input.im_token_id] + [item.pad_value for item in mm_input.mm_items])
-            if forward_batch.contains_mm_inputs()
-            else []
-        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +0/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #6494 - Support Phi-4 Multi-Modal (text + vision only)

- 链接: https://github.com/sgl-project/sglang/pull/6494
- 状态/时间: merged / 2025-05-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `022012aae83d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+650/-6，可读 patch 745 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +22/-5 (27 lines); hunks: -20,6 +20,7; -386,6 +387,7 @@ def __init__(; symbols: __init__, get_input_embeddings, compute_cu_seqlens，涉及 `__init__, get_input_embeddings, compute_cu_seqlens`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +22/-5 (27 lines); hunks: -20,6 +20,7; -386,6 +387,7 @@ def __init__(; symbols: __init__, get_input_embeddings, compute_cu_seqlens
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -20,6 +20,7 @@
@@ -386,6 +387,7 @@ def __init__(
+        require_post_norm: bool = True,
@@ -398,20 +400,35 @@ def __init__(
-        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
+        self.post_layernorm = (
+            nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +22/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #6603 - follow-up: move Idefics2 to a shared location to eliminate unexpected dependency.

- 链接: https://github.com/sgl-project/sglang/pull/6603
- 状态/时间: merged / 2025-05-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `79a39ac0ccfb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+358/-320，可读 patch 727 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +2/-311 (313 lines); hunks: -42,13 +42,7; -59,6 +53,7; symbols: get_2d_sincos_pos_embed, Idefics2VisionMLP, __init__, forward，涉及 `get_2d_sincos_pos_embed, Idefics2VisionMLP, __init__`；`python/sglang/srt/models/minicpmo.py` modified +2/-5 (7 lines); hunks: -51,11 +51,8。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +2/-311 (313 lines); hunks: -42,13 +42,7; -59,6 +53,7; symbols: get_2d_sincos_pos_embed, Idefics2VisionMLP, __init__, forward
  - `python/sglang/srt/models/minicpmo.py` modified +2/-5 (7 lines); hunks: -51,11 +51,8
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -42,13 +42,7 @@
-from sglang.srt.layers.activation import get_act_fn
-from sglang.srt.layers.attention.vision import VisionAttention
-from sglang.srt.layers.linear import (
-    ColumnParallelLinear,
-    ReplicatedLinear,
-    RowParallelLinear,
diff -- python/sglang/srt/models/minicpmo.py
@@ -51,11 +51,8 @@
-from sglang.srt.models.minicpmv import (
-    Idefics2VisionTransformer,
-    MiniCPMBaseModel,
-    Resampler2_5,
-)
+from sglang.srt.models.idefics2 import Idefics2VisionTransformer
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +2/-311; `python/sglang/srt/models/minicpmo.py` modified +2/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #7581 - Move multimodal processors into a separate folder

- 链接: https://github.com/sgl-project/sglang/pull/7581
- 状态/时间: merged / 2025-06-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `ce3a3e878328`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+63/-84，可读 patch 411 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` renamed +4/-4 (8 lines); hunks: -2,13 +2,13。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` renamed +4/-4 (8 lines); hunks: -2,13 +2,13
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -2,13 +2,13 @@
-from sglang.srt.managers.multimodal_processors.base_processor import (
-    BaseMultimodalProcessor,
-    MultimodalSpecialTokens,
-)
+from sglang.srt.multimodal.processors.base_processor import (
+    BaseMultimodalProcessor,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` renamed +4/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #7612 - Fix: Minicpm

- 链接: https://github.com/sgl-project/sglang/pull/7612
- 状态/时间: merged / 2025-06-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `357921aa5192`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -32,7 +32,7; -1090,7 +1090,7 @@ class MiniCPMWhisperEncoderLayer(nn.Module):; symbols: MiniCPMWhisperEncoderLayer, __init__，涉及 `MiniCPMWhisperEncoderLayer, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -32,7 +32,7; -1090,7 +1090,7 @@ class MiniCPMWhisperEncoderLayer(nn.Module):; symbols: MiniCPMWhisperEncoderLayer, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -32,7 +32,7 @@
-    WHISPER_ATTENTION_CLASSES,
+    WhisperAttention,
@@ -1090,7 +1090,7 @@ class MiniCPMWhisperEncoderLayer(nn.Module):
-        self.self_attn = WHISPER_ATTENTION_CLASSES[config._attn_implementation](
+        self.self_attn = WhisperAttention(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #7629 - Refactor mm processors and Enable mixed modality processing

- 链接: https://github.com/sgl-project/sglang/pull/7629
- 状态/时间: merged / 2025-07-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `3a911b854dfa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+229/-422，可读 patch 1065 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-8 (9 lines); hunks: -23,19 +23,12 @@ def __init__(self, hf_config, server_args, _processor):; symbols: __init__, process_mm_data_async，涉及 `__init__, process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-8 (9 lines); hunks: -23,19 +23,12 @@ def __init__(self, hf_config, server_args, _processor):; symbols: __init__, process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -23,19 +23,12 @@ def __init__(self, hf_config, server_args, _processor):
+        audio_data: List[Union[str, bytes]],
-        audio_data = request_obj.audio_data
-        if not image_data and not audio_data:
-            return None
-        if not isinstance(image_data, list):
-            image_data = [image_data]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #5888 - vlm: support video as an input modality

- 链接: https://github.com/sgl-project/sglang/pull/5888
- 状态/时间: merged / 2025-07-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `b5e3d6031c33`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+890/-527，可读 patch 2508 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +4/-3 (7 lines); hunks: -19,6 +19,7 @@ def __init__(self, hf_config, server_args, _processor):; -36,6 +37,7 @@ async def process_mm_data_async(; symbols: __init__, process_mm_data_async，涉及 `__init__, process_mm_data_async`；`python/sglang/srt/models/minicpmo.py` modified +1/-2 (3 lines); hunks: -1827,8 +1827,7 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -573,7 +573,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +4/-3 (7 lines); hunks: -19,6 +19,7 @@ def __init__(self, hf_config, server_args, _processor):; -36,6 +37,7 @@ async def process_mm_data_async(; symbols: __init__, process_mm_data_async
  - `python/sglang/srt/models/minicpmo.py` modified +1/-2 (3 lines); hunks: -1827,8 +1827,7 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -573,7 +573,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -19,6 +19,7 @@ def __init__(self, hf_config, server_args, _processor):
+        self.video_token = "(<video>./</video>)"
@@ -36,6 +37,7 @@ async def process_mm_data_async(
+                video_token=self.video_token,
@@ -113,7 +115,7 @@ async def process_mm_data_async(
-                image_offsets=image_offsets,
+                offsets=image_offsets,
diff -- python/sglang/srt/models/minicpmo.py
@@ -1827,8 +1827,7 @@ def forward(
-            image_data_embedding_func=self.get_image_feature,
-            audio_data_embedding_func=self.get_audio_feature,
+            multimodal_model=self,
diff -- python/sglang/srt/models/minicpmv.py
@@ -573,7 +573,7 @@ def forward(
-            image_data_embedding_func=self.get_image_feature,
+            multimodal_model=self,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +4/-3; `python/sglang/srt/models/minicpmo.py` modified +1/-2; `python/sglang/srt/models/minicpmv.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8022 - fix: remove redundant rotary embedding cache recomputation in MiniCPM

- 链接: https://github.com/sgl-project/sglang/pull/8022
- 状态/时间: merged / 2025-07-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `9120e83d0324`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+0/-2，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +0/-2 (2 lines); hunks: -138,8 +138,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +0/-2 (2 lines); hunks: -138,8 +138,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -138,8 +138,6 @@ def __init__(
-        # set rope as fp32 instead of bf16
-        self.rotary_emb.cos_sin_cache = self.rotary_emb._compute_cos_sin_cache()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8075 - refactor: unify names of the feature field of MultimodalDataItem

- 链接: https://github.com/sgl-project/sglang/pull/8075
- 状态/时间: merged / 2025-07-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `4395c87a9b83`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+66/-83，可读 patch 516 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +3/-7 (10 lines); hunks: -1552,9 +1552,7 @@ def get_audio_embedding_streaming(self, items: List[Multim...; -1659,9 +1657,7 @@ def get_audio_embedding(self, items: List[MultimodalDataIt...; symbols: get_audio_embedding_streaming, get_audio_embedding, get_omni_embedding, get_image_feature，涉及 `get_audio_embedding_streaming, get_audio_embedding, get_omni_embedding`；`python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2 (4 lines); hunks: -114,7 +114,7 @@ async def process_mm_data_async(; -135,7 +135,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async，涉及 `process_mm_data_async`；`python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -724,7 +724,7 @@ def get_vision_embedding(; symbols: get_vision_embedding, get_image_feature，涉及 `get_vision_embedding, get_image_feature`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +3/-7 (10 lines); hunks: -1552,9 +1552,7 @@ def get_audio_embedding_streaming(self, items: List[Multim...; -1659,9 +1657,7 @@ def get_audio_embedding(self, items: List[MultimodalDataIt...; symbols: get_audio_embedding_streaming, get_audio_embedding, get_omni_embedding, get_image_feature
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2 (4 lines); hunks: -114,7 +114,7 @@ async def process_mm_data_async(; -135,7 +135,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async
  - `python/sglang/srt/models/minicpmv.py` modified +1/-1 (2 lines); hunks: -724,7 +724,7 @@ def get_vision_embedding(; symbols: get_vision_embedding, get_image_feature
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -1552,9 +1552,7 @@ def get_audio_embedding_streaming(self, items: List[MultimodalDataItem]):
-        wavforms = flatten_nested_list(
-            [item.audio_features for item in items if item.audio_features]
-        )
+        wavforms = flatten_nested_list([item.feature for item in items if item.feature])
@@ -1659,9 +1657,7 @@ def get_audio_embedding(self, items: List[MultimodalDataItem], chunk_length=-1):
-        wavforms = flatten_nested_list(
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -114,7 +114,7 @@ async def process_mm_data_async(
-                pixel_values=pixel_values,
+                feature=pixel_values,
@@ -135,7 +135,7 @@ async def process_mm_data_async(
-                audio_features=[res["audio_features"]],
+                feature=[res["audio_features"]],
diff -- python/sglang/srt/models/minicpmv.py
@@ -724,7 +724,7 @@ def get_vision_embedding(
-        pixel_values = flatten_nested_list([item.pixel_values for item in items])
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +3/-7; `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2; `python/sglang/srt/models/minicpmv.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #7924 - refactor: simply MultimodalTokens logic

- 链接: https://github.com/sgl-project/sglang/pull/7924
- 状态/时间: merged / 2025-07-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `e1020dc5883b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+146/-133，可读 patch 590 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +6/-8 (14 lines); hunks: -17,9 +17,11 @@ class MiniCPMMultimodalProcessor(BaseMultimodalProcessor):; -35,11 +37,7 @@ async def process_mm_data_async(; symbols: MiniCPMMultimodalProcessor, __init__, process_mm_data_async，涉及 `MiniCPMMultimodalProcessor, __init__, process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +6/-8 (14 lines); hunks: -17,9 +17,11 @@ class MiniCPMMultimodalProcessor(BaseMultimodalProcessor):; -35,11 +37,7 @@ async def process_mm_data_async(; symbols: MiniCPMMultimodalProcessor, __init__, process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -17,9 +17,11 @@ class MiniCPMMultimodalProcessor(BaseMultimodalProcessor):
-        self.image_token = "(<image>./</image>)"
-        self.audio_token = "(<audio>./</audio>)"
-        self.video_token = "(<video>./</video>)"
+        self.mm_tokens = MultimodalSpecialTokens(
+            image_token="(<image>./</image>)",
+            audio_token="(<audio>./</audio>)",
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +6/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8107 - [Refactor] simplify multimodal data processing

- 链接: https://github.com/sgl-project/sglang/pull/8107
- 状态/时间: merged / 2025-07-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `8430bfe3e9ae`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+300/-424，可读 patch 1337 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +27/-34 (61 lines); hunks: -17,10 +17,21 @@ class MiniCPMMultimodalProcessor(BaseMultimodalProcessor):; -29,12 +40,10 @@ async def process_mm_data_async(; symbols: MiniCPMMultimodalProcessor, __init__, process_mm_data_async，涉及 `MiniCPMMultimodalProcessor, __init__, process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +27/-34 (61 lines); hunks: -17,10 +17,21 @@ class MiniCPMMultimodalProcessor(BaseMultimodalProcessor):; -29,12 +40,10 @@ async def process_mm_data_async(; symbols: MiniCPMMultimodalProcessor, __init__, process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -17,10 +17,21 @@ class MiniCPMMultimodalProcessor(BaseMultimodalProcessor):
+        # Collect special token ids
+        tokenizer = self._processor.tokenizer
+        self.slice_start_id = getattr(tokenizer, "slice_start_id", None)
+        self.slice_end_id = getattr(tokenizer, "slice_end_id", None)
+        self.audio_start_id = getattr(tokenizer, "audio_start_id", None)
+        self.audio_end_id = getattr(tokenizer, "audio_end_id", None)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +27/-34
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #6003 - vlm: optimize tensor transport

- 链接: https://github.com/sgl-project/sglang/pull/6003
- 状态/时间: merged / 2025-07-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `3212c2ad3f7e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+221/-60，可读 patch 548 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-3 (5 lines); hunks: -15,8 +15,8; -26,7 +26,6 @@ def __init__(self, hf_config, server_args, _processor):; symbols: MiniCPMMultimodalProcessor, __init__，涉及 `MiniCPMMultimodalProcessor, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-3 (5 lines); hunks: -15,8 +15,8; -26,7 +26,6 @@ def __init__(self, hf_config, server_args, _processor):; symbols: MiniCPMMultimodalProcessor, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -15,8 +15,8 @@
-    def __init__(self, hf_config, server_args, _processor):
-        super().__init__(hf_config, server_args, _processor)
+    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
+        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
@@ -26,7 +26,6 @@ def __init__(self, hf_config, server_args, _processor):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8416 - chore: bump transformer to 4.54.0

- 链接: https://github.com/sgl-project/sglang/pull/8416
- 状态/时间: merged / 2025-07-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `4ad97370452e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+62/-52，可读 patch 167 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +4/-1 (5 lines); hunks: -1134,7 +1134,10 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +4/-1 (5 lines); hunks: -1134,7 +1134,10 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -1134,7 +1134,10 @@ def forward(
-        hidden_states, attn_weights, past_key_values = self.self_attn(
+        # TODO (lifuhuang): confirmed with Mick that the logic for past_key_values is copied from minicpmo official code,
+        # currently we are not using past_key_values at all. We need to redesign the caching logic when we support streaming
+        # in the future.
+        hidden_states, attn_weights = self.self_attn(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8849 - [6/N] MoE Refactor: Cleanup MoE-related configs

- 链接: https://github.com/sgl-project/sglang/pull/8849
- 状态/时间: merged / 2025-08-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `295895120df4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 69 个文件，+958/-1039，可读 patch 4640 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +0/-1 (1 lines); hunks: -37,7 +37,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +0/-1 (1 lines); hunks: -37,7 +37,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -37,7 +37,6 @@
-from sglang.srt.managers.schedule_batch import global_server_args_dict
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8747 - [model] support MiniCPM-V 4.0

- 链接: https://github.com/sgl-project/sglang/pull/8747
- 状态/时间: merged / 2025-09-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `03dbf1aa8e25`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+246/-6，可读 patch 312 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +165/-3 (168 lines); hunks: -54,6 +54,7; -581,7 +582,7 @@ def forward(; symbols: forward, init_llm, pad_input_ids, MiniCPMV4_0，涉及 `forward, init_llm, pad_input_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +165/-3 (168 lines); hunks: -54,6 +54,7; -581,7 +582,7 @@ def forward(; symbols: forward, init_llm, pad_input_ids, MiniCPMV4_0
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -54,6 +54,7 @@
+from sglang.srt.models.llama import LlamaConfig, LlamaForCausalLM
@@ -581,7 +582,7 @@ def forward(
-        config: Qwen2Config,
+        config: PretrainedConfig,
@@ -774,7 +775,168 @@ def pad_input_ids(self, input_ids: List[int], image_inputs: MultimodalInputs):
-_SUPPORT_VERSION = {(2, 6): MiniCPMV2_6}
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +165/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #11479 - [chore][2/N] Avoid using default mutable parameters

- 链接: https://github.com/sgl-project/sglang/pull/11479
- 状态/时间: merged / 2025-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `1103dc6204c0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+10/-3，可读 patch 41 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +7/-2 (9 lines); hunks: -795,8 +795,10 @@ def generate(; -825,6 +827,9 @@ def generate(; symbols: generate，涉及 `generate`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +7/-2 (9 lines); hunks: -795,8 +795,10 @@ def generate(; -825,6 +827,9 @@ def generate(; symbols: generate
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -795,8 +795,10 @@ def generate(
-        logits_warpers: List[LogitsWarper] = [],
-        logits_processors: List[CustomRepetitionPenaltyLogitsProcessorRepeat] = [],
+        logits_warpers: Optional[List[LogitsWarper]] = None,
+        logits_processors: Optional[
+            List[CustomRepetitionPenaltyLogitsProcessorRepeat]
+        ] = None,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +7/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #11685 - [Lint] Add `python/sglang` to ruff F401 checks and remove unused imports in files

- 链接: https://github.com/sgl-project/sglang/pull/11685
- 状态/时间: merged / 2025-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `627974405dd3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 151 个文件，+124/-406，可读 patch 1915 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +0/-3 (3 lines); hunks: -43,7 +43,6; -59,8 +58,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +0/-3 (3 lines); hunks: -43,7 +43,6; -59,8 +58,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -43,7 +43,6 @@
-    Modality,
@@ -59,8 +58,6 @@
-    from vocos import Vocos
-    from vocos.pretrained import instantiate_class
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #14091 - vlm: Refactor engine vlm params and support precessor output as input

- 链接: https://github.com/sgl-project/sglang/pull/14091
- 状态/时间: merged / 2025-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `1f1f05a85e21`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+746/-268，可读 patch 1656 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +26/-1 (27 lines); hunks: -1668,14 +1668,39 @@ def get_audio_embedding(self, items: List[MultimodalData...; symbols: get_audio_embedding，涉及 `get_audio_embedding`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +26/-1 (27 lines); hunks: -1668,14 +1668,39 @@ def get_audio_embedding(self, items: List[MultimodalData...; symbols: get_audio_embedding
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -1668,14 +1668,39 @@ def get_audio_embedding(self, items: List[MultimodalDataItem], chunk_length=-1):
+        # Ensure audio_feature_lens_raw is properly formatted as [[tensor], [tensor], ...]
+        if audio_feature_lens_raw:
+            if isinstance(audio_feature_lens_raw[0], torch.Tensor):
+                # Flat list of tensors, wrap each in a list
+                audio_feature_lens_raw = [[lens] for lens in audio_feature_lens_raw]
+            elif isinstance(audio_feature_lens_raw[0], list):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +26/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #14644 - [VLM] Refactor load_mm_data to improve performance

- 链接: https://github.com/sgl-project/sglang/pull/14644
- 状态/时间: merged / 2025-12-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `086813ae8add`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+165/-0，可读 patch 186 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0 (1 lines); hunks: -14,6 +14,7; symbols: MiniCPMMultimodalProcessor, __init__，涉及 `MiniCPMMultimodalProcessor, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0 (1 lines); hunks: -14,6 +14,7; symbols: MiniCPMMultimodalProcessor, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -14,6 +14,7 @@
+    support_dynamic_frame_expansion = True
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15911 - Revert "[VLM] Refactor load_mm_data to improve performance"

- 链接: https://github.com/sgl-project/sglang/pull/15911
- 状态/时间: merged / 2025-12-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `93495dcac988`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+0/-165，可读 patch 186 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +0/-1 (1 lines); hunks: -14,7 +14,6; symbols: MiniCPMMultimodalProcessor, __init__，涉及 `MiniCPMMultimodalProcessor, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +0/-1 (1 lines); hunks: -14,7 +14,6; symbols: MiniCPMMultimodalProcessor, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -14,7 +14,6 @@
-    support_dynamic_frame_expansion = True
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16152 - [VLM][Reland] Refactor load_mm_data to improve performance

- 链接: https://github.com/sgl-project/sglang/pull/16152
- 状态/时间: merged / 2026-01-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `6d29d8ab16d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+192/-2，可读 patch 222 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0 (1 lines); hunks: -14,6 +14,7; symbols: MiniCPMMultimodalProcessor, __init__，涉及 `MiniCPMMultimodalProcessor, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0 (1 lines); hunks: -14,6 +14,7; symbols: MiniCPMMultimodalProcessor, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -14,6 +14,7 @@
+    support_dynamic_frame_expansion = True
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16866 - [NPU]support model MiniCPM3-4B for npu

- 链接: https://github.com/sgl-project/sglang/pull/16866
- 状态/时间: merged / 2026-01-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `8a5ed2434f1a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+121/-41，可读 patch 210 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +3/-1 (4 lines); hunks: -239,7 +239,9 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +3/-1 (4 lines); hunks: -239,7 +239,9 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -239,7 +239,9 @@ def forward(
-            positions, q_pe.reshape(q_pe.shape[0], -1), k_pe.reshape(k_pe.shape[0], -1)
+            positions,
+            q_pe.reshape(-1, q_pe.shape[1] * q_pe.shape[2]),
+            k_pe.reshape(-1, k_pe.shape[1] * k_pe.shape[2]),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #9610 - [model] Support MiniCPM-V 4.5

- 链接: https://github.com/sgl-project/sglang/pull/9610
- 状态/时间: merged / 2026-02-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `4d28cda007b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+389/-5，可读 patch 430 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +389/-5 (394 lines); hunks: -21,7 +21,9; -56,6 +58,7; symbols: forward, Resampler4_5, __init__, get_1d_sincos_pos_embed_from_temporal_size，涉及 `forward, Resampler4_5, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +389/-5 (394 lines); hunks: -21,7 +21,9; -56,6 +58,7; symbols: forward, Resampler4_5, __init__, get_1d_sincos_pos_embed_from_temporal_size
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -21,7 +21,9 @@
+import types
+from itertools import chain
@@ -56,6 +58,7 @@
+from sglang.srt.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
@@ -356,6 +359,218 @@ def forward(self, x: torch.Tensor, tgt_sizes: torch.Tensor) -> torch.Tensor:
+class Resampler4_5(BaseResampler):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +389/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16331 - Piecewise Cuda Graph set default

- 链接: https://github.com/sgl-project/sglang/pull/16331
- 状态/时间: merged / 2026-03-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `c64274c746f2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+504/-142，可读 patch 1204 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +26/-1 (27 lines); hunks: -42,7 +42,32; symbols: _bmm_fp8_op, bmm_fp8, MiniCPM3MLP，涉及 `_bmm_fp8_op, bmm_fp8, MiniCPM3MLP`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +26/-1 (27 lines); hunks: -42,7 +42,32; symbols: _bmm_fp8_op, bmm_fp8, MiniCPM3MLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -42,7 +42,32 @@
-    from sgl_kernel import bmm_fp8
+    from sgl_kernel import bmm_fp8 as _raw_bmm_fp8
+    from sglang.srt.utils.custom_op import register_custom_op
+    # TODO(yuwei): remove this wrapper after sgl-kernel registers its own fake/meta impl
+    # Wrap bmm_fp8 as a custom op so torch.compile does not trace into
+    # torch.cuda.current_blas_handle() (which returns a non-Tensor).
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +26/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19614 - [vlm][minicpm] support input formats of processor output and embedding

- 链接: https://github.com/sgl-project/sglang/pull/19614
- 状态/时间: merged / 2026-03-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `44208d2adf5a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+251/-2，可读 patch 326 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +147/-1 (148 lines); hunks: -2,11 +2,15; -34,6 +38,137 @@ def __init__(self, hf_config, server_args, _processor, *args...; symbols: __init__, _has_special_format, _process_special_format, process_and_combine_mm_data，涉及 `__init__, _has_special_format, _process_special_format`；`python/sglang/srt/models/minicpmv.py` modified +17/-1 (18 lines); hunks: -51,7 +51,11; -939,6 +943,10 @@ def get_vision_embedding(; symbols: get_vision_embedding, get_image_feature，涉及 `get_vision_embedding, get_image_feature`；`python/sglang/srt/models/minicpmo.py` modified +5/-0 (5 lines); hunks: -44,6 +44,7; -1803,6 +1804,10 @@ def get_omni_embedding(; symbols: get_omni_embedding, get_image_feature，涉及 `get_omni_embedding, get_image_feature`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +147/-1 (148 lines); hunks: -2,11 +2,15; -34,6 +38,137 @@ def __init__(self, hf_config, server_args, _processor, *args...; symbols: __init__, _has_special_format, _process_special_format, process_and_combine_mm_data
  - `python/sglang/srt/models/minicpmv.py` modified +17/-1 (18 lines); hunks: -51,7 +51,11; -939,6 +943,10 @@ def get_vision_embedding(; symbols: get_vision_embedding, get_image_feature
  - `python/sglang/srt/models/minicpmo.py` modified +5/-0 (5 lines); hunks: -44,6 +44,7; -1803,6 +1804,10 @@ def get_omni_embedding(; symbols: get_omni_embedding, get_image_feature
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -2,11 +2,15 @@
-from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
+from sglang.srt.managers.schedule_batch import (
+    Modality,
+    MultimodalDataItem,
+)
+    BaseMultiModalProcessorOutput,
diff -- python/sglang/srt/models/minicpmv.py
@@ -51,7 +51,11 @@
-from sglang.srt.managers.schedule_batch import MultimodalDataItem, MultimodalInputs
+from sglang.srt.managers.schedule_batch import (
+    MultimodalDataItem,
+    MultimodalInputFormat,
+    MultimodalInputs,
+)
diff -- python/sglang/srt/models/minicpmo.py
@@ -44,6 +44,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +147/-1; `python/sglang/srt/models/minicpmv.py` modified +17/-1; `python/sglang/srt/models/minicpmo.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20476 - Fix chunked prefill and KV cache leaks for streaming sessions

- 状态/时间: merged / 2026-03-13T09:36:55Z

分块 prefill 重试可能重复恢复流式会话前缀。补丁复制 KV 索引，并区分首轮的锁管理和已经占有槽位的后续轮次。内存池和泄漏测试覆盖中断、重试及后续轮次。这条历史关联来自共享会话管理。

`req.prefix_indices = kv_indices.to(dtype=torch.int64, copy=True)` · [改动源码: `python/sglang/srt/mem_cache/session_aware_cache.py`](https://github.com/sgl-project/sglang/blob/b1246c50f8873bc1bd5fd4ad57dcabd707692795/python/sglang/srt/mem_cache/session_aware_cache.py) · [完整补丁 241 行，3 个文件，+198/−8](https://github.com/sgl-project/sglang/pull/20476/files)

### PR #17784 - Upgrade transformers==5.3.0

- 链接: https://github.com/sgl-project/sglang/pull/17784
- 状态/时间: merged / 2026-03-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `d1e95af28206`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+1136/-343，可读 patch 2752 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +2/-2 (4 lines); hunks: -176,8 +176,8 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -305,8 +305,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +2/-2 (4 lines); hunks: -176,8 +176,8 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -305,8 +305,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -176,8 +176,8 @@ def __init__(
-        rope_theta = getattr(config, "rope_theta", 10000)
-        rope_scaling = getattr(config, "rope_scaling", None)
+        rope_theta = config.rope_parameters["rope_theta"]
+        rope_scaling = config.rope_parameters
diff -- python/sglang/srt/models/minicpm3.py
@@ -305,8 +305,8 @@ def __init__(
-        rope_theta = getattr(config, "rope_theta", 10000)
-        rope_scaling = getattr(config, "rope_scaling", None)
+        rope_theta = config.rope_parameters["rope_theta"]
+        rope_scaling = config.rope_parameters
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +2/-2; `python/sglang/srt/models/minicpm3.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21135 - fix: use get_rope_config() to support models without rope_parameters

- 链接: https://github.com/sgl-project/sglang/pull/21135
- 状态/时间: merged / 2026-03-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `646573e4e8d1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+44/-42，可读 patch 342 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +2/-2 (4 lines); hunks: -38,6 +38,7; -176,8 +177,7 @@ def __init__(; symbols: MiniCPMMLP, __init__，涉及 `MiniCPMMLP, __init__`；`python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -40,6 +40,7; -305,8 +306,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +2/-2 (4 lines); hunks: -38,6 +38,7; -176,8 +177,7 @@ def __init__(; symbols: MiniCPMMLP, __init__
  - `python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -40,6 +40,7; -305,8 +306,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -38,6 +38,7 @@
+from sglang.srt.utils.hf_transformers_utils import get_rope_config
@@ -176,8 +177,7 @@ def __init__(
-        rope_theta = config.rope_parameters["rope_theta"]
-        rope_scaling = config.rope_parameters
+        rope_theta, rope_scaling = get_rope_config(config)
diff -- python/sglang/srt/models/minicpm3.py
@@ -40,6 +40,7 @@
+from sglang.srt.utils.hf_transformers_utils import get_rope_config
@@ -305,8 +306,7 @@ def __init__(
-        rope_theta = config.rope_parameters["rope_theta"]
-        rope_scaling = config.rope_parameters
+        rope_theta, rope_scaling = get_rope_config(config)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +2/-2; `python/sglang/srt/models/minicpm3.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19749 - [Feature] Optimizations for JPEG input on NVIDIA GPU

- 链接: https://github.com/sgl-project/sglang/pull/19749
- 状态/时间: merged / 2026-03-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `5bb9ca0e6379`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+114/-46，可读 patch 301 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0 (1 lines); hunks: -19,6 +19,7; symbols: MiniCPMMultimodalProcessor, __init__，涉及 `MiniCPMMultimodalProcessor, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0 (1 lines); hunks: -19,6 +19,7; symbols: MiniCPMMultimodalProcessor, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -19,6 +19,7 @@
+    gpu_image_decode = False  # MiniCPM HF processor does not support tensor inputs
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21899 - [VLM] Enable per-image MM splitting by default and remove MULTI_IMAGES modality

- 链接: https://github.com/sgl-project/sglang/pull/21899
- 状态/时间: merged / 2026-04-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `69e89a1fcc3d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+217/-136，可读 patch 647 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +19/-7 (26 lines); hunks: -223,6 +223,8 @@ async def process_mm_data_async(; -231,6 +233,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async，涉及 `process_mm_data_async`；`python/sglang/srt/models/minicpmv.py` modified +15/-3 (18 lines); hunks: -993,7 +993,11 @@ def pad_input_ids(self, input_ids: List[int], image_inputs:...; -1155,7 +1159,11 @@ def pad_input_ids(self, input_ids: List[int], image_input...; symbols: pad_input_ids，涉及 `pad_input_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +19/-7 (26 lines); hunks: -223,6 +223,8 @@ async def process_mm_data_async(; -231,6 +233,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async
  - `python/sglang/srt/models/minicpmv.py` modified +15/-3 (18 lines); hunks: -993,7 +993,11 @@ def pad_input_ids(self, input_ids: List[int], image_inputs:...; -1155,7 +1159,11 @@ def pad_input_ids(self, input_ids: List[int], image_input...; symbols: pad_input_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -223,6 +223,8 @@ async def process_mm_data_async(
+        # Track slices per image (like vLLM's num_slices)
+        slices_per_image: List[int] = []
@@ -231,6 +233,7 @@ async def process_mm_data_async(
+            slices_per_image.append(len(pixel_b))
@@ -250,14 +253,23 @@ async def process_mm_data_async(
+        # Create one item per image, each with its own slices and offsets
diff -- python/sglang/srt/models/minicpmv.py
@@ -993,7 +993,11 @@ def pad_input_ids(self, input_ids: List[int], image_inputs: MultimodalInputs):
-        pattern = MultiModalityDataPaddingPatternTokenPairs(media_token_pairs)
+        # Only increment data_idx on im_start (not slice_start) so all slices
+        # within one image share the same pad_value for per-image caching.
+        pattern = MultiModalityDataPaddingPatternTokenPairs(
+            media_token_pairs, data_start_token_ids=[im_start_id]
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +19/-7; `python/sglang/srt/models/minicpmv.py` modified +15/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21738 - refactor: replace mm_inputs dict with MultimodalProcessorOutput

- 链接: https://github.com/sgl-project/sglang/pull/21738
- 状态/时间: merged / 2026-04-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `030fb1c4b100`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 40 个文件，+408/-314，可读 patch 1321 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +23/-22 (45 lines); hunks: -5,6 +5,7; -158,17 +159,17 @@ async def _process_special_format(; symbols: _process_special_format, process_mm_data_async，涉及 `_process_special_format, process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +23/-22 (45 lines); hunks: -5,6 +5,7; -158,17 +159,17 @@ async def _process_special_format(; symbols: _process_special_format, process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -5,6 +5,7 @@
+    MultimodalProcessorOutput,
@@ -158,17 +159,17 @@ async def _process_special_format(
-        return {
-            "mm_items": mm_items,
-            "input_ids": input_ids_tensor.flatten().tolist(),
-            "audio_start_id": self.audio_start_id,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +23/-22
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24855 - [Model] Add MiniCPM-V 4.6 support

- 链接: https://github.com/sgl-project/sglang/pull/24855
- 状态/时间: merged / 2026-05-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/minicpmv4_6.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmv_vit.py`, `python/sglang/srt/multimodal/processors/minicpmv4_6.py`；关联提交 `9150e7739995`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1552/-4，可读 patch 1642 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpmv4_6.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: _ensure_divide, _to_chw_tensor, _resize, _divide_to_patches，涉及 `_ensure_divide, _to_chw_tensor, _resize`；`python/sglang/srt/models/minicpmv_vit.py` added +526/-0 (526 lines); hunks: -0,0 +1,526; symbols: MiniCPMV_ViTWindowAttentionMerger, __init__, get_window_index, forward，涉及 `MiniCPMV_ViTWindowAttentionMerger, __init__, get_window_index`；`python/sglang/srt/models/minicpmv.py` modified +301/-3 (304 lines); hunks: -61,8 +61,13; -576,6 +581,10 @@ def forward(; symbols: forward, get_version_by_config, eval, MiniCPMV4_6，涉及 `forward, get_version_by_config, eval`；`python/sglang/srt/configs/minicpmv4_6.py` added +159/-0 (159 lines); hunks: -0,0 +1,159; symbols: MiniCPMV4_6VisionConfig, __init__, _resolve_text_config_class, import，涉及 `MiniCPMV4_6VisionConfig, __init__, _resolve_text_config_class`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpmv4_6.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: _ensure_divide, _to_chw_tensor, _resize, _divide_to_patches
  - `python/sglang/srt/models/minicpmv_vit.py` added +526/-0 (526 lines); hunks: -0,0 +1,526; symbols: MiniCPMV_ViTWindowAttentionMerger, __init__, get_window_index, forward
  - `python/sglang/srt/models/minicpmv.py` modified +301/-3 (304 lines); hunks: -61,8 +61,13; -576,6 +581,10 @@ def forward(; symbols: forward, get_version_by_config, eval, MiniCPMV4_6
  - `python/sglang/srt/configs/minicpmv4_6.py` added +159/-0 (159 lines); hunks: -0,0 +1,159; symbols: MiniCPMV4_6VisionConfig, __init__, _resolve_text_config_class, import
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpmv4_6.py
@@ -0,0 +1,548 @@
+# Copyright 2026 The SGLang team.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/models/minicpmv_vit.py
@@ -0,0 +1,526 @@
+# Copyright 2026 The SGLang team.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/models/minicpmv.py
@@ -61,8 +61,13 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpmv4_6.py` added +548/-0; `python/sglang/srt/models/minicpmv_vit.py` added +526/-0; `python/sglang/srt/models/minicpmv.py` modified +301/-3; `python/sglang/srt/configs/minicpmv4_6.py` added +159/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpmv4_6.py`, `python/sglang/srt/models/minicpmv_vit.py`, `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24751 - fix(mm): make multimodal data loading non-blocking to prevent health check stalls

- 链接: https://github.com/sgl-project/sglang/pull/24751
- 状态/时间: merged / 2026-05-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/multimodal/processors/minicpmv4_6.py`；关联提交 `4374789abf17`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+45/-44，可读 patch 401 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2 (4 lines); hunks: -118,7 +118,7 @@ async def _process_special_format(; -190,7 +190,7 @@ async def process_mm_data_async(; symbols: _process_special_format, process_mm_data_async，涉及 `_process_special_format, process_mm_data_async`；`python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +1/-1 (2 lines); hunks: -419,7 +419,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async，涉及 `process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2 (4 lines); hunks: -118,7 +118,7 @@ async def _process_special_format(; -190,7 +190,7 @@ async def process_mm_data_async(; symbols: _process_special_format, process_mm_data_async
  - `python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +1/-1 (2 lines); hunks: -419,7 +419,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -118,7 +118,7 @@ async def _process_special_format(
-            base_output = self.load_mm_data(
+            base_output = await self.load_mm_data(
@@ -190,7 +190,7 @@ async def process_mm_data_async(
-        base_output = self.load_mm_data(
+        base_output = await self.load_mm_data(
diff -- python/sglang/srt/multimodal/processors/minicpmv4_6.py
@@ -419,7 +419,7 @@ async def process_mm_data_async(
-        base = self.load_mm_data(
+        base = await self.load_mm_data(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2; `python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/multimodal/processors/minicpmv4_6.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25600 - Add MiniCPM5 tool call parser for XML-style function calls

- 链接: https://github.com/sgl-project/sglang/pull/25600
- 状态/时间: merged / 2026-05-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/minicpm5_detector.py`, `test/registered/unit/function_call/test_minicpm5_detector.py`；关联提交 `6baa859a869c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+645/-0，可读 patch 689 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/minicpm5_detector.py` added +317/-0 (317 lines); hunks: -0,0 +1,317; symbols: get_argument_type, parse_arguments, MiniCPM5Detector, __init__，涉及 `get_argument_type, parse_arguments, MiniCPM5Detector`；`test/registered/unit/function_call/test_minicpm5_detector.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: make_tools_weather, make_tools_sum, make_tools_config, make_tools_no_required，涉及 `make_tools_weather, make_tools_sum, make_tools_config`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/minicpm5_detector.py` added +317/-0 (317 lines); hunks: -0,0 +1,317; symbols: get_argument_type, parse_arguments, MiniCPM5Detector, __init__
  - `test/registered/unit/function_call/test_minicpm5_detector.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: make_tools_weather, make_tools_sum, make_tools_config, make_tools_no_required
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/minicpm5_detector.py
@@ -0,0 +1,317 @@
+import ast
+import json
+import logging
+import re
+from typing import Dict, List, Optional
+from sglang.srt.entrypoints.openai.protocol import Tool
diff -- test/registered/unit/function_call/test_minicpm5_detector.py
@@ -0,0 +1,289 @@
+import json
+import pytest
+from sglang.srt.entrypoints.openai.protocol import Function, Tool
+from sglang.srt.function_call.minicpm5_detector import (
+    MiniCPM5Detector,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/minicpm5_detector.py` added +317/-0
  - tests: `test/registered/unit/function_call/test_minicpm5_detector.py` added +289/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_minicpm5_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #26257 - [XPU] Fix Device Assignment

- 链接: https://github.com/sgl-project/sglang/pull/26257
- 状态/时间: merged / 2026-05-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `0f8104ef15ed`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+13/-12，可读 patch 123 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +5/-5 (10 lines); hunks: -68,7 +68,7; -936,7 +936,7 @@ def init_resampler(; symbols: init_resampler, get_vision_embedding，涉及 `init_resampler, get_vision_embedding`；`python/sglang/srt/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -54,7 +54,7; -1514,7 +1514,7 @@ def init_resampler(; symbols: init_resampler, pad_input_ids，涉及 `init_resampler, pad_input_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +5/-5 (10 lines); hunks: -68,7 +68,7; -936,7 +936,7 @@ def init_resampler(; symbols: init_resampler, get_vision_embedding
  - `python/sglang/srt/models/minicpmo.py` modified +2/-2 (4 lines); hunks: -54,7 +54,7; -1514,7 +1514,7 @@ def init_resampler(; symbols: init_resampler, pad_input_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -68,7 +68,7 @@
-from sglang.srt.utils import add_prefix, flatten_nested_list
+from sglang.srt.utils import add_prefix, flatten_nested_list, get_device
@@ -936,7 +936,7 @@ def init_resampler(
-        return resampler.to(device="cuda", dtype=torch.get_default_dtype())
+        return resampler.to(device=get_device(), dtype=torch.get_default_dtype())
@@ -1102,7 +1102,7 @@ def init_resampler(
diff -- python/sglang/srt/models/minicpmo.py
@@ -54,7 +54,7 @@
-from sglang.srt.utils import logger
+from sglang.srt.utils import get_device, logger
@@ -1514,7 +1514,7 @@ def init_resampler(
-        return resampler.to(device="cuda", dtype=torch.get_default_dtype())
+        return resampler.to(device=get_device(), dtype=torch.get_default_dtype())
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +5/-5; `python/sglang/srt/models/minicpmo.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- 链接: https://github.com/sgl-project/sglang/pull/28567
- 状态/时间: merged / 2026-06-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `53318911cab4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 184 个文件，+1865/-1727，可读 patch 8932 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +2/-2 (4 lines); hunks: -19,7 +19,6; -37,6 +36,7; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -20,7 +20,6; -39,6 +38,7; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +2/-2 (4 lines); hunks: -19,7 +19,6; -37,6 +36,7; symbols: __init__
  - `python/sglang/srt/models/minicpm3.py` modified +2/-2 (4 lines); hunks: -20,7 +20,6; -39,6 +38,7; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -19,7 +19,6 @@
-from sglang.srt.distributed import get_tensor_model_parallel_world_size
@@ -37,6 +36,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -94,7 +94,7 @@ def __init__(
-        tp_size = get_tensor_model_parallel_world_size()
+        tp_size = get_parallel().tp_size
diff -- python/sglang/srt/models/minicpm3.py
@@ -20,7 +20,6 @@
-from sglang.srt.distributed import get_tensor_model_parallel_world_size
@@ -39,6 +38,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -147,7 +147,7 @@ def __init__(
-        tp_size = get_tensor_model_parallel_world_size()
+        tp_size = get_parallel().tp_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +2/-2; `python/sglang/srt/models/minicpm3.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29393 - [Deps] Bump transformers to 5.12.1

- 链接: https://github.com/sgl-project/sglang/pull/29393
- 状态/时间: merged / 2026-06-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`；关联提交 `bae78a44da62`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+144/-170，可读 patch 524 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +4/-1 (5 lines); hunks: -57,7 +57,10。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +4/-1 (5 lines); hunks: -57,7 +57,10
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -57,7 +57,10 @@
-    from transformers import LogitsWarper
+    # `LogitsWarper` was removed in transformers v4.48 (merged into
+    # `LogitsProcessor`, same `__call__(input_ids, scores)` contract). Alias it
+    # so the annotations and `_tts_deps` below stay valid.
+    from transformers.generation import LogitsProcessor as LogitsWarper
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24013 - [VLM] Batch cross-request ViT encoding and reuse attention metadata

- 链接: https://github.com/sgl-project/sglang/pull/24013
- 状态/时间: merged / 2026-07-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv_vit.py`；关联提交 `9306278fbc98`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+686/-213，可读 patch 1961 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv_vit.py` modified +28/-4 (32 lines); hunks: -31,7 +31,10; -170,7 +173,14 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv_vit.py` modified +28/-4 (32 lines); hunks: -31,7 +31,10; -170,7 +173,14 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv_vit.py
@@ -31,7 +31,10 @@
-from sglang.srt.layers.attention.vision import VisionAttention
+from sglang.srt.layers.attention.vision import (
+    VisionAttention,
+    prepare_vision_attention_metadata,
+)
@@ -170,7 +173,14 @@ def forward(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv_vit.py` modified +28/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv_vit.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31202 - Delete sgl-kernel AOT `bmm_fp8`, use `flashinfer.bmm_fp8`

- 链接: https://github.com/sgl-project/sglang/pull/31202
- 状态/时间: merged / 2026-07-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm3.py`；关联提交 `2f4f2362fbad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+63/-237，可读 patch 423 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +1/-26 (27 lines); hunks: -43,32 +43,7; symbols: _bmm_fp8_op, bmm_fp8, MiniCPM3MLP，涉及 `_bmm_fp8_op, bmm_fp8, MiniCPM3MLP`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +1/-26 (27 lines); hunks: -43,32 +43,7; symbols: _bmm_fp8_op, bmm_fp8, MiniCPM3MLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -43,32 +43,7 @@
-    from sgl_kernel import bmm_fp8 as _raw_bmm_fp8
-    from sglang.srt.utils.custom_op import register_custom_op
-    # TODO(yuwei): remove this wrapper after sgl-kernel registers its own fake/meta impl
-    # Wrap bmm_fp8 as a custom op so torch.compile does not trace into
-    # torch.cuda.current_blas_handle() (which returns a non-Tensor).
-    @register_custom_op(mutates_args=["out"])
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +1/-26
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28370 - Fix invalid escape warnings in tool parsers

- 链接: https://github.com/sgl-project/sglang/pull/28370
- 状态/时间: merged / 2026-07-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/minicpm5_detector.py`；关联提交 `ee236086db41`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+218/-23，可读 patch 479 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/minicpm5_detector.py` modified +2/-2 (4 lines); hunks: -1,4 +1,3; -10,6 +9,7; symbols: parse_arguments，涉及 `parse_arguments`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/minicpm5_detector.py` modified +2/-2 (4 lines); hunks: -1,4 +1,3; -10,6 +9,7; symbols: parse_arguments
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/minicpm5_detector.py
@@ -1,4 +1,3 @@
-import ast
@@ -10,6 +9,7 @@
+from sglang.srt.function_call.utils import safe_literal_eval
@@ -46,7 +46,7 @@ def parse_arguments(json_value):
-            parsed_value = ast.literal_eval(json_value)
+            parsed_value = safe_literal_eval(json_value)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/minicpm5_detector.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/minicpm5_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31952 - Add pr tests

- 链接: https://github.com/sgl-project/sglang/pull/31952
- 状态/时间: merged / 2026-08-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py`；关联提交 `33ecf4bcd823`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 170 个文件，+1968/-329，可读 patch 2789 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` renamed +0/-0 (0 lines)。
- 代码 diff 细节:
  - `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` renamed +0/-0 (0 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` renamed +0/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #32123 - [Docs] Rename docs_new/ to docs/

- 链接: https://github.com/sgl-project/sglang/pull/32123
- 状态/时间: merged / 2026-08-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/src/snippets/autoregressive/minicpm-v-4_6-deployment.jsx`；关联提交 `b819d2fb5bbd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 491 个文件，+122/-102，可读 patch 741 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` renamed +0/-0 (0 lines)；`docs/src/snippets/autoregressive/minicpm-v-4_6-deployment.jsx` renamed +0/-0 (0 lines)；`python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen，涉及 `gen`；`python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` renamed +0/-0 (0 lines)
  - `docs/src/snippets/autoregressive/minicpm-v-4_6-deployment.jsx` renamed +0/-0 (0 lines)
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
  - docs: `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` renamed +0/-0; `docs/src/snippets/autoregressive/minicpm-v-4_6-deployment.jsx` renamed +0/-0
  - runtime: `python/sglang/lang/api.py` modified +1/-1; `python/sglang/lang/ir.py` modified +1/-1; `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1; `python/sglang/srt/sampling/sampling_params.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/lang/api.py`, `python/sglang/lang/ir.py`, `python/sglang/srt/disaggregation/ascend/transfer_engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33889 - moe: the shared-experts-fusion decision is a per-runner value the loader installs

- 链接: https://github.com/sgl-project/sglang/pull/33889
- 状态/时间: merged / 2026-08-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `b61a06921ef0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 40 个文件，+1492/-416，可读 patch 2564 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +8/-0 (8 lines); hunks: -1640,6 +1640,14 @@ class MiniCPMV:; symbols: MiniCPMV, shared_experts_fusion_disable_reason, __init__，涉及 `MiniCPMV, shared_experts_fusion_disable_reason, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +8/-0 (8 lines); hunks: -1640,6 +1640,14 @@ class MiniCPMV:; symbols: MiniCPMV, shared_experts_fusion_disable_reason, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -1640,6 +1640,14 @@ class MiniCPMV:
+    @staticmethod
+    def shared_experts_fusion_disable_reason(hf_config, quant_config):
+        # 4.6 nests a Qwen3.5 LLM under ``text_config``; every other version
+        # builds a dense LLM, for which the Qwen3.5 gate answers None.
+        return Qwen3_5ForCausalLM.shared_experts_fusion_disable_reason(
+            getattr(hf_config, "text_config", hf_config), quant_config
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +8/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33685 - [NPU CI] Reorganize test output/log directory structure with workflow context

- 链接: https://github.com/sgl-project/sglang/pull/33685
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py`；关联提交 `499e90a12569`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+776/-685，可读 patch 2811 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7。
- 代码 diff 细节:
  - `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7
- 关键代码摘录:

```diff
diff -- test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py
@@ -6,7 +6,7 @@
-    suite="nightly-4-npu-a3",
+    suite="full-4-npu-a3",
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #30360 - [Feature] Add MiniCPM-SALA support

- 链接: https://github.com/sgl-project/sglang/pull/30360
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh`, `python/sglang/srt/configs/minicpm.py`, `python/sglang/srt/layers/attention/minicpm/__init__.py`, `python/sglang/srt/layers/attention/minicpm/attention_adapter.py`, `python/sglang/srt/layers/attention/minicpm/backend.py` 等 11 个文件；关联提交 `092d85eb87f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+7052/-108，可读 patch 7612 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minicpm/backend.py` added +1128/-0 (1128 lines); hunks: -0,0 +1,1128; symbols: _transpose_head_group_layout, _copy_dense_page_table, _gather_compressed_keys, _copy_dense_page_tables，涉及 `_transpose_head_group_layout, _copy_dense_page_table, _gather_compressed_keys`；`python/sglang/srt/layers/attention/minicpm/sparse_utils.py` added +719/-0 (719 lines); hunks: -0,0 +1,719; symbols: batched_gather, compress_k_core_new, get_compress_k_v2, allocate_and_compress_keys，涉及 `batched_gather, compress_k_core_new, get_compress_k_v2`；`python/sglang/srt/layers/attention/minicpm/fuse_kernel.py` added +425/-0 (425 lines); hunks: -0,0 +1,425; symbols: _fused_attn_pooling_online_topk, bitonic_sort, main，涉及 `_fused_attn_pooling_online_topk, bitonic_sort, main`；`test/registered/unit/layers/test_minicpm_sparse_cache.py` added +344/-0 (344 lines); hunks: -0,0 +1,344; symbols: RecordingAllocator, __init__, size, alloc，涉及 `RecordingAllocator, __init__, size`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minicpm/backend.py` added +1128/-0 (1128 lines); hunks: -0,0 +1,1128; symbols: _transpose_head_group_layout, _copy_dense_page_table, _gather_compressed_keys, _copy_dense_page_tables
  - `python/sglang/srt/layers/attention/minicpm/sparse_utils.py` added +719/-0 (719 lines); hunks: -0,0 +1,719; symbols: batched_gather, compress_k_core_new, get_compress_k_v2, allocate_and_compress_keys
  - `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py` added +425/-0 (425 lines); hunks: -0,0 +1,425; symbols: _fused_attn_pooling_online_topk, bitonic_sort, main
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` added +344/-0 (344 lines); hunks: -0,0 +1,344; symbols: RecordingAllocator, __init__, size, alloc
  - `python/sglang/srt/models/minicpm.py` modified +260/-29 (289 lines); hunks: -17,11 +17,14; -35,9 +38,12; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minicpm/backend.py
@@ -0,0 +1,1128 @@
+from __future__ import annotations
+from types import SimpleNamespace
+from typing import TYPE_CHECKING, Optional
+import torch
+from sglang.srt.configs.minicpm import MiniCPMHybridConfig
+from sglang.srt.environ import envs
diff -- python/sglang/srt/layers/attention/minicpm/sparse_utils.py
@@ -0,0 +1,719 @@
+"""Sparse attention utilities for MiniCPM models.
+This module provides sparse attention helpers and utilities for MiniCPM models,
+combining both backend-agnostic sparse attention components and kernel utilities.
+"""
+from __future__ import annotations
+from itertools import accumulate
diff -- python/sglang/srt/layers/attention/minicpm/fuse_kernel.py
@@ -0,0 +1,425 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minicpm/backend.py` added +1128/-0; `python/sglang/srt/layers/attention/minicpm/sparse_utils.py` added +719/-0; `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py` added +425/-0; `python/sglang/srt/models/minicpm.py` modified +260/-29; `python/sglang/srt/layers/attention/minicpm/attention_adapter.py` added +288/-0; `python/sglang/srt/layers/attention/minicpm/sparse_kernels.py` added +198/-0
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` added +344/-0; `test/registered/unit/layers/test_minicpm_attention_adapter.py` added +214/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`, `test/registered/unit/layers/test_minicpm_attention_adapter.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36178 - [Fix] Keep the MiniCPM-SALA config reads visible to the resolution ratchets

- 链接: https://github.com/sgl-project/sglang/pull/36178
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`；关联提交 `effe0d14d2e6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+24/-12，可读 patch 92 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-2 (4 lines); hunks: -17,7 +17,7; -273,7 +273,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-2 (4 lines); hunks: -17,7 +17,7; -273,7 +273,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minicpm/backend.py
@@ -17,7 +17,7 @@
-from sglang.srt.runtime_context import get_parallel
+from sglang.srt.runtime_context import get_parallel, get_schedule
@@ -273,7 +273,7 @@ def __init__(
-        chunked_prefill_size = model_runner.server_args.chunked_prefill_size
+        chunked_prefill_size = get_schedule().chunked_prefill_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/minicpm/backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35342 - [VLM] Route every multimodal processor through the worker pool's call site

- 链接: https://github.com/sgl-project/sglang/pull/35342
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpm.py`；关联提交 `07570202f0f4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+130/-33，可读 patch 395 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-1 (2 lines); hunks: -128,7 +128,7 @@ async def _process_special_format(; symbols: _process_special_format，涉及 `_process_special_format`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-1 (2 lines); hunks: -128,7 +128,7 @@ async def _process_special_format(; symbols: _process_special_format
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -128,7 +128,7 @@ async def _process_special_format(
-        mm_items, input_ids_tensor, ret = self.process_and_combine_mm_data(
+        mm_items, input_ids_tensor, ret = await self.process_and_combine_mm_data_async(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpm.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36626 - [Fix] Resolve tool argument types through top-level anyOf/oneOf/allOf

- 链接: https://github.com/sgl-project/sglang/pull/36626
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/minicpm5_detector.py`；关联提交 `0665102ce5e2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+311/-42，可读 patch 585 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/minicpm5_detector.py` modified +6/-6 (12 lines); hunks: -9,7 +9,10; -38,7 +41,7 @@ def get_argument_type(; symbols: get_argument_type, parse_arguments, detect_and_parse，涉及 `get_argument_type, parse_arguments, detect_and_parse`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/minicpm5_detector.py` modified +6/-6 (12 lines); hunks: -9,7 +9,10; -38,7 +41,7 @@ def get_argument_type(; symbols: get_argument_type, parse_arguments, detect_and_parse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/minicpm5_detector.py
@@ -9,7 +9,10 @@
-from sglang.srt.function_call.utils import safe_literal_eval
+from sglang.srt.function_call.utils import (
+    get_schema_properties,
+    safe_literal_eval,
+)
@@ -38,7 +41,7 @@ def get_argument_type(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/minicpm5_detector.py` modified +6/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/minicpm5_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36704 - Refactor JIT kernel and expert-pack directory layout

- 链接: https://github.com/sgl-project/sglang/pull/36704
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`；关联提交 `db6f0a9d5318`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+90/-55，可读 patch 375 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minicpm/backend.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minicpm/backend.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minicpm/backend.py
@@ -25,7 +25,7 @@
-from sglang.kernels.jit.minicpm_sala import get_block_table
+from sglang.kernels.ops.minicpm_sala import get_block_table
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minicpm/backend.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/minicpm/backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36982 - [mem_cache] Move `cache_protected_len` and `swa_evict_floor` into `ReqKvInfo`

- 链接: https://github.com/sgl-project/sglang/pull/36982
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `6be767c2d23c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+146/-139，可读 patch 969 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -226,7 +226,7 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: test_streaming_session_release_frees_compressed_slots，涉及 `test_streaming_session_release_frees_compressed_slots`；`python/sglang/srt/session/streaming_session.py` modified +20/-20 (40 lines); hunks: -51,7 +51,6 @@ class SessionSlot:; -74,13 +73,18 @@ def save_from_req(self, req: Req, is_first: bool):; symbols: SessionSlot, save_from_req, try_match_prefix，涉及 `SessionSlot, save_from_req, try_match_prefix`；`python/sglang/srt/managers/schedule_batch.py` modified +18/-15 (33 lines); hunks: -817,13 +817,22 @@ class ReqLogprob:; -920,10 +929,6 @@ def __init__(; symbols: ReqLogprob, ReqKvInfo, swa_dead_lo, is_released，涉及 `ReqLogprob, ReqKvInfo, swa_dead_lo`；`python/sglang/srt/mem_cache/mamba_radix_cache.py` modified +10/-10 (20 lines); hunks: -577,7 +577,7 @@ def cache_finished_req(; -639,7 +639,7 @@ def cache_finished_req(; symbols: cache_finished_req, _skip_cache_unfinished_req，涉及 `cache_finished_req, _skip_cache_unfinished_req`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -226,7 +226,7 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: test_streaming_session_release_frees_compressed_slots
  - `python/sglang/srt/session/streaming_session.py` modified +20/-20 (40 lines); hunks: -51,7 +51,6 @@ class SessionSlot:; -74,13 +73,18 @@ def save_from_req(self, req: Req, is_first: bool):; symbols: SessionSlot, save_from_req, try_match_prefix
  - `python/sglang/srt/managers/schedule_batch.py` modified +18/-15 (33 lines); hunks: -817,13 +817,22 @@ class ReqLogprob:; -920,10 +929,6 @@ def __init__(; symbols: ReqLogprob, ReqKvInfo, swa_dead_lo, is_released
  - `python/sglang/srt/mem_cache/mamba_radix_cache.py` modified +10/-10 (20 lines); hunks: -577,7 +577,7 @@ def cache_finished_req(; -639,7 +639,7 @@ def cache_finished_req(; symbols: cache_finished_req, _skip_cache_unfinished_req
  - `python/sglang/srt/mem_cache/unified_radix_cache.py` modified +10/-10 (20 lines); hunks: -838,7 +838,7 @@ def cache_finished_req(; -859,7 +859,7 @@ def cache_finished_req(; symbols: cache_finished_req, cache_unfinished_req
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -226,7 +226,7 @@ def test_streaming_session_release_frees_compressed_slots():
-        kv=SimpleNamespace(kv_allocated_len=16),
+        kv=SimpleNamespace(kv_allocated_len=16, cache_protected_len=0),
diff -- python/sglang/srt/session/streaming_session.py
@@ -51,7 +51,6 @@ class SessionSlot:
-    cache_protected_len: int = 0
@@ -74,13 +73,18 @@ def save_from_req(self, req: Req, is_first: bool):
-        self.kv = copy.copy(req.kv)
-            self.cache_protected_len = req.cache_protected_len
+        else:
+            # The protected prefix is the first request's tree lock; nothing hands
diff -- python/sglang/srt/managers/schedule_batch.py
@@ -817,13 +817,22 @@ class ReqLogprob:
+    # The request's own KV is [cache_protected_len, kv_allocated_len).
+    cache_protected_len: int = 0  # tree cache owns [0, here) (matched or inserted)
-    # The length of KV that have been removed in swa cache.
-    # SWA KV cache eviction behavior differs by cache type:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1
  - runtime: `python/sglang/srt/session/streaming_session.py` modified +20/-20; `python/sglang/srt/managers/schedule_batch.py` modified +18/-15; `python/sglang/srt/mem_cache/mamba_radix_cache.py` modified +10/-10; `python/sglang/srt/mem_cache/unified_radix_cache.py` modified +10/-10; `python/sglang/srt/mem_cache/radix_cache.py` modified +9/-9; `python/sglang/srt/mem_cache/common.py` modified +4/-5
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37078 - [mem_cache] Move `kv_committed_len` into `ReqKvInfo`

- 链接: https://github.com/sgl-project/sglang/pull/37078
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `0438b16154d3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 37 个文件，+117/-116，可读 patch 884 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-1 (1 lines); hunks: -68,7 +68,6 @@ def make_pool_and_req(capacity: int = 64):; symbols: make_pool_and_req，涉及 `make_pool_and_req`；`python/sglang/srt/managers/schedule_batch.py` modified +11/-9 (20 lines); hunks: -820,6 +820,7 @@ class ReqKvInfo:; -922,7 +923,6 @@ def __init__(; symbols: ReqKvInfo, __init__, effective_kv_committed_len, update_spec_correct_drafts_histogram，涉及 `ReqKvInfo, __init__, effective_kv_committed_len`；`python/sglang/srt/session/streaming_session.py` modified +8/-11 (19 lines); hunks: -46,7 +46,6 @@ class SessionSlot:; -72,7 +71,6 @@ def is_holding_kv(self) -> bool:; symbols: SessionSlot, is_holding_kv, save_from_req, restore_to_req，涉及 `SessionSlot, is_holding_kv, save_from_req`；`python/sglang/srt/disaggregation/decode.py` modified +7/-5 (12 lines); hunks: -193,7 +193,7 @@ def alloc(self, reqs: List[Req]) -> Optional[List[int]]:; -1783,7 +1783,7 @@ def _pre_alloc(; symbols: alloc, _pre_alloc, get_new_prebuilt_batch，涉及 `alloc, _pre_alloc, get_new_prebuilt_batch`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-1 (1 lines); hunks: -68,7 +68,6 @@ def make_pool_and_req(capacity: int = 64):; symbols: make_pool_and_req
  - `python/sglang/srt/managers/schedule_batch.py` modified +11/-9 (20 lines); hunks: -820,6 +820,7 @@ class ReqKvInfo:; -922,7 +923,6 @@ def __init__(; symbols: ReqKvInfo, __init__, effective_kv_committed_len, update_spec_correct_drafts_histogram
  - `python/sglang/srt/session/streaming_session.py` modified +8/-11 (19 lines); hunks: -46,7 +46,6 @@ class SessionSlot:; -72,7 +71,6 @@ def is_holding_kv(self) -> bool:; symbols: SessionSlot, is_holding_kv, save_from_req, restore_to_req
  - `python/sglang/srt/disaggregation/decode.py` modified +7/-5 (12 lines); hunks: -193,7 +193,7 @@ def alloc(self, reqs: List[Req]) -> Optional[List[int]]:; -1783,7 +1783,7 @@ def _pre_alloc(; symbols: alloc, _pre_alloc, get_new_prebuilt_batch
  - `python/sglang/srt/managers/scheduler_components/batch_result_processor.py` modified +6/-6 (12 lines); hunks: -748,7 +748,7 @@ def _resolve_spec_v2_tokens(; -1126,7 +1126,7 @@ def _handle_finish_state_updated_req(; symbols: _resolve_spec_v2_tokens, _handle_finish_state_updated_req, _mamba_prefix_cache_update, _mamba_assert_committed_len_lookahead
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -68,7 +68,6 @@ def make_pool_and_req(capacity: int = 64):
-        kv_committed_len=0,
diff -- python/sglang/srt/managers/schedule_batch.py
@@ -820,6 +820,7 @@ class ReqKvInfo:
+    kv_committed_len: int = 0  # KV content committed up to here, <= kv_allocated_len
@@ -922,7 +923,6 @@ def __init__(
-        self.kv_committed_len = 0
@@ -1286,8 +1286,8 @@ def effective_kv_committed_len(self) -> int:
-            return min(self.kv_committed_len, len(self.origin_input_ids))
-        return self.kv_committed_len
diff -- python/sglang/srt/session/streaming_session.py
@@ -46,7 +46,6 @@ class SessionSlot:
-    kv_committed_len: int = 0
@@ -72,7 +71,6 @@ def is_holding_kv(self) -> bool:
-        self.kv_committed_len = req.kv_committed_len
@@ -107,7 +105,6 @@ def save_from_req(self, req: Req, is_first: bool):
-        req.kv_committed_len = self.kv_committed_len
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-1
  - runtime: `python/sglang/srt/managers/schedule_batch.py` modified +11/-9; `python/sglang/srt/session/streaming_session.py` modified +8/-11; `python/sglang/srt/disaggregation/decode.py` modified +7/-5; `python/sglang/srt/managers/scheduler_components/batch_result_processor.py` modified +6/-6; `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +2/-2; `python/sglang/srt/beam_search/coordinator.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37086 - [Config] Round 5.1: the published-side readers ask the bags, and a platform fact gets one address

- 链接: https://github.com/sgl-project/sglang/pull/37086
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`；关联提交 `7e751153eb59`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 148 个文件，+1585/-1114，可读 patch 7577 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +8/-9 (17 lines); hunks: -71,6 +71,7; -81,8 +82,7; symbols: _pad_last_dim, _create_flashmla_metadata, __init__, init_forward_metadata_indexer，涉及 `_pad_last_dim, _create_flashmla_metadata, __init__`；`python/sglang/srt/layers/attention/trtllm_mha_backend.py` modified +8/-5 (13 lines); hunks: -45,13 +45,17; -222,10 +226,10 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/attention/minicpm/backend.py` modified +7/-3 (10 lines); hunks: -17,8 +17,12; -127,7 +131,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/attention/dsa_backend.py` modified +4/-4 (8 lines); hunks: -16,8 +16,10; -73,13 +75,11; symbols: _build_paged_mqa_schedule_2d_ctx_lens, _apply_cuda_graph_metadata，涉及 `_build_paged_mqa_schedule_2d_ctx_lens, _apply_cuda_graph_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +8/-9 (17 lines); hunks: -71,6 +71,7; -81,8 +82,7; symbols: _pad_last_dim, _create_flashmla_metadata, __init__, init_forward_metadata_indexer
  - `python/sglang/srt/layers/attention/trtllm_mha_backend.py` modified +8/-5 (13 lines); hunks: -45,13 +45,17; -222,10 +226,10 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/attention/minicpm/backend.py` modified +7/-3 (10 lines); hunks: -17,8 +17,12; -127,7 +131,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/attention/dsa_backend.py` modified +4/-4 (8 lines); hunks: -16,8 +16,10; -73,13 +75,11; symbols: _build_paged_mqa_schedule_2d_ctx_lens, _apply_cuda_graph_metadata
  - `python/sglang/srt/layers/attention/tokenspeed_mla_backend.py` modified +5/-2 (7 lines); hunks: -56,7 +56,11; -87,7 +91,6 @@ def _get_tokenspeed_workspace(; symbols: _get_tokenspeed_workspace
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -71,6 +71,7 @@
+    get_platform,
@@ -81,8 +82,7 @@
-from sglang.srt.utils import ceil_align, is_cuda, is_sm90_supported, is_xpu
-from sglang.srt.utils.common import is_sm120_supported
+from sglang.srt.utils import ceil_align, is_cuda, is_xpu
@@ -91,7 +91,6 @@
diff -- python/sglang/srt/layers/attention/trtllm_mha_backend.py
@@ -45,13 +45,17 @@
-from sglang.srt.runtime_context import get_buffer, get_spec
+from sglang.srt.runtime_context import (
+    get_buffer,
+    get_parallel,
+    get_platform,
+    get_spec,
diff -- python/sglang/srt/layers/attention/minicpm/backend.py
@@ -17,8 +17,12 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +8/-9; `python/sglang/srt/layers/attention/trtllm_mha_backend.py` modified +8/-5; `python/sglang/srt/layers/attention/minicpm/backend.py` modified +7/-3; `python/sglang/srt/layers/attention/dsa_backend.py` modified +4/-4; `python/sglang/srt/layers/attention/tokenspeed_mla_backend.py` modified +5/-2; `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/trtllm_mha_backend.py`, `python/sglang/srt/layers/attention/minicpm/backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37087 - [Config] Round 5.2: the per-model declarations get their own modules

- 链接: https://github.com/sgl-project/sglang/pull/37087
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`, `python/sglang/srt/arg_groups/model_overrides/minicpmv.py`；关联提交 `e51a3ae65e34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+2898/-1730，可读 patch 5205 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: _minicpm_sala_overrides，涉及 `_minicpm_sala_overrides`；`python/sglang/srt/arg_groups/model_overrides/minicpmv.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: _minicpm_v4_6_overrides，涉及 `_minicpm_v4_6_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: _minicpm_sala_overrides
  - `python/sglang/srt/arg_groups/model_overrides/minicpmv.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: _minicpm_v4_6_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/minicpm.py
@@ -0,0 +1,66 @@
+"""Config-time override declarations for minicpm.
+Architectures: MiniCPMForCausalLM, MiniCPMSALAForCausalLM.
+"""
+from typing import Any, Dict
+from sglang.srt.arg_groups.model_override_base import (
+    _register_for,
diff -- python/sglang/srt/arg_groups/model_overrides/minicpmv.py
@@ -0,0 +1,20 @@
+"""Config-time override declarations for minicpmv.
+Architectures: MiniCPMV4_6ForConditionalGeneration.
+"""
+from typing import Any
+from sglang.srt.arg_groups.model_override_base import (
+    _register_for,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` added +66/-0; `python/sglang/srt/arg_groups/model_overrides/minicpmv.py` added +20/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`, `python/sglang/srt/arg_groups/model_overrides/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37094 - [mem_cache] Move `req_pool_idx` into `ReqKvInfo`

- 链接: https://github.com/sgl-project/sglang/pull/37094
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `007ef5e23a13`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 68 个文件，+372/-357，可读 patch 2597 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +4/-4 (8 lines); hunks: -7,6 +7,7; -66,8 +67,8 @@ def make_pool_and_req(capacity: int = 64):; symbols: make_pool_and_req, test_streaming_session_release_frees_compressed_slots, test_partial_failure_rolls_back_and_free_releases_every_slot，涉及 `make_pool_and_req, test_streaming_session_release_frees_compressed_slots, test_partial_failure_rolls_back_and_free_releases_every_slot`；`python/sglang/srt/managers/hisparse_coordinator.py` modified +31/-31 (62 lines); hunks: -349,7 +349,7 @@ def admit_request_into_staging(self, req: Req) -> None:; -361,7 +361,7 @@ def admit_request_into_staging(self, req: Req) -> None:; symbols: admit_request_into_staging, admit_request_direct, host_token_len，涉及 `admit_request_into_staging, admit_request_direct, host_token_len`；`python/sglang/srt/session/streaming_session.py` modified +21/-30 (51 lines); hunks: -45,7 +45,6 @@ class SessionSlot:; -63,15 +62,8 @@ class SessionSlot:; symbols: SessionSlot, is_holding_kv, save_from_req，涉及 `SessionSlot, is_holding_kv, save_from_req`；`python/sglang/srt/disaggregation/decode.py` modified +20/-20 (40 lines); hunks: -188,7 +188,7 @@ def alloc_aux_to_lengths(; -204,16 +204,16 @@ def alloc(self, reqs: List[Req]) -> Optional[List[int]]:; symbols: alloc_aux_to_lengths, alloc, free, clear，涉及 `alloc_aux_to_lengths, alloc, free`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +4/-4 (8 lines); hunks: -7,6 +7,7; -66,8 +67,8 @@ def make_pool_and_req(capacity: int = 64):; symbols: make_pool_and_req, test_streaming_session_release_frees_compressed_slots, test_partial_failure_rolls_back_and_free_releases_every_slot
  - `python/sglang/srt/managers/hisparse_coordinator.py` modified +31/-31 (62 lines); hunks: -349,7 +349,7 @@ def admit_request_into_staging(self, req: Req) -> None:; -361,7 +361,7 @@ def admit_request_into_staging(self, req: Req) -> None:; symbols: admit_request_into_staging, admit_request_direct, host_token_len
  - `python/sglang/srt/session/streaming_session.py` modified +21/-30 (51 lines); hunks: -45,7 +45,6 @@ class SessionSlot:; -63,15 +62,8 @@ class SessionSlot:; symbols: SessionSlot, is_holding_kv, save_from_req
  - `python/sglang/srt/disaggregation/decode.py` modified +20/-20 (40 lines); hunks: -188,7 +188,7 @@ def alloc_aux_to_lengths(; -204,16 +204,16 @@ def alloc(self, reqs: List[Req]) -> Optional[List[int]]:; symbols: alloc_aux_to_lengths, alloc, free, clear
  - `python/sglang/srt/managers/schedule_batch.py` modified +10/-10 (20 lines); hunks: -816,7 +816,8 @@ class ReqLogprob:; -835,6 +836,10 @@ def swa_dead_lo(self, page_size: int) -> int:; symbols: ReqLogprob, ReqKvInfo, swa_dead_lo, is_held
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -7,6 +7,7 @@
+from sglang.srt.managers.schedule_batch import ReqKvInfo
@@ -66,8 +67,8 @@ def make_pool_and_req(capacity: int = 64):
-        req_pool_idx=None,
+        kv=SimpleNamespace(req_pool_idx=None),
@@ -224,8 +225,7 @@ def test_streaming_session_release_frees_compressed_slots():
-        req_pool_idx=req_pool_idx,
diff -- python/sglang/srt/managers/hisparse_coordinator.py
@@ -349,7 +349,7 @@ def admit_request_into_staging(self, req: Req) -> None:
-            req.req_pool_idx, : req.extend_range.end
+            req.kv.req_pool_idx, : req.extend_range.end
@@ -361,7 +361,7 @@ def admit_request_into_staging(self, req: Req) -> None:
-            req.req_pool_idx,
+            req.kv.req_pool_idx,
@@ -411,11 +411,11 @@ def admit_request_direct(self, req: Req) -> None:
diff -- python/sglang/srt/session/streaming_session.py
@@ -45,7 +45,6 @@ class SessionSlot:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +4/-4
  - runtime: `python/sglang/srt/managers/hisparse_coordinator.py` modified +31/-31; `python/sglang/srt/session/streaming_session.py` modified +21/-30; `python/sglang/srt/disaggregation/decode.py` modified +20/-20; `python/sglang/srt/managers/schedule_batch.py` modified +10/-10; `python/sglang/srt/mem_cache/memory_pool.py` modified +11/-9; `python/sglang/srt/mem_cache/common.py` modified +9/-9
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37167 - [mem_cache] Make release, row-reuse asserts, and presence checks read the KV record

- 链接: https://github.com/sgl-project/sglang/pull/37167
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `253020450290`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+28/-48，可读 patch 238 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -68,7 +68,7 @@ def make_pool_and_req(capacity: int = 64):; symbols: make_pool_and_req，涉及 `make_pool_and_req`；`python/sglang/srt/mem_cache/memory_pool.py` modified +5/-12 (17 lines); hunks: -292,24 +292,17 @@ def available_size(self):; -338,7 +331,7 @@ def free_rows(self, indices: List[int]) -> None:; symbols: available_size, alloc, free_rows, free，涉及 `available_size, alloc, free_rows`；`python/sglang/srt/disaggregation/decode.py` modified +5/-9 (14 lines); hunks: -188,14 +188,10 @@ def alloc_aux_to_lengths(; -204,14 +200,14 @@ def alloc(self, reqs: List[Req]) -> Optional[List[int]]:; symbols: alloc_aux_to_lengths, alloc, free，涉及 `alloc_aux_to_lengths, alloc, free`；`python/sglang/srt/managers/scheduler_pp_mixin.py` modified +2/-8 (10 lines); hunks: -31,6 +31,7; -724,14 +725,7 @@ def profile_and_init_predictor(self: Scheduler):; symbols: profile_and_init_predictor，涉及 `profile_and_init_predictor`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -68,7 +68,7 @@ def make_pool_and_req(capacity: int = 64):; symbols: make_pool_and_req
  - `python/sglang/srt/mem_cache/memory_pool.py` modified +5/-12 (17 lines); hunks: -292,24 +292,17 @@ def available_size(self):; -338,7 +331,7 @@ def free_rows(self, indices: List[int]) -> None:; symbols: available_size, alloc, free_rows, free
  - `python/sglang/srt/disaggregation/decode.py` modified +5/-9 (14 lines); hunks: -188,14 +188,10 @@ def alloc_aux_to_lengths(; -204,14 +200,14 @@ def alloc(self, reqs: List[Req]) -> Optional[List[int]]:; symbols: alloc_aux_to_lengths, alloc, free
  - `python/sglang/srt/managers/scheduler_pp_mixin.py` modified +2/-8 (10 lines); hunks: -31,6 +31,7; -724,14 +725,7 @@ def profile_and_init_predictor(self: Scheduler):; symbols: profile_and_init_predictor
  - `python/sglang/srt/mem_cache/allocation.py` modified +1/-4 (5 lines); hunks: -296,10 +296,7 @@ def alloc_for_extend(; symbols: alloc_for_extend
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -68,7 +68,7 @@ def make_pool_and_req(capacity: int = 64):
-        kv=SimpleNamespace(req_pool_idx=None),
+        kv=ReqKvInfo(),
diff -- python/sglang/srt/mem_cache/memory_pool.py
@@ -292,24 +292,17 @@ def available_size(self):
-        reusing = [i for i, r in enumerate(reqs) if r.kv.req_pool_idx is not None]
-        # NOTE: this check is relaxed temporarily
-        # https://github.com/sgl-project/sglang/pull/20476
-        # if not any(r.is_dllm() for r in reqs):
-        #     assert (
-        #         sum(1 for i in reusing if reqs[i].inflight_middle_chunks > 0) <= 1
diff -- python/sglang/srt/disaggregation/decode.py
@@ -188,14 +188,10 @@ def alloc_aux_to_lengths(
-        reusing = [i for i, r in enumerate(reqs) if r.kv.req_pool_idx is not None]
-        assert (
-            len(reusing) <= 1
-        ), "only one chunked request may reuse req_pool_idx in a batch"
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1
  - runtime: `python/sglang/srt/mem_cache/memory_pool.py` modified +5/-12; `python/sglang/srt/disaggregation/decode.py` modified +5/-9; `python/sglang/srt/managers/scheduler_pp_mixin.py` modified +2/-8; `python/sglang/srt/mem_cache/allocation.py` modified +1/-4; `python/sglang/benchmark/one_batch.py` modified +2/-2; `python/sglang/srt/hardware_backend/npu/dsv4/dsv4_req_to_token_pool.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36721 - [mem_cache] Add `free_kv_row` to release a request's kv row by row range

- 链接: https://github.com/sgl-project/sglang/pull/36721
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `3484f7f8361f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+324/-85，可读 patch 679 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +13/-6 (19 lines); hunks: -14,24 +14,31; symbols: RecordingAllocator, __init__, size, alloc，涉及 `RecordingAllocator, __init__, size`；`python/sglang/srt/mem_cache/common.py` modified +40/-4 (44 lines); hunks: -119,6 +119,45 @@ def free_swa_out_of_window_slots(; -275,12 +314,9 @@ def _release_overallocated_kv_indices(; symbols: free_swa_out_of_window_slots, free_kv_row_segments, maybe_cache_unfinished_req, _release_overallocated_kv_indices，涉及 `free_swa_out_of_window_slots, free_kv_row_segments, maybe_cache_unfinished_req`；`python/sglang/srt/mem_cache/swa_radix_cache.py` modified +17/-15 (32 lines); hunks: -42,6 +42,7; -464,10 +465,7 @@ def cache_finished_req(; symbols: cache_finished_req, _insert_helper，涉及 `cache_finished_req, _insert_helper`；`python/sglang/srt/session/streaming_session.py` modified +14/-16 (30 lines); hunks: -232,8 +232,10 @@ def try_match_prefix(self, params: MatchPrefixParams) -> Op...; -401,13 +403,7 @@ def release_session(self, session_id: str) -> None:; symbols: try_match_prefix, release_session, _free_tail, _trim_overshoot，涉及 `try_match_prefix, release_session, _free_tail`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +13/-6 (19 lines); hunks: -14,24 +14,31; symbols: RecordingAllocator, __init__, size, alloc
  - `python/sglang/srt/mem_cache/common.py` modified +40/-4 (44 lines); hunks: -119,6 +119,45 @@ def free_swa_out_of_window_slots(; -275,12 +314,9 @@ def _release_overallocated_kv_indices(; symbols: free_swa_out_of_window_slots, free_kv_row_segments, maybe_cache_unfinished_req, _release_overallocated_kv_indices
  - `python/sglang/srt/mem_cache/swa_radix_cache.py` modified +17/-15 (32 lines); hunks: -42,6 +42,7; -464,10 +465,7 @@ def cache_finished_req(; symbols: cache_finished_req, _insert_helper
  - `python/sglang/srt/session/streaming_session.py` modified +14/-16 (30 lines); hunks: -232,8 +232,10 @@ def try_match_prefix(self, params: MatchPrefixParams) -> Op...; -401,13 +403,7 @@ def release_session(self, session_id: str) -> None:; symbols: try_match_prefix, release_session, _free_tail, _trim_overshoot
  - `python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py` modified +9/-16 (25 lines); hunks: -250,27 +250,20 @@ def _release_finished_req(self, req: Req):; symbols: _release_finished_req
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -14,24 +14,31 @@
+from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
-class RecordingAllocator:
+class RecordingAllocator(BaseTokenToKVPoolAllocator):
+    """Single-pool double. Subclassing the base routes free_full / free_segment /
+    free_segments into free(), so a new free API cannot slip past the recorder."""
+        super().__init__(
diff -- python/sglang/srt/mem_cache/common.py
@@ -119,6 +119,45 @@ def free_swa_out_of_window_slots(
+def free_kv_row_segments(
+    allocator: BaseTokenToKVPoolAllocator,
+    segments: list[tuple[torch.Tensor, int]],
+    *,
+    swa_evicted_seqlen: int,
+) -> None:
diff -- python/sglang/srt/mem_cache/swa_radix_cache.py
@@ -42,6 +42,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +13/-6
  - runtime: `python/sglang/srt/mem_cache/common.py` modified +40/-4; `python/sglang/srt/mem_cache/swa_radix_cache.py` modified +17/-15; `python/sglang/srt/session/streaming_session.py` modified +14/-16; `python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py` modified +9/-16; `python/sglang/srt/mem_cache/unified_radix_cache.py` modified +5/-11; `python/sglang/srt/mem_cache/base_prefix_cache.py` modified +13/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37146 - [PD] Optimize paged allocator free-list release

- 链接: https://github.com/sgl-project/sglang/pull/37146
- 状态/时间: merged / 2026-09-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `c05f8ae8302b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+118/-40，可读 patch 295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +3/-1 (4 lines); hunks: -53,6 +53,9 @@ def free(self, slots: torch.Tensor):; -244,7 +247,6 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: free, available_size, get_all_free_pages, clear，涉及 `free, available_size, get_all_free_pages`；`python/sglang/srt/mem_cache/allocator/paged.py` modified +22/-9 (31 lines); hunks: -146,6 +146,19 @@ def __init__(; -154,7 +167,7 @@ def alloc(self, need_size: int):; symbols: __init__, available_size, get_all_free_pages, merge_and_sort_free，涉及 `__init__, available_size, get_all_free_pages`；`python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +7/-18 (25 lines); hunks: -171,14 +171,12 @@ def _check_mamba_pool(self, ps: PoolStats) -> Tuple[bool,...; -386,18 +384,9 @@ def _add_owner(req_or_slot, label, rpi, committed, allocated):; symbols: _check_mamba_pool, _add_owner, _free_pages，涉及 `_check_mamba_pool, _add_owner, _free_pages`；`python/sglang/srt/hardware_backend/npu/allocator_npu.py` modified +2/-7 (9 lines); hunks: -48,7 +48,7 @@ def alloc_extend(; -116,7 +116,6 @@ def alloc_decode(; symbols: alloc_extend, alloc_decode, free，涉及 `alloc_extend, alloc_decode, free`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +3/-1 (4 lines); hunks: -53,6 +53,9 @@ def free(self, slots: torch.Tensor):; -244,7 +247,6 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: free, available_size, get_all_free_pages, clear
  - `python/sglang/srt/mem_cache/allocator/paged.py` modified +22/-9 (31 lines); hunks: -146,6 +146,19 @@ def __init__(; -154,7 +167,7 @@ def alloc(self, need_size: int):; symbols: __init__, available_size, get_all_free_pages, merge_and_sort_free
  - `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +7/-18 (25 lines); hunks: -171,14 +171,12 @@ def _check_mamba_pool(self, ps: PoolStats) -> Tuple[bool,...; -386,18 +384,9 @@ def _add_owner(req_or_slot, label, rpi, committed, allocated):; symbols: _check_mamba_pool, _add_owner, _free_pages
  - `python/sglang/srt/hardware_backend/npu/allocator_npu.py` modified +2/-7 (9 lines); hunks: -48,7 +48,7 @@ def alloc_extend(; -116,7 +116,6 @@ def alloc_decode(; symbols: alloc_extend, alloc_decode, free
  - `python/sglang/srt/mem_cache/allocator/base.py` modified +8/-0 (8 lines); hunks: -93,6 +93,14 @@ def available_size(self):; symbols: available_size, get_kvcache, get_all_free_pages, free_group_begin
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -53,6 +53,9 @@ def free(self, slots: torch.Tensor):
+    def get_all_free_pages(self):
+        return self.free_pages
@@ -244,7 +247,6 @@ def test_streaming_session_release_frees_compressed_slots():
-    allocator.release_pages = torch.empty(0, dtype=torch.int64)
diff -- python/sglang/srt/mem_cache/allocator/paged.py
@@ -146,6 +146,19 @@ def __init__(
+    def available_size(self):
+        return (len(self.free_pages) + self.num_staged_pages) * self.page_size
+    def get_all_free_pages(self):
+        return torch.cat((self.free_pages, *self.staged_pages))
+    def merge_and_sort_free(self):
+        if not self.staged_pages:
diff -- python/sglang/srt/managers/scheduler_components/invariant_checker.py
@@ -171,14 +171,12 @@ def _check_mamba_pool(self, ps: PoolStats) -> Tuple[bool, str]:
-            # Page-level leak diagnosis for mamba. Allocator flavors without
-            # page free-lists (free_pages is None) skip the page census — the
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +3/-1
  - runtime: `python/sglang/srt/mem_cache/allocator/paged.py` modified +22/-9; `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +7/-18; `python/sglang/srt/hardware_backend/npu/allocator_npu.py` modified +2/-7; `python/sglang/srt/mem_cache/allocator/base.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- 链接: https://github.com/sgl-project/sglang/pull/37210
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py` 等 7 个文件；关联提交 `28262c20df6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1411 个文件，+7767/-8177，可读 patch 38144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +21/-21 (42 lines); hunks: -218,12 +218,12 @@ def fast_prefill_plan(; -1309,9 +1309,9 @@ def forward_extend(; symbols: fast_prefill_plan, forward_extend, call_begin_forward，涉及 `fast_prefill_plan, forward_extend, call_begin_forward`；`python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +18/-16 (34 lines); hunks: -438,9 +438,9 @@ def _replayssm_track_flush_mask(; -495,9 +495,9 @@ def init_cuda_graph_state(self, max_bs: int, max_num_tokens:...; symbols: _replayssm_track_flush_mask, init_cuda_graph_state, init_cpu_graph_state, _replay_metadata，涉及 `_replayssm_track_flush_mask, init_cuda_graph_state, init_cpu_graph_state`；`python/sglang/srt/layers/attention/xpu_backend.py` modified +16/-18 (34 lines); hunks: -121,9 +121,9 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; -273,9 +273,7 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: init_forward_metadata, init_forward_metadata_out_graph, _init_sliding_window_attn_spec_metadata，涉及 `init_forward_metadata, init_forward_metadata_out_graph, _init_sliding_window_attn_spec_metadata`；`python/sglang/srt/layers/attention/flashattention_backend.py` modified +13/-20 (33 lines); hunks: -235,9 +235,9 @@ def __init__(; -930,9 +930,7 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: __init__, init_forward_metadata, _fa_cp_attn, _mla_cp_attn，涉及 `__init__, init_forward_metadata, _fa_cp_attn`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +21/-21 (42 lines); hunks: -218,12 +218,12 @@ def fast_prefill_plan(; -1309,9 +1309,9 @@ def forward_extend(; symbols: fast_prefill_plan, forward_extend, call_begin_forward
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +18/-16 (34 lines); hunks: -438,9 +438,9 @@ def _replayssm_track_flush_mask(; -495,9 +495,9 @@ def init_cuda_graph_state(self, max_bs: int, max_num_tokens:...; symbols: _replayssm_track_flush_mask, init_cuda_graph_state, init_cpu_graph_state, _replay_metadata
  - `python/sglang/srt/layers/attention/xpu_backend.py` modified +16/-18 (34 lines); hunks: -121,9 +121,9 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; -273,9 +273,7 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: init_forward_metadata, init_forward_metadata_out_graph, _init_sliding_window_attn_spec_metadata
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +13/-20 (33 lines); hunks: -235,9 +235,9 @@ def __init__(; -930,9 +930,7 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: __init__, init_forward_metadata, _fa_cp_attn, _mla_cp_attn
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +15/-15 (30 lines); hunks: -294,9 +294,9 @@ def init_compression_metadata(self, num_tokens: Optional[int...; -354,9 +354,9 @@ def apply_cp_reindex(self, num_tokens: Optional[int] = None)...; symbols: init_compression_metadata, apply_cp_reindex, __init__, match_num_queries
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/flashinfer_backend.py
@@ -218,12 +218,12 @@ def fast_prefill_plan(
-    assert (
-        getattr(self, "_backend", None) == "fa2"
-    ), "fast_prefill_plan supports the fa2 backend only"
-    assert (
-        getattr(self, "_cached_module", None) is not None
-    ), "fast_prefill_plan requires _cached_module from a prior real plan() (capture)"
diff -- python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
@@ -438,9 +438,9 @@ def _replayssm_track_flush_mask(
-        assert (
-            max_num_tokens % max_bs == 0
-        ), f"max_num_tokens={max_num_tokens} must be divisible by max_bs={max_bs}"
+        assert max_num_tokens % max_bs == 0, (
+            f"max_num_tokens={max_num_tokens} must be divisible by max_bs={max_bs}"
+        )
diff -- python/sglang/srt/layers/attention/xpu_backend.py
@@ -121,9 +121,9 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +21/-21; `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +18/-16; `python/sglang/srt/layers/attention/xpu_backend.py` modified +16/-18; `python/sglang/srt/layers/attention/flashattention_backend.py` modified +13/-20; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +15/-15; `python/sglang/srt/layers/attention/dsa_backend.py` modified +14/-16
  - tests: `test/registered/unit/function_call/test_minicpm5_detector.py` modified +5/-13
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_minicpm5_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37636 - [Metrics] Export scheduler stage wall time

- 链接: https://github.com/sgl-project/sglang/pull/37636
- 状态/时间: merged / 2026-09-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `010dc955be76`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+447/-27，可读 patch 832 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +2/-0 (2 lines); hunks: -182,6 +182,7 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; -272,6 +273,7 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slot...; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots，涉及 `test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots`；`python/sglang/srt/observability/scheduler_stage_metrics.py` added +163/-0 (163 lines); hunks: -0,0 +1,163; symbols: SchedulerStageMetricsRecorder, start, enter, exit，涉及 `SchedulerStageMetricsRecorder, start, enter`；`python/sglang/srt/managers/scheduler.py` modified +36/-20 (56 lines); hunks: -292,6 +292,15; -339,7 +348,6; symbols: __init__, init_disaggregation, _advance_pending_grammar, process_input_requests，涉及 `__init__, init_disaggregation, _advance_pending_grammar`；`python/sglang/srt/managers/scheduler_components/metrics_reporter.py` modified +16/-1 (17 lines); hunks: -22,6 +22,9; -259,6 +262,9 @@ def _init_metrics(; symbols: _init_metrics, update_device_timer, start_scheduler_time_accounting, record_scheduler_active，涉及 `_init_metrics, update_device_timer, start_scheduler_time_accounting`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +2/-0 (2 lines); hunks: -182,6 +182,7 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; -272,6 +273,7 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slot...; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots
  - `python/sglang/srt/observability/scheduler_stage_metrics.py` added +163/-0 (163 lines); hunks: -0,0 +1,163; symbols: SchedulerStageMetricsRecorder, start, enter, exit
  - `python/sglang/srt/managers/scheduler.py` modified +36/-20 (56 lines); hunks: -292,6 +292,15; -339,7 +348,6; symbols: __init__, init_disaggregation, _advance_pending_grammar, process_input_requests
  - `python/sglang/srt/managers/scheduler_components/metrics_reporter.py` modified +16/-1 (17 lines); hunks: -22,6 +22,9; -259,6 +262,9 @@ def _init_metrics(; symbols: _init_metrics, update_device_timer, start_scheduler_time_accounting, record_scheduler_active
  - `python/sglang/srt/observability/metrics_collector.py` modified +17/-0 (17 lines); hunks: -25,6 +25,9; -930,8 +933,17 @@ def __init__(; symbols: __init__, increment_scheduler_idle_seconds, increment_scheduler_process_cpu_seconds, increment_scheduler_stage_seconds
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -182,6 +182,7 @@ def test_reserved_slots_are_excluded_from_full_pool_invariant():
+        scheduler_stage_metrics=None,
@@ -272,6 +273,7 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slots():
+        scheduler_stage_metrics=None,
diff -- python/sglang/srt/observability/scheduler_stage_metrics.py
@@ -0,0 +1,163 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/managers/scheduler.py
@@ -292,6 +292,15 @@
+from sglang.srt.observability.scheduler_stage_metrics import (
+    SCHEDULER_STAGE_GET_NEXT_BATCH,
+    SCHEDULER_STAGE_IDLE,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +2/-0
  - runtime: `python/sglang/srt/observability/scheduler_stage_metrics.py` added +163/-0; `python/sglang/srt/managers/scheduler.py` modified +36/-20; `python/sglang/srt/managers/scheduler_components/metrics_reporter.py` modified +16/-1; `python/sglang/srt/observability/metrics_collector.py` modified +17/-0; `python/sglang/srt/disaggregation/prefill.py` modified +12/-2; `python/sglang/srt/disaggregation/decode.py` modified +7/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38238 - chore: update CI test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/38238
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `6252993afe07`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1016 个文件，+1051/-1051，可读 patch 9214 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -19,7 +19,7; symbols: RecordingAllocator，涉及 `RecordingAllocator`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -19,7 +19,7; symbols: RecordingAllocator
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -19,7 +19,7 @@
-register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_cpu_ci(est_time=12, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38049 - [Config] Round 6.4: the runtime reads the bags, not the record

- 链接: https://github.com/sgl-project/sglang/pull/38049
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`；关联提交 `b99175dc7d8d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 85 个文件，+711/-413，可读 patch 3420 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +3/-5 (8 lines); hunks: -64,7 +64,7 @@ def __init__(self, model_runner: ModelRunner):; -933,10 +933,8 @@ def __init__(self, model_runner: ModelRunner):; symbols: __init__, init_forward_metadata_out_graph，涉及 `__init__, init_forward_metadata_out_graph`；`python/sglang/srt/layers/attention/triton_backend.py` modified +2/-4 (6 lines); hunks: -175,7 +175,7 @@ def __init__(; -333,9 +333,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-1 (3 lines); hunks: -18,6 +18,7; -189,7 +190,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/attention/flashinfer_backend.py` modified +1/-1 (2 lines); hunks: -314,7 +314,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +3/-5 (8 lines); hunks: -64,7 +64,7 @@ def __init__(self, model_runner: ModelRunner):; -933,10 +933,8 @@ def __init__(self, model_runner: ModelRunner):; symbols: __init__, init_forward_metadata_out_graph
  - `python/sglang/srt/layers/attention/triton_backend.py` modified +2/-4 (6 lines); hunks: -175,7 +175,7 @@ def __init__(; -333,9 +333,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-1 (3 lines); hunks: -18,6 +18,7; -189,7 +190,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +1/-1 (2 lines); hunks: -314,7 +314,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/model_executor/runner_backend/tc_piecewise_cuda_graph_backend.py` modified +1/-1 (2 lines); hunks: -125,7 +125,7 @@ def build_compilation_config(server_args: ServerArgs) -> Com...; symbols: build_compilation_config
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
@@ -64,7 +64,7 @@ def __init__(self, model_runner: ModelRunner):
-        self.enable_unified_memory = model_runner.server_args.enable_unified_memory
+        self.enable_unified_memory = get_memory().enable_unified_memory
@@ -933,10 +933,8 @@ def __init__(self, model_runner: ModelRunner):
-            assert (
-                model_runner.server_args.mamba_track_interval >= self.mamba_chunk_size
-            ), (
diff -- python/sglang/srt/layers/attention/triton_backend.py
@@ -175,7 +175,7 @@ def __init__(
-        self.enable_lean_attention = model_runner.server_args.enable_lean_attention
+        self.enable_lean_attention = get_exec().kernel.enable_lean_attention
@@ -333,9 +333,7 @@ def __init__(
-            self.split_tile_size = (
-                model_runner.server_args.triton_attention_split_tile_size
-            )
diff -- python/sglang/srt/layers/attention/minicpm/backend.py
@@ -18,6 +18,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +3/-5; `python/sglang/srt/layers/attention/triton_backend.py` modified +2/-4; `python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-1; `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +1/-1; `python/sglang/srt/model_executor/runner_backend/tc_piecewise_cuda_graph_backend.py` modified +1/-1; `python/sglang/srt/lora/backend/chunked_backend.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/attention/triton_backend.py`, `python/sglang/srt/layers/attention/minicpm/backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38113 - [Config] Round 6.5: a namespace declares what it derives, next to what it derives it from

- 链接: https://github.com/sgl-project/sglang/pull/38113
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `aaf9a9576313`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+1116/-377，可读 patch 3030 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +12/-0 (12 lines); hunks: -16,6 +16,8; -91,6 +93,16 @@ def alloc_extend(pool, req_pool_idx: int, seq_len: int):; symbols: alloc_extend, setup_function, teardown_function, test_extend_allocates_at_sparse_boundaries，涉及 `alloc_extend, setup_function, teardown_function`；`python/sglang/srt/model_executor/model_runner.py` modified +15/-13 (28 lines); hunks: -183,8 +183,6; -494,7 +492,10 @@ def init_startup_observability(self) -> None:; symbols: init_startup_observability, _initialize_elastic_ep_joiner, maybe_init_expert_location_metadata, load_model，涉及 `init_startup_observability, _initialize_elastic_ep_joiner, maybe_init_expert_location_metadata`；`python/sglang/srt/model_executor/model_runner_components/load_model_utils.py` modified +10/-11 (21 lines); hunks: -5,7 +5,7; -68,8 +68,8 @@ def maybe_precompile_model_kernels_after_loading(model, device...; symbols: maybe_precompile_model_kernels_after_loading, LoadedModel, maybe_downgrade_dtype_for_legacy_gpu, maybe_trigger_remote_instance_nccl_send_group，涉及 `maybe_precompile_model_kernels_after_loading, LoadedModel, maybe_downgrade_dtype_for_legacy_gpu`；`python/sglang/srt/entrypoints/openai/serving_chat.py` modified +3/-9 (12 lines); hunks: -714,17 +714,11 @@ def _get_parsed_response_fields(; -1768,7 +1762,7 @@ async def _generate_chat_stream(; symbols: _get_parsed_response_fields, _should_return_input_ids, _should_return_output_ids, _continuous_usage_cached_details，涉及 `_get_parsed_response_fields, _should_return_input_ids, _should_return_output_ids`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +12/-0 (12 lines); hunks: -16,6 +16,8; -91,6 +93,16 @@ def alloc_extend(pool, req_pool_idx: int, seq_len: int):; symbols: alloc_extend, setup_function, teardown_function, test_extend_allocates_at_sparse_boundaries
  - `python/sglang/srt/model_executor/model_runner.py` modified +15/-13 (28 lines); hunks: -183,8 +183,6; -494,7 +492,10 @@ def init_startup_observability(self) -> None:; symbols: init_startup_observability, _initialize_elastic_ep_joiner, maybe_init_expert_location_metadata, load_model
  - `python/sglang/srt/model_executor/model_runner_components/load_model_utils.py` modified +10/-11 (21 lines); hunks: -5,7 +5,7; -68,8 +68,8 @@ def maybe_precompile_model_kernels_after_loading(model, device...; symbols: maybe_precompile_model_kernels_after_loading, LoadedModel, maybe_downgrade_dtype_for_legacy_gpu, maybe_trigger_remote_instance_nccl_send_group
  - `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +3/-9 (12 lines); hunks: -714,17 +714,11 @@ def _get_parsed_response_fields(; -1768,7 +1762,7 @@ async def _generate_chat_stream(; symbols: _get_parsed_response_fields, _should_return_input_ids, _should_return_output_ids, _continuous_usage_cached_details
  - `python/sglang/srt/layers/dp_attention.py` modified +10/-1 (11 lines); hunks: -10,6 +10,10; -392,7 +396,12 @@ def initialize_dp_attention(; symbols: initialize_dp_attention
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -16,6 +16,8 @@
+from sglang.srt.runtime_context import publish, reset_context
+from sglang.srt.server_args import ServerArgs
@@ -91,6 +93,16 @@ def alloc_extend(pool, req_pool_idx: int, seq_len: int):
+def setup_function(_):
+    # The cache reads its parallel topology from the context.
+    reset_context()
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -183,8 +183,6 @@
-    is_ep_joiner,
-    is_ep_scale_joiner,
@@ -494,7 +492,10 @@ def init_startup_observability(self) -> None:
-        if not (get_exec().moe.elastic_ep_backend is not None and is_ep_scale_joiner()):
+        if not (
+            get_exec().moe.elastic_ep_backend is not None
diff -- python/sglang/srt/model_executor/model_runner_components/load_model_utils.py
@@ -5,7 +5,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +12/-0
  - runtime: `python/sglang/srt/model_executor/model_runner.py` modified +15/-13; `python/sglang/srt/model_executor/model_runner_components/load_model_utils.py` modified +10/-11; `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +3/-9; `python/sglang/srt/layers/dp_attention.py` modified +10/-1; `python/sglang/srt/models/inkling_common/sconv.py` modified +4/-2; `python/sglang/srt/model_executor/runner/eager_runner.py` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37436 - [Test] Consolidate test cleanup and CI taxonomy (net -11.4K lines)

- 链接: https://github.com/sgl-project/sglang/pull/37436
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`；关联提交 `4d23a4fa6d06`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 199 个文件，+1186/-11813，可读 patch 14286 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides，涉及 `_minicpm_sala_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/minicpm.py
@@ -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any) -> dict:
-        # Literal keys keep the written-field set statically derivable; a loop
-        # variable hides it from the census in test_chain_read_ratchet.py.
+        # Keep the three backend decisions explicit so each resolved field is
+        # easy to review independently.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38295 - Add MiniCPM5-2B cookbook

- 链接: https://github.com/sgl-project/sglang/pull/38295
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`；关联提交 `e4008de757c1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+511/-2，可读 patch 537 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` added +234/-0 (234 lines); hunks: -0,0 +1,234；`docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` added +55/-0 (55 lines); hunks: -0,0 +1,55；`docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` added +220/-0 (220 lines); hunks: -0,0 +1,220; symbols: Transformer，涉及 `Transformer`；`docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` added +234/-0 (234 lines); hunks: -0,0 +1,234
  - `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` added +55/-0 (55 lines); hunks: -0,0 +1,55
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` added +220/-0 (220 lines); hunks: -0,0 +1,220; symbols: Transformer
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b.jsx
@@ -0,0 +1,234 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+//
+// MiniCPM5-2B: 2.5B dense `LlamaForCausalLM` (42 layers, GQA 16Q/2KV, 131072
+// context). Standard architecture — no custom kernels and no model-code fork —
+// so every supported card runs it single-GPU at TP=1 with the stock backend.
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx
@@ -0,0 +1,55 @@
+// One entry per cell `match` tuple (same keys as the config cells).
+//
+// Only the RTX 5090 row carries numbers. They were measured on a single
+// RTX 5090 32GB (`zijiexia-5090-1gpu`, `lmsysorg/sglang:dev` @ 30705c004c) with
+// `python3 -m sglang.bench_serving`, random 1024/1024, against the exact cell
+// command on this page — including `--mem-fraction-static 0.75
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx
@@ -0,0 +1,220 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` added +234/-0; `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` added +55/-0; `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` added +220/-0; `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38375 - [Config] Retire get_global_server_args, and clear the deprecated flags that have a replacement

- 链接: https://github.com/sgl-project/sglang/pull/38375
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`；关联提交 `db272201a2db`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 213 个文件，+626/-893，可读 patch 4500 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +2/-2 (4 lines); hunks: -206,7 +206,7 @@ export const config = {; -225,7 +225,7 @@ export const config = {；`docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -4,7 +4,7；`python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2 (4 lines); hunks: -224,8 +224,8 @@ def _run_mega_routed(; symbols: _run_mega_routed，涉及 `_run_mega_routed`；`python/sglang/srt/layers/communicator.py` modified +1/-1 (2 lines); hunks: -1378,7 +1378,7 @@ def _gather_hidden_states_and_residual_moe(; symbols: _gather_hidden_states_and_residual_moe，涉及 `_gather_hidden_states_and_residual_moe`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +2/-2 (4 lines); hunks: -206,7 +206,7 @@ export const config = {; -225,7 +225,7 @@ export const config = {
  - `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -4,7 +4,7
  - `python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2 (4 lines); hunks: -224,8 +224,8 @@ def _run_mega_routed(; symbols: _run_mega_routed
  - `python/sglang/srt/layers/communicator.py` modified +1/-1 (2 lines); hunks: -1378,7 +1378,7 @@ def _gather_hidden_states_and_residual_moe(; symbols: _gather_hidden_states_and_residual_moe
  - `python/sglang/srt/layers/radix_attention.py` modified +1/-1 (2 lines); hunks: -314,7 +314,7 @@ def _unified_attention_with_output_impl(; symbols: _unified_attention_with_output_impl
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b.jsx
@@ -206,7 +206,7 @@ export const config = {
-        "--cuda-graph-max-bs 128",
+        "--cuda-graph-max-bs-decode 128",
@@ -225,7 +225,7 @@ export const config = {
-        "--cuda-graph-max-bs 128",
+        "--cuda-graph-max-bs-decode 128",
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx
@@ -4,7 +4,7 @@
-// --cuda-graph-max-bs 128`, which is what keeps concurrency 64 and 128
+// --cuda-graph-max-bs-decode 128`, which is what keeps concurrency 64 and 128
diff -- python/sglang/srt/layers/moe/mega_moe.py
@@ -224,8 +224,8 @@ def _run_mega_routed(
-        f"{num_max_tokens_per_rank}; raise the env var or shrink "
-        f"cuda_graph_max_bs / chunked_prefill_size accordingly"
+        f"{num_max_tokens_per_rank}; raise the env var or lower "
+        f"--cuda-graph-max-bs-decode / --chunked-prefill-size accordingly"
diff -- python/sglang/srt/layers/communicator.py
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +2/-2; `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1
  - runtime: `python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2; `python/sglang/srt/layers/communicator.py` modified +1/-1; `python/sglang/srt/layers/radix_attention.py` modified +1/-1; `python/sglang/srt/model_executor/model_runner.py` modified +0/-1; `python/sglang/srt/server_args.py` modified +34/-184; `python/sglang/srt/arg_groups/argparse_actions.py` modified +42/-11
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/mega_moe.py`, `python/sglang/srt/layers/communicator.py`, `python/sglang/srt/layers/radix_attention.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38404 - [Deps] Retire the CUDA 12 lane

- 链接: https://github.com/sgl-project/sglang/pull/38404
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`；关联提交 `52c191da5239`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+171/-738，可读 patch 1671 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +2/-1 (3 lines); hunks: -32,7 +32,8 @@ Pull the nightly Docker image (rolling tag, tracks `main`):；`python/sglang/kernels/aot/rename_wheels.sh` modified +2/-6 (8 lines); hunks: -1,17 +1,13；`python/sglang/kernels/aot/python/sgl_kernel/load_utils.py` modified +1/-6 (7 lines); hunks: -167,12 +167,7 @@ def _load_architecture_specific_ops():; symbols: _load_architecture_specific_ops，涉及 `_load_architecture_specific_ops`；`python/sglang/kernels/aot/Dockerfile` modified +1/-2 (3 lines); hunks: -98,8 +98,7 @@ RUN --mount=type=cache,id=sgl-kernel-pip,target=/root/.cache/p...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +2/-1 (3 lines); hunks: -32,7 +32,8 @@ Pull the nightly Docker image (rolling tag, tracks `main`):
  - `python/sglang/kernels/aot/rename_wheels.sh` modified +2/-6 (8 lines); hunks: -1,17 +1,13
  - `python/sglang/kernels/aot/python/sgl_kernel/load_utils.py` modified +1/-6 (7 lines); hunks: -167,12 +167,7 @@ def _load_architecture_specific_ops():; symbols: _load_architecture_specific_ops
  - `python/sglang/kernels/aot/Dockerfile` modified +1/-2 (3 lines); hunks: -98,8 +98,7 @@ RUN --mount=type=cache,id=sgl-kernel-pip,target=/root/.cache/p...
  - `python/sglang/kernels/jit/utils/arch.py` modified +1/-1 (2 lines); hunks: -42,7 +42,7 @@ def _jit_cuda_version() -> tuple[int, ...]:; symbols: _jit_cuda_version
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx
@@ -32,7 +32,8 @@ Pull the nightly Docker image (rolling tag, tracks `main`):
-# CUDA 12 (Ampere or older drivers)
+# CUDA 12 (Ampere or older drivers). Final build: the CUDA 12 lane is retired,
+# so this tag no longer tracks main.
diff -- python/sglang/kernels/aot/rename_wheels.sh
@@ -1,17 +1,13 @@
-# Align CUDA wheel filenames (+cu124/+cu129/+cu130) with internal METADATA Version and
+# Align CUDA wheel filenames (+cu130) with internal METADATA Version and
-    if ls /usr/local/ 2>/dev/null | grep -q "12.4"; then
-        echo "+cu124"
-    elif ls /usr/local/ 2>/dev/null | grep -q "12.9"; then
-        echo "+cu129"
diff -- python/sglang/kernels/aot/python/sgl_kernel/load_utils.py
@@ -167,12 +167,7 @@ def _load_architecture_specific_ops():
-    if cuda_version and cuda_version.startswith("12"):
-        install_hint = (
-            "pip install sglang-kernel --index-url https://docs.sglang.ai/whl/cu129/"
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +2/-1
  - runtime: `python/sglang/kernels/aot/rename_wheels.sh` modified +2/-6; `python/sglang/kernels/aot/python/sgl_kernel/load_utils.py` modified +1/-6; `python/sglang/kernels/aot/Dockerfile` modified +1/-2; `python/sglang/kernels/jit/utils/arch.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/aot/rename_wheels.sh`, `python/sglang/kernels/aot/python/sgl_kernel/load_utils.py`, `python/sglang/kernels/aot/Dockerfile`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40357 - [MM] Keep scheduler padding in packed token arrays

- 链接: https://github.com/sgl-project/sglang/pull/40357
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `b77833c50462`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 64 个文件，+376/-110，可读 patch 1458 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +5/-4 (9 lines); hunks: -22,6 +22,7; -983,7 +984,7 @@ def get_image_feature(self, items: List[MultimodalDataItem])...; symbols: get_image_feature, pad_input_ids，涉及 `get_image_feature, pad_input_ids`；`python/sglang/srt/models/minicpmo.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -1518,7 +1519,7 @@ def init_resampler(; symbols: init_resampler, pad_input_ids，涉及 `init_resampler, pad_input_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +5/-4 (9 lines); hunks: -22,6 +22,7; -983,7 +984,7 @@ def get_image_feature(self, items: List[MultimodalDataItem])...; symbols: get_image_feature, pad_input_ids
  - `python/sglang/srt/models/minicpmo.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -1518,7 +1519,7 @@ def init_resampler(; symbols: init_resampler, pad_input_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -22,6 +22,7 @@
+from array import array
@@ -983,7 +984,7 @@ def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
-    def pad_input_ids(self, input_ids: List[int], image_inputs: MultimodalInputs):
+    def pad_input_ids(self, input_ids: array, image_inputs: MultimodalInputs) -> array:
@@ -1149,7 +1150,7 @@ def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
-    def pad_input_ids(self, input_ids: List[int], image_inputs: MultimodalInputs):
diff -- python/sglang/srt/models/minicpmo.py
@@ -16,6 +16,7 @@
+from array import array
@@ -1518,7 +1519,7 @@ def init_resampler(
-    def pad_input_ids(self, input_ids: List[int], mm_input: MultimodalInputs):
+    def pad_input_ids(self, input_ids: array, mm_input: MultimodalInputs) -> array:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +5/-4; `python/sglang/srt/models/minicpmo.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- 链接: https://github.com/sgl-project/sglang/pull/40971
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`, `python/sglang/srt/arg_groups/model_overrides/minicpmv.py`；关联提交 `f766397f2eda`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+256/-1199，可读 patch 2483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4；`python/sglang/srt/arg_groups/model_overrides/minicpmv.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
  - `python/sglang/srt/arg_groups/model_overrides/minicpmv.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/minicpm.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for minicpm.
-Architectures: MiniCPMForCausalLM, MiniCPMSALAForCausalLM.
-"""
+"""Config-time override declarations for minicpm."""
diff -- python/sglang/srt/arg_groups/model_overrides/minicpmv.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for minicpmv.
-Architectures: MiniCPMV4_6ForConditionalGeneration.
-"""
+"""Config-time override declarations for minicpmv."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +1/-4; `python/sglang/srt/arg_groups/model_overrides/minicpmv.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`, `python/sglang/srt/arg_groups/model_overrides/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41243 - [Refactor] Restore logical kernel groups and test organization

- 链接: https://github.com/sgl-project/sglang/pull/41243
- 状态/时间: merged / 2026-09-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minicpm_sala/__init__.py`, `python/sglang/kernels/ops/attention/minicpm_sala/get_block_table.py`, `python/sglang/srt/layers/attention/minicpm/backend.py`, `test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py` 等 6 个文件；关联提交 `38ec649048df`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 357 个文件，+4018/-4973，可读 patch 10150 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minicpm/backend.py` modified +1/-1 (2 lines); hunks: -30,7 +30,7；`python/sglang/srt/layers/communication/__init__.py` added +1/-0 (1 lines); hunks: -0,0 +1；`python/sglang/kernels/ops/gemm/__init__.py` modified +137/-0 (137 lines); hunks: -422,3 +422,140 @@ def kimi_k3_tiny_gemm(x: torch.Tensor, w: torch.Tensor) ->...; symbols: kimi_k3_tiny_gemm，涉及 `kimi_k3_tiny_gemm`；`python/sglang/kernels/ops/moe/__init__.py` modified +66/-0 (66 lines); hunks: -245,3 +245,69 @@ def situ_and_mul_masked_post_quant(; symbols: situ_and_mul_masked_post_quant，涉及 `situ_and_mul_masked_post_quant`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minicpm/backend.py` modified +1/-1 (2 lines); hunks: -30,7 +30,7
  - `python/sglang/srt/layers/communication/__init__.py` added +1/-0 (1 lines); hunks: -0,0 +1
  - `python/sglang/kernels/ops/gemm/__init__.py` modified +137/-0 (137 lines); hunks: -422,3 +422,140 @@ def kimi_k3_tiny_gemm(x: torch.Tensor, w: torch.Tensor) ->...; symbols: kimi_k3_tiny_gemm
  - `python/sglang/kernels/ops/moe/__init__.py` modified +66/-0 (66 lines); hunks: -245,3 +245,69 @@ def situ_and_mul_masked_post_quant(; symbols: situ_and_mul_masked_post_quant
  - `python/sglang/kernels/ops/attention/__init__.py` modified +61/-1 (62 lines); hunks: -184,7 +184,6 @@ def qwen38_qsa_sm121_varlen(; -287,3 +286,64 @@ def qwen38_qsa_sm121_varlen(; symbols: qwen38_qsa_sm121_varlen
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minicpm/backend.py
@@ -30,7 +30,7 @@
-from sglang.kernels.ops.minicpm_sala import get_block_table
+from sglang.kernels.ops.attention.minicpm_sala import get_block_table
diff -- python/sglang/srt/layers/communication/__init__.py
@@ -0,0 +1 @@
+"""Runtime integration and state for fused communication operators."""
diff -- python/sglang/kernels/ops/gemm/__init__.py
@@ -422,3 +422,140 @@ def kimi_k3_tiny_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
+# Public entry points inventoried by logical operator group (RFC #29630).
+register_kernel(
+    KernelSpec(
+        op="gemm.linear_bf16_fp32",
+        backend=KernelBackend.TORCH,
+        target="sglang.kernels.ops.gemm.bf16_fp32:_linear_bf16_fp32_cublas",
diff -- python/sglang/kernels/ops/moe/__init__.py
@@ -245,3 +245,69 @@ def situ_and_mul_masked_post_quant(
+# Public entry points inventoried by logical operator group (RFC #29630).
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minicpm/backend.py` modified +1/-1; `python/sglang/srt/layers/communication/__init__.py` added +1/-0; `python/sglang/kernels/ops/gemm/__init__.py` modified +137/-0; `python/sglang/kernels/ops/moe/__init__.py` modified +66/-0; `python/sglang/kernels/ops/attention/__init__.py` modified +61/-1; `python/sglang/kernels/ops/memory/__init__.py` modified +36/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/layers/communication/__init__.py`, `python/sglang/kernels/ops/gemm/__init__.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41818 - [Feature] Add --attn-dp-size and deprecate --enable-dp-attention

- 链接: https://github.com/sgl-project/sglang/pull/41818
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`；关联提交 `a9c97c9f6973`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 366 个文件，+1697/-1900，可读 patch 11488 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -8,13 +8,13; symbols: _minicpm_sala_overrides，涉及 `_minicpm_sala_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -8,13 +8,13; symbols: _minicpm_sala_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/minicpm.py
@@ -8,13 +8,13 @@
-from sglang.srt.runtime_context import get_platform
+from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
-    if cfg.enable_dp_attention:
+    if attn_dp_enabled_of(cfg):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42295 - [Session] Run streaming sessions only on `UnifiedRadixCache`; reject unverified tree caches

- 链接: https://github.com/sgl-project/sglang/pull/42295
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `a8b54f138e37`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+150/-409，可读 patch 991 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +8/-6 (14 lines); hunks: -1,3 +1,4; -15,6 +16,7; symbols: test_streaming_session_release_frees_compressed_slots，涉及 `test_streaming_session_release_frees_compressed_slots`；`python/sglang/srt/session/streaming_session.py` modified +53/-308 (361 lines); hunks: -8,15 +8,9; -25,19 +19,14; symbols: _VirtualNode, restore_to_req, _is_streaming, StreamingSession，涉及 `_VirtualNode, restore_to_req, _is_streaming`；`python/sglang/srt/mem_cache/registry.py` modified +17/-14 (31 lines); hunks: -81,9 +81,12 @@ def default_radix_cache_factory(ctx: TreeCacheBuildContext) -...; -278,25 +281,25 @@ def create_tree_cache(ctx: TreeCacheBuildContext) -> BaseP...; symbols: default_radix_cache_factory, create_tree_cache，涉及 `default_radix_cache_factory, create_tree_cache`；`python/sglang/srt/managers/schedule_policy.py` modified +4/-10 (14 lines); hunks: -1188,19 +1188,13 @@ def add_chunked_req(self, req: Req):; symbols: add_chunked_req, _lock_node, add_one_req_ignore_eos，涉及 `add_chunked_req, _lock_node, add_one_req_ignore_eos`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +8/-6 (14 lines); hunks: -1,3 +1,4; -15,6 +16,7; symbols: test_streaming_session_release_frees_compressed_slots
  - `python/sglang/srt/session/streaming_session.py` modified +53/-308 (361 lines); hunks: -8,15 +8,9; -25,19 +19,14; symbols: _VirtualNode, restore_to_req, _is_streaming, StreamingSession
  - `python/sglang/srt/mem_cache/registry.py` modified +17/-14 (31 lines); hunks: -81,9 +81,12 @@ def default_radix_cache_factory(ctx: TreeCacheBuildContext) -...; -278,25 +281,25 @@ def create_tree_cache(ctx: TreeCacheBuildContext) -> BaseP...; symbols: default_radix_cache_factory, create_tree_cache
  - `python/sglang/srt/managers/schedule_policy.py` modified +4/-10 (14 lines); hunks: -1188,19 +1188,13 @@ def add_chunked_req(self, req: Req):; symbols: add_chunked_req, _lock_node, add_one_req_ignore_eos
  - `python/sglang/srt/mem_cache/unified_radix_cache.py` modified +3/-10 (13 lines); hunks: -242,12 +242,8 @@ def __init__(; -3531,10 +3527,7 @@ def ensure_session_generation(self, session_id: str) -> int:; symbols: __init__, ensure_session_generation, release_radix_session, supports_streaming_session
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -1,3 +1,4 @@
+import functools
@@ -15,6 +16,7 @@
+from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
@@ -240,13 +242,13 @@ def test_streaming_session_release_frees_compressed_slots():
-    session = StreamingSession(
-        SimpleNamespace(
diff -- python/sglang/srt/session/streaming_session.py
@@ -8,15 +8,9 @@
-    BasePrefixCache,
-    CacheRequestHandle,
-    CacheRequestOutcome,
-    EvictParams,
-    EvictResult,
-    InitLoadBackParams,
diff -- python/sglang/srt/mem_cache/registry.py
@@ -81,9 +81,12 @@ def default_radix_cache_factory(ctx: TreeCacheBuildContext) -> BasePrefixCache:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +8/-6
  - runtime: `python/sglang/srt/session/streaming_session.py` modified +53/-308; `python/sglang/srt/mem_cache/registry.py` modified +17/-14; `python/sglang/srt/managers/schedule_policy.py` modified +4/-10; `python/sglang/srt/mem_cache/unified_radix_cache.py` modified +3/-10; `python/sglang/srt/mem_cache/base_prefix_cache.py` modified +0/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42354 - [mem_cache] Run mamba models on `UnifiedRadixCache` when the radix cache is disabled

- 链接: https://github.com/sgl-project/sglang/pull/42354
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `df53c978f147`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+81/-80，可读 patch 328 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +6/-3 (9 lines); hunks: -188,8 +188,9 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; -213,7 +214,9 @@ def test_hybrid_pool_stats_exclude_reserved_slots():; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_hybrid_pool_stats_exclude_reserved_slots，涉及 `test_reserved_slots_are_excluded_from_full_pool_invariant, test_hybrid_pool_stats_exclude_reserved_slots`；`python/sglang/srt/hardware_backend/mlx/kv_cache/auxiliary_state.py` modified +2/-27 (29 lines); hunks: -216,21 +216,8 @@ def has_snapshot(self, index: Any) -> bool:; -240,15 +227,13 @@ def __init__(; symbols: has_snapshot, MlxAuxiliaryStateReqToTokenPool, __init__, free_auxiliary_state_cache，涉及 `has_snapshot, MlxAuxiliaryStateReqToTokenPool, __init__`；`python/sglang/srt/mem_cache/registry.py` modified +13/-3 (16 lines); hunks: -84,9 +84,12 @@ def default_radix_cache_factory(ctx: TreeCacheBuildContext) -...; -292,6 +295,13 @@ def create_tree_cache(ctx: TreeCacheBuildContext) -> BasePr...; symbols: default_radix_cache_factory, create_tree_cache，涉及 `default_radix_cache_factory, create_tree_cache`；`python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +3/-9 (12 lines); hunks: -101,15 +101,9 @@ def _check_full_pool(self, ps: PoolStats, uncached: int = 0...; symbols: _check_full_pool，涉及 `_check_full_pool`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +6/-3 (9 lines); hunks: -188,8 +188,9 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; -213,7 +214,9 @@ def test_hybrid_pool_stats_exclude_reserved_slots():; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_hybrid_pool_stats_exclude_reserved_slots
  - `python/sglang/srt/hardware_backend/mlx/kv_cache/auxiliary_state.py` modified +2/-27 (29 lines); hunks: -216,21 +216,8 @@ def has_snapshot(self, index: Any) -> bool:; -240,15 +227,13 @@ def __init__(; symbols: has_snapshot, MlxAuxiliaryStateReqToTokenPool, __init__, free_auxiliary_state_cache
  - `python/sglang/srt/mem_cache/registry.py` modified +13/-3 (16 lines); hunks: -84,9 +84,12 @@ def default_radix_cache_factory(ctx: TreeCacheBuildContext) -...; -292,6 +295,13 @@ def create_tree_cache(ctx: TreeCacheBuildContext) -> BasePr...; symbols: default_radix_cache_factory, create_tree_cache
  - `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +3/-9 (12 lines); hunks: -101,15 +101,9 @@ def _check_full_pool(self, ps: PoolStats, uncached: int = 0...; symbols: _check_full_pool
  - `python/sglang/srt/mem_cache/common.py` modified +1/-9 (10 lines); hunks: -13,7 +13,7; -334,14 +334,6 @@ def release_kv_cache(req: Req, tree_cache: BasePrefixCache,...; symbols: release_kv_cache
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -188,8 +188,9 @@ def test_reserved_slots_are_excluded_from_full_pool_invariant():
-            supports_mamba=lambda: False,
-            protected_size=lambda: 0,
+            supports_mamba=lambda: True,
+            supports_prefix_sharing=lambda: False,
+            full_protected_size=lambda: 0,
@@ -213,7 +214,9 @@ def test_hybrid_pool_stats_exclude_reserved_slots():
diff -- python/sglang/srt/hardware_backend/mlx/kv_cache/auxiliary_state.py
@@ -216,21 +216,8 @@ def has_snapshot(self, index: Any) -> bool:
-    """Req-to-token pool with MLX auxiliary-state slot bookkeeping.
-    Auxiliary-slot release has exactly one owner per configuration:
-    * Radix cache enabled: the ``MlxAuxiliaryStateComponent`` of the unified
-      radix cache owns release — on finish it either frees the slot or
-      transfers it to the tree, nulling ``req.kv.mamba_pool_idx`` before the
-      request row is freed. The pool must NOT free auxiliary slots itself.
diff -- python/sglang/srt/mem_cache/registry.py
@@ -84,9 +84,12 @@ def default_radix_cache_factory(ctx: TreeCacheBuildContext) -> BasePrefixCache:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +6/-3
  - runtime: `python/sglang/srt/hardware_backend/mlx/kv_cache/auxiliary_state.py` modified +2/-27; `python/sglang/srt/mem_cache/registry.py` modified +13/-3; `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +3/-9; `python/sglang/srt/mem_cache/common.py` modified +1/-9; `python/sglang/srt/disaggregation/decode.py` modified +3/-5; `python/sglang/srt/managers/schedule_policy.py` modified +4/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42539 - [Session] Count streaming session KV by owner in pool accounting

- 链接: https://github.com/sgl-project/sglang/pull/42539
- 状态/时间: merged / 2026-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `503b8985401b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+127/-198，可读 patch 562 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2 (2 lines); hunks: -227,8 +227,6 @@ def test_hybrid_pool_stats_exclude_reserved_slots():; symbols: test_hybrid_pool_stats_exclude_reserved_slots，涉及 `test_hybrid_pool_stats_exclude_reserved_slots`；`python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +36/-69 (105 lines); hunks: -19,13 +19,14; -39,6 +40,7; symbols: SchedulerInvariantChecker, _check_full_pool, _check_mamba_pool_with_int8, _get_total_uncached_sizes，涉及 `SchedulerInvariantChecker, _check_full_pool, _check_mamba_pool_with_int8`；`python/sglang/srt/session/streaming_session.py` modified +0/-62 (62 lines); hunks: -14,7 +14,6; -265,67 +264,6 @@ def release_session(self, session_id: str) -> None:; symbols: release_session, session_held_tokens, session_held_full_tokens, session_held_swa_tokens，涉及 `release_session, session_held_tokens, session_held_full_tokens`；`python/sglang/srt/managers/scheduler_components/pool_stats_observer.py` modified +36/-24 (60 lines); hunks: -5,15 +5,17; -22,6 +24,28; symbols: SchedulerStats, kv_private_tokens, kv_private_swa_tokens, kv_mamba_slots，涉及 `SchedulerStats, kv_private_tokens, kv_private_swa_tokens`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2 (2 lines); hunks: -227,8 +227,6 @@ def test_hybrid_pool_stats_exclude_reserved_slots():; symbols: test_hybrid_pool_stats_exclude_reserved_slots
  - `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +36/-69 (105 lines); hunks: -19,13 +19,14; -39,6 +40,7; symbols: SchedulerInvariantChecker, _check_full_pool, _check_mamba_pool_with_int8, _get_total_uncached_sizes
  - `python/sglang/srt/session/streaming_session.py` modified +0/-62 (62 lines); hunks: -14,7 +14,6; -265,67 +264,6 @@ def release_session(self, session_id: str) -> None:; symbols: release_session, session_held_tokens, session_held_full_tokens, session_held_swa_tokens
  - `python/sglang/srt/managers/scheduler_components/pool_stats_observer.py` modified +36/-24 (60 lines); hunks: -5,15 +5,17; -22,6 +24,28; symbols: SchedulerStats, kv_private_tokens, kv_private_swa_tokens, kv_mamba_slots
  - `python/sglang/srt/mem_cache/base_prefix_cache.py` modified +5/-15 (20 lines); hunks: -32,7 +32,7; -651,20 +651,10 @@ def release_session(self, session_id: str) -> None:; symbols: release_session, release_radix_session, session_held_tokens, session_held_full_tokens
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -227,8 +227,6 @@ def test_hybrid_pool_stats_exclude_reserved_slots():
-        get_last_batch=lambda: None,
-        get_running_batch=lambda: None,
diff -- python/sglang/srt/managers/scheduler_components/invariant_checker.py
@@ -19,13 +19,14 @@
+    kv_private_swa_tokens,
+    kv_private_tokens,
-from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
@@ -39,6 +40,7 @@
+    from sglang.srt.managers.schedule_batch import Req
@@ -65,7 +67,7 @@ class SchedulerInvariantChecker:
diff -- python/sglang/srt/session/streaming_session.py
@@ -14,7 +14,6 @@
-from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
@@ -265,67 +264,6 @@ def release_session(self, session_id: str) -> None:
-    def session_held_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
-        """KV tokens held by idle session slots; a slot whose pool idx is in
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2
  - runtime: `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +36/-69; `python/sglang/srt/session/streaming_session.py` modified +0/-62; `python/sglang/srt/managers/scheduler_components/pool_stats_observer.py` modified +36/-24; `python/sglang/srt/mem_cache/base_prefix_cache.py` modified +5/-15; `python/sglang/srt/mem_cache/unified_radix_cache.py` modified +3/-15; `python/sglang/srt/managers/scheduler.py` modified +0/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42686 - [mem_cache] Hold a request's tree lock as one `TreeLock`

- 链接: https://github.com/sgl-project/sglang/pull/42686
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `c7f3ae1dd598`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+245/-430，可读 patch 1731 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-0 (1 lines); hunks: -247,6 +247,7 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: test_streaming_session_release_frees_compressed_slots，涉及 `test_streaming_session_release_frees_compressed_slots`；`python/sglang/srt/mem_cache/unified_radix_cache.py` modified +25/-35 (60 lines); hunks: -29,6 +29,7; -93,7 +94,7; symbols: _record_dropped_tokens, inc_lock_ref, dec_lock_ref, _dec_req_lock，涉及 `_record_dropped_tokens, inc_lock_ref, dec_lock_ref`；`python/sglang/srt/session/streaming_session.py` modified +12/-42 (54 lines); hunks: -8,11 +8,9; -41,25 +39,20 @@ class SessionSlot:; symbols: SessionSlot, _is_streaming, is_virtual_node, _move_tree_lock，涉及 `SessionSlot, _is_streaming, is_virtual_node`；`python/sglang/srt/disaggregation/decode_hicache_mixin.py` modified +15/-36 (51 lines); hunks: -161,7 +161,7 @@ def _hicache_pending_restore_tokens(self) -> int:; -192,19 +192,14 @@ def _clean_hicache_prefetch_resources(self, decode_req: De...; symbols: _hicache_pending_restore_tokens, _clean_hicache_prefetch_resources, _try_hicache_queue_load_back，涉及 `_hicache_pending_restore_tokens, _clean_hicache_prefetch_resources, _try_hicache_queue_load_back`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-0 (1 lines); hunks: -247,6 +247,7 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: test_streaming_session_release_frees_compressed_slots
  - `python/sglang/srt/mem_cache/unified_radix_cache.py` modified +25/-35 (60 lines); hunks: -29,6 +29,7; -93,7 +94,7; symbols: _record_dropped_tokens, inc_lock_ref, dec_lock_ref, _dec_req_lock
  - `python/sglang/srt/session/streaming_session.py` modified +12/-42 (54 lines); hunks: -8,11 +8,9; -41,25 +39,20 @@ class SessionSlot:; symbols: SessionSlot, _is_streaming, is_virtual_node, _move_tree_lock
  - `python/sglang/srt/disaggregation/decode_hicache_mixin.py` modified +15/-36 (51 lines); hunks: -161,7 +161,7 @@ def _hicache_pending_restore_tokens(self) -> int:; -192,19 +192,14 @@ def _clean_hicache_prefetch_resources(self, decode_req: De...; symbols: _hicache_pending_restore_tokens, _clean_hicache_prefetch_resources, _try_hicache_queue_load_back
  - `python/sglang/srt/disaggregation/decode.py` modified +11/-25 (36 lines); hunks: -83,8 +83,8; -147,7 +147,7 @@ def _bind_root_prefix(req: Req, tree_cache: BasePrefixCache)...; symbols: _bind_root_prefix, DecodeRequest, _prealloc_reservation_fits, _release_matched_prefix_lock
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -247,6 +247,7 @@ def test_streaming_session_release_frees_compressed_slots():
+        unlock=lambda lock: None,
diff -- python/sglang/srt/mem_cache/unified_radix_cache.py
@@ -29,6 +29,7 @@
+    TreeLock,
@@ -93,7 +94,7 @@
-from sglang.srt.session.streaming_session import StreamingSession
+from sglang.srt.session.streaming_session import StreamingSession, is_virtual_node
@@ -975,9 +976,6 @@ def _record_dropped_tokens(self, dropped_tokens: int, reason: str) -> None:
-        result = self.session.try_inc_lock_ref(node_id)
diff -- python/sglang/srt/session/streaming_session.py
@@ -8,11 +8,9 @@
-    DecLockRefParams,
-    DecLockRefResult,
-    IncLockRefResult,
+    TreeLock,
@@ -41,25 +39,20 @@ class SessionSlot:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-0
  - runtime: `python/sglang/srt/mem_cache/unified_radix_cache.py` modified +25/-35; `python/sglang/srt/session/streaming_session.py` modified +12/-42; `python/sglang/srt/disaggregation/decode_hicache_mixin.py` modified +15/-36; `python/sglang/srt/disaggregation/decode.py` modified +11/-25; `python/sglang/srt/mem_cache/base_prefix_cache.py` modified +17/-5; `python/sglang/srt/managers/schedule_batch.py` modified +5/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42588 - [Refactor] Retain process groups in parallel linear layers

- 链接: https://github.com/sgl-project/sglang/pull/42588
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`；关联提交 `64c7f65eaccc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 55 个文件，+1244/-738，可读 patch 3897 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +2/-1 (3 lines); hunks: -277,7 +277,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +2/-1 (3 lines); hunks: -277,7 +277,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -277,7 +277,8 @@ def __init__(
-                self.o_norm.weight, {"weight_loader": sharded_weight_loader(0)}
+                self.o_norm.weight,
+                {"weight_loader": sharded_weight_loader(0, parallel_group="tp")},
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43829 - docs: add MiniCPM-V 4.7 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/43829
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx`；关联提交 `5eda6b7e6744`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+882/-2，可读 patch 908 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx` added +276/-0 (276 lines); hunks: -0,0 +1,276；`docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` added +202/-0 (202 lines); hunks: -0,0 +1,202；`docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` added +402/-0 (402 lines); hunks: -0,0 +1,402；`docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx` added +276/-0 (276 lines); hunks: -0,0 +1,276
  - `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` added +202/-0 (202 lines); hunks: -0,0 +1,202
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` added +402/-0 (402 lines); hunks: -0,0 +1,402
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx
@@ -0,0 +1,276 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+//
+// Every cell carries `--mamba-radix-cache-strategy extra_buffer` for the GDN
+// hybrid backbone. FP8 / INT4 are 35B-A3B checkpoints only. Every recipe is
+// single-GPU. H100 has no 35B-A3B BF16 cell: its ~66 GB of weights exceed the
diff -- docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx
@@ -0,0 +1,202 @@
+// Speed: `python3 -m sglang.bench_serving --flush-cache` against the exact cell
+// command on one GPU, PR #41993 head on top of nightly main, so sglang_version
+// names the PR rather than a release. Base rows use random 8192/1024; DSPARK
+// rows use sharegpt, because random tokens collapse draft acceptance.
+// tokens_per_sec_per_gpu is bench_serving's total (input+output) throughput;
+// sharegpt has no fixed in/out ratio, so it is read from the logs, not derived.
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx
@@ -0,0 +1,402 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx` added +276/-0; `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` added +202/-0; `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` added +402/-0; `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #41993 - [Feat] MiniCPM-V-4.7: add model support

- 链接: https://github.com/sgl-project/sglang/pull/41993
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minicpmv.py`, `python/sglang/srt/configs/minicpmv4_6.py`, `python/sglang/srt/configs/minicpmv4_7.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpmv4_6.py` 等 6 个文件；关联提交 `2a08e261ecd4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+714/-74，可读 patch 1210 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minicpmv4_7.py` added +347/-0 (347 lines); hunks: -0,0 +1,347; symbols: _parse_mm_processor_kwargs, _llm_grid, build_image_bounds, _frame_end，涉及 `_parse_mm_processor_kwargs, _llm_grid, build_image_bounds`；`python/sglang/srt/models/minicpmv.py` modified +137/-26 (163 lines); hunks: -21,10 +21,11; -45,10 +46,12; symbols: forward, get_version_by_config, __init__, init_llm，涉及 `forward, get_version_by_config, __init__`；`python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +85/-35 (120 lines); hunks: -17,6 +17,7; -31,6 +32,10; symbols: _reshape_by_patch, _flatten_patches, _layout_namespace, MiniCPMV4_6ImageProcessor，涉及 `_reshape_by_patch, _flatten_patches, _layout_namespace`；`python/sglang/srt/configs/minicpmv4_7.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: MiniCPMV4_7Config, __init__，涉及 `MiniCPMV4_7Config, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minicpmv4_7.py` added +347/-0 (347 lines); hunks: -0,0 +1,347; symbols: _parse_mm_processor_kwargs, _llm_grid, build_image_bounds, _frame_end
  - `python/sglang/srt/models/minicpmv.py` modified +137/-26 (163 lines); hunks: -21,10 +21,11; -45,10 +46,12; symbols: forward, get_version_by_config, __init__, init_llm
  - `python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +85/-35 (120 lines); hunks: -17,6 +17,7; -31,6 +32,10; symbols: _reshape_by_patch, _flatten_patches, _layout_namespace, MiniCPMV4_6ImageProcessor
  - `python/sglang/srt/configs/minicpmv4_7.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: MiniCPMV4_7Config, __init__
  - `python/sglang/srt/configs/minicpmv4_6.py` modified +9/-7 (16 lines); hunks: -17,7 +17,7; -54,15 +54,17 @@ def __init__(; symbols: MiniCPMV4_6VisionConfig, __init__, _resolve_text_config_class, import
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minicpmv4_7.py
@@ -0,0 +1,347 @@
+# Copyright 2026 The SGLang team.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/models/minicpmv.py
@@ -21,10 +21,11 @@
+import re
-from itertools import chain
+from itertools import chain, groupby
@@ -45,10 +46,12 @@
+from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
+    MultiModalityDataPaddingPatternMultimodalTokens,
diff -- python/sglang/srt/multimodal/processors/minicpmv4_6.py
@@ -17,6 +17,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minicpmv4_7.py` added +347/-0; `python/sglang/srt/models/minicpmv.py` modified +137/-26; `python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +85/-35; `python/sglang/srt/configs/minicpmv4_7.py` added +22/-0; `python/sglang/srt/configs/minicpmv4_6.py` modified +9/-7; `python/sglang/srt/arg_groups/model_overrides/minicpmv.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/minicpmv4_7.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpmv4_6.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44310 - [Doc] cookbook: refresh MiniCPM-V 4.7 DSPARK benchmarks at the final model PR head

- 链接: https://github.com/sgl-project/sglang/pull/44310
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`；关联提交 `9baace84567d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+22/-72，可读 patch 169 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +20/-20 (40 lines); hunks: -30,11 +30,11 @@ export const benchmarks = [; -54,11 +54,11 @@ export const benchmarks = [；`docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +2/-52 (54 lines); hunks: -126,58 +126,8 @@ OpenBMB also publishes AWQ, GPTQ, and GGUF exports and a 1B...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +20/-20 (40 lines); hunks: -30,11 +30,11 @@ export const benchmarks = [; -54,11 +54,11 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +2/-52 (54 lines); hunks: -126,58 +126,8 @@ OpenBMB also publishes AWQ, GPTQ, and GGUF exports and a 1B...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx
@@ -30,11 +30,11 @@ export const benchmarks = [
-        ttft_ms: 56.8, tpot_ms: 2.02, tokens_per_sec_per_gpu: 1003 },
+        ttft_ms: 57.97, tpot_ms: 1.92, tokens_per_sec_per_gpu: 1020 },
-        ttft_ms: 85.2, tpot_ms: 5.73, tokens_per_sec_per_gpu: 6745 },
+        ttft_ms: 248.32, tpot_ms: 7.48, tokens_per_sec_per_gpu: 5452 },
-    notes: "1×GB300, TP=1, DSPARK with openbmb/MiniCPM-V-4.7-1B-DSpark. Speed: bench_serving sharegpt, --flush-cache. GSM8K stop rate 99.92% (one of 1,319 requests did not emit EO
+    notes: "1×GB300, TP=1, DSPARK with openbmb/MiniCPM-V-4.7-1B-DSpark. Speed: bench_serving sharegpt, --flush-cache. GSM8K stop rate 99.92% (one of 1,319 requests did not emit EO
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx
@@ -126,58 +126,8 @@ OpenBMB also publishes AWQ, GPTQ, and GGUF exports and a 1B int4 checkpoint. The
-- The **DSPARK** row adds `--speculative-algorithm DSPARK` and `--speculative-draft-model-path` pointing at the variant's DSpark checkpoint. On GB300, turn it on only for 35B-A3B
-<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
-  <colgroup>
-    <col style={{width: "20%"}} />
-    <col style={{width: "20%"}} />
-    <col style={{width: "20%"}} />
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +20/-20; `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +2/-52
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44845 - [Refactor] multimodal: Replace padding strategies with helpers

- 链接: https://github.com/sgl-project/sglang/pull/44845
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `e01dfd3cbc53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 60 个文件，+424/-280，可读 patch 1714 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +18/-16 (34 lines); hunks: -51,9 +51,9; -1003,12 +1003,13 @@ def pad_input_ids(self, input_ids: array, image_inputs:...; symbols: pad_input_ids, MiniCPMV4_0, MiniCPMV4_5，涉及 `pad_input_ids, MiniCPMV4_0, MiniCPMV4_5`；`python/sglang/srt/models/minicpmo.py` modified +7/-5 (12 lines); hunks: -40,8 +40,8; -1532,11 +1532,13 @@ def pad_input_ids(self, input_ids: array, mm_input: Mult...; symbols: pad_input_ids, _get_feat_extract_output_lengths，涉及 `pad_input_ids, _get_feat_extract_output_lengths`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +18/-16 (34 lines); hunks: -51,9 +51,9; -1003,12 +1003,13 @@ def pad_input_ids(self, input_ids: array, image_inputs:...; symbols: pad_input_ids, MiniCPMV4_0, MiniCPMV4_5
  - `python/sglang/srt/models/minicpmo.py` modified +7/-5 (12 lines); hunks: -40,8 +40,8; -1532,11 +1532,13 @@ def pad_input_ids(self, input_ids: array, mm_input: Mult...; symbols: pad_input_ids, _get_feat_extract_output_lengths
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -51,9 +51,9 @@
-    MultiModalityDataPaddingPatternMultimodalTokens,
-    MultiModalityDataPaddingPatternTokenPairs,
+    pad_mm_token_pairs,
+    pad_mm_tokens,
@@ -1003,12 +1003,13 @@ def pad_input_ids(self, input_ids: array, image_inputs: MultimodalInputs) -> arr
-        pattern = MultiModalityDataPaddingPatternTokenPairs(
diff -- python/sglang/srt/models/minicpmo.py
@@ -40,8 +40,8 @@
-    MultiModalityDataPaddingPatternTokenPairs,
+    pad_mm_token_pairs,
@@ -1532,11 +1532,13 @@ def pad_input_ids(self, input_ids: array, mm_input: MultimodalInputs) -> array:
-        pattern = MultiModalityDataPaddingPatternTokenPairs(
-            data_token_pairs=data_token_pairs, data_start_token_ids=data_start_token_ids
-        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +18/-16; `python/sglang/srt/models/minicpmo.py` modified +7/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45112 - [Refactor] kernels: Regroup operators by computation and dissolve ops/muse_spark

- 链接: https://github.com/sgl-project/sglang/pull/45112
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/attention_adapter.py`；关联提交 `693d33330647`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 430 个文件，+9232/-8443，可读 patch 22890 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minicpm/attention_adapter.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minicpm/attention_adapter.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minicpm/attention_adapter.py
@@ -5,7 +5,7 @@
-from sglang.kernels.ops.attention.utils import create_flashinfer_kv_indices_triton
+from sglang.kernels.ops.attention.kv_indices import create_flashinfer_kv_indices_triton
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minicpm/attention_adapter.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/minicpm/attention_adapter.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46481 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/46481
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `fb40bdcff3b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1142 个文件，+1170/-1170，可读 patch 10330 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7; symbols: RecordingAllocator，涉及 `RecordingAllocator`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7; symbols: RecordingAllocator
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -23,7 +23,7 @@
-register_cpu_ci(est_time=12, suite="base-a-test-cpu")
+register_cpu_ci(est_time=10, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46980 - [Refactor] mem-cache: Centralize recurrent state ownership and access

- 链接: https://github.com/sgl-project/sglang/pull/46980
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `306a699a6096`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 141 个文件，+2361/-1066，可读 patch 7246 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +9/-6 (15 lines); hunks: -211,8 +211,11 @@ def test_reserved_slots_are_excluded_from_full_pool_invaria...; -264,10 +267,10 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_hybrid_pool_stats_exclude_reserved_slots, test_streaming_session_release_frees_compressed_slots, test_mamba_leak_diagnostic_does_not_report_reserved_slots，涉及 `test_reserved_slots_are_excluded_from_full_pool_invariant, test_hybrid_pool_stats_exclude_reserved_slots, test_streaming_session_release_frees_compressed_slots`；`python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +52/-31 (83 lines); hunks: -34,7 +34,9; -86,18 +88,27 @@ def __init__(self, model_runner: ModelRunner):; symbols: __init__, state_layer, state_layer_cache, supports_prefill_graph_extend，涉及 `__init__, state_layer, state_layer_cache`；`python/sglang/srt/models/qwen4_exp.py` modified +25/-12 (37 lines); hunks: -65,6 +65,7; -73,6 +74,7; symbols: _prepare_ple_batch, _commit_ple_batch, _short_conv，涉及 `_prepare_ple_batch, _commit_ple_batch, _short_conv`；`python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +18/-17 (35 lines); hunks: -38,6 +38,7; -242,7 +243,9 @@ def flashinfer_gdn_prefill_default(model_runner: ModelRunner...; symbols: flashinfer_gdn_prefill_default, __init__, _prefill_graph_extend_supported, _init_target_verify_qkv_routing，涉及 `flashinfer_gdn_prefill_default, __init__, _prefill_graph_extend_supported`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +9/-6 (15 lines); hunks: -211,8 +211,11 @@ def test_reserved_slots_are_excluded_from_full_pool_invaria...; -264,10 +267,10 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_hybrid_pool_stats_exclude_reserved_slots, test_streaming_session_release_frees_compressed_slots, test_mamba_leak_diagnostic_does_not_report_reserved_slots
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +52/-31 (83 lines); hunks: -34,7 +34,9; -86,18 +88,27 @@ def __init__(self, model_runner: ModelRunner):; symbols: __init__, state_layer, state_layer_cache, supports_prefill_graph_extend
  - `python/sglang/srt/models/qwen4_exp.py` modified +25/-12 (37 lines); hunks: -65,6 +65,7; -73,6 +74,7; symbols: _prepare_ple_batch, _commit_ple_batch, _short_conv
  - `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +18/-17 (35 lines); hunks: -38,6 +38,7; -242,7 +243,9 @@ def flashinfer_gdn_prefill_default(model_runner: ModelRunner...; symbols: flashinfer_gdn_prefill_default, __init__, _prefill_graph_extend_supported, _init_target_verify_qkv_routing
  - `python/sglang/srt/model_executor/model_runner.py` modified +15/-8 (23 lines); hunks: -99,6 +99,7; -1965,25 +1966,31 @@ def _maybe_execute_deferred_mamba_cow_and_clear(; symbols: _maybe_execute_deferred_mamba_cow_and_clear
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -211,8 +211,11 @@ def test_reserved_slots_are_excluded_from_full_pool_invariant():
-    pool.mamba_allocator = SimpleNamespace(available_size=lambda: 1)
-    pool.mamba_pool = SimpleNamespace(size=1)
+    allocator.state = SimpleNamespace(
+        slots=SimpleNamespace(available_size=lambda: 1),
+        pool=SimpleNamespace(size=1),
+        ckpt_pool=None,
diff -- python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
@@ -34,7 +34,9 @@
+from sglang.srt.mem_cache.kv.router import STATE_PART, KVLayer
+from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
@@ -86,18 +88,27 @@ def __init__(self, model_runner: ModelRunner):
+        # The state sub-pool's storage and each state layer's index in it, as
+        # the KV pool's router binds them.
+        router = self.token_to_kv_pool.layer_router
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -65,6 +65,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +9/-6
  - runtime: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +52/-31; `python/sglang/srt/models/qwen4_exp.py` modified +25/-12; `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +18/-17; `python/sglang/srt/model_executor/model_runner.py` modified +15/-8; `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +7/-8; `python/sglang/srt/layers/attention/linear/kda_backend.py` modified +5/-7
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46989 - [Refactor] kv-cache: Share storage interfaces across runtime consumers

- 链接: https://github.com/sgl-project/sglang/pull/46989
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `146378629d3e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+1408/-737，可读 patch 3201 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +42/-39 (81 lines); hunks: -18,6 +18,7; -177,21 +178,42 @@ def test_reserve_leaves_only_dense_capacity_visible():; symbols: test_reserve_leaves_only_dense_capacity_visible, _state_stub, _state_model_observer, test_reserved_slots_are_excluded_from_full_pool_invariant，涉及 `test_reserve_leaves_only_dense_capacity_visible, _state_stub, _state_model_observer`；`python/sglang/srt/mem_cache/static_kv_storage.py` modified +619/-12 (631 lines); hunks: -1,20 +1,26; -25,16 +31,34; symbols: StaticPoolShape, kv_storage_of, acquire_rows, StaticKVStorage，涉及 `StaticPoolShape, kv_storage_of, acquire_rows`；`python/sglang/srt/disaggregation/utils.py` modified +55/-442 (497 lines); hunks: -42,11 +42,7; -1113,7 +1109,7 @@ def build_kv_layer_ids(; symbols: build_kv_layer_ids, _remap_draft_layer_ids, remap_draft_layer_ids, parse_segments，涉及 `build_kv_layer_ids, _remap_draft_layer_ids, remap_draft_layer_ids`；`python/sglang/srt/managers/scheduler_components/pool_stats_observer.py` modified +34/-38 (72 lines); hunks: -18,7 +18,8; -70,6 +71,7 @@ class PoolStats:; symbols: SchedulerStats, PoolStats, update_scheduler_stats, SchedulerPoolStatsObserver，涉及 `SchedulerStats, PoolStats, update_scheduler_stats`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +42/-39 (81 lines); hunks: -18,6 +18,7; -177,21 +178,42 @@ def test_reserve_leaves_only_dense_capacity_visible():; symbols: test_reserve_leaves_only_dense_capacity_visible, _state_stub, _state_model_observer, test_reserved_slots_are_excluded_from_full_pool_invariant
  - `python/sglang/srt/mem_cache/static_kv_storage.py` modified +619/-12 (631 lines); hunks: -1,20 +1,26; -25,16 +31,34; symbols: StaticPoolShape, kv_storage_of, acquire_rows, StaticKVStorage
  - `python/sglang/srt/disaggregation/utils.py` modified +55/-442 (497 lines); hunks: -42,11 +42,7; -1113,7 +1109,7 @@ def build_kv_layer_ids(; symbols: build_kv_layer_ids, _remap_draft_layer_ids, remap_draft_layer_ids, parse_segments
  - `python/sglang/srt/managers/scheduler_components/pool_stats_observer.py` modified +34/-38 (72 lines); hunks: -18,7 +18,8; -70,6 +71,7 @@ class PoolStats:; symbols: SchedulerStats, PoolStats, update_scheduler_stats, SchedulerPoolStatsObserver
  - `python/sglang/srt/managers/scheduler.py` modified +30/-28 (58 lines); hunks: -303,6 +303,7; -625,14 +626,15 @@ def __init__(; symbols: __init__, init_disaggregation, maybe_init_disaggregation_pin_source, init_dp_attn_adapter
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -18,6 +18,7 @@
+from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage, StaticPoolShape
@@ -177,21 +178,42 @@ def test_reserve_leaves_only_dense_capacity_visible():
+def _state_stub():
+    return SimpleNamespace(
+        slots=SimpleNamespace(available_size=lambda: 1),
+        pool=SimpleNamespace(size=1),
diff -- python/sglang/srt/mem_cache/static_kv_storage.py
@@ -1,20 +1,26 @@
-"""The pools built without unified memory, as a request's lifecycle sees them.
+"""The pools built without unified memory, as a request's lifecycle and a PD
+peer see them.
-A request's rows and token ids are taken and given back through one storage
-interface, the unified pool's `kv/storage.py::KVStorage`. Pools built without
-unified memory answer the same calls through `StaticKVStorage`, which also
diff -- python/sglang/srt/disaggregation/utils.py
@@ -42,11 +42,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +42/-39
  - runtime: `python/sglang/srt/mem_cache/static_kv_storage.py` modified +619/-12; `python/sglang/srt/disaggregation/utils.py` modified +55/-442; `python/sglang/srt/managers/scheduler_components/pool_stats_observer.py` modified +34/-38; `python/sglang/srt/managers/scheduler.py` modified +30/-28; `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +19/-31; `python/sglang/srt/mem_cache/kv/storage.py` modified +39/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46990 - [Refactor] attention: Use typed KV views and shared layer routing

- 链接: https://github.com/sgl-project/sglang/pull/46990
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/layers/attention/minicpm/sparse_utils.py`；关联提交 `d5bc823ad58a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 196 个文件，+3816/-2904，可读 patch 14352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +100/-136 (236 lines); hunks: -31,18 +31,20; -71,7 +73,7; symbols: fast_prefill_plan, FlashInferAttnBackend, __init__, init_forward_metadata_out_graph，涉及 `fast_prefill_plan, FlashInferAttnBackend, __init__`；`python/sglang/srt/layers/attention/flashattention_backend.py` modified +57/-78 (135 lines); hunks: -23,8 +23,6; -58,7 +56,7; symbols: FlashAttentionBackend, default, __init__, _maybe_init_local_attn_builder，涉及 `FlashAttentionBackend, default, __init__`；`python/sglang/srt/layers/attention/triton_backend.py` modified +56/-68 (124 lines); hunks: -23,8 +23,6; -73,7 +71,7; symbols: ForwardMetadata, TritonAttnBackend, __init__, _dcp_kv_indices，涉及 `ForwardMetadata, TritonAttnBackend, __init__`；`python/sglang/srt/layers/attention/aiter_backend.py` modified +51/-62 (113 lines); hunks: -27,7 +27,6; -45,7 +44,7; symbols: AiterAttnBackend, __init__, _forward_extend_unified，涉及 `AiterAttnBackend, __init__, _forward_extend_unified`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +100/-136 (236 lines); hunks: -31,18 +31,20; -71,7 +73,7; symbols: fast_prefill_plan, FlashInferAttnBackend, __init__, init_forward_metadata_out_graph
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +57/-78 (135 lines); hunks: -23,8 +23,6; -58,7 +56,7; symbols: FlashAttentionBackend, default, __init__, _maybe_init_local_attn_builder
  - `python/sglang/srt/layers/attention/triton_backend.py` modified +56/-68 (124 lines); hunks: -23,8 +23,6; -73,7 +71,7; symbols: ForwardMetadata, TritonAttnBackend, __init__, _dcp_kv_indices
  - `python/sglang/srt/layers/attention/aiter_backend.py` modified +51/-62 (113 lines); hunks: -27,7 +27,6; -45,7 +44,7; symbols: AiterAttnBackend, __init__, _forward_extend_unified
  - `python/sglang/srt/layers/attention/base_attn_backend.py` modified +11/-84 (95 lines); hunks: -1,19 +1,15; -22,6 +18,7; symbols: max_of, SpecMode, SpecCombination, of_runner
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/flashinfer_backend.py
@@ -31,18 +31,20 @@
-    STATIC_SPEC_COMBINATIONS,
-    SpecMode,
-    spec_combinations,
-from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
+from sglang.srt.mem_cache.kv.alloc.id_space import (
+    IdSpace,
diff -- python/sglang/srt/layers/attention/flashattention_backend.py
@@ -23,8 +23,6 @@
-    SpecMode,
-    spec_combinations,
@@ -58,7 +56,7 @@
-    from sglang.srt.mem_cache.kv_loc_plan import KVLocPlan
+    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
@@ -148,10 +146,6 @@ class FlashAttentionBackend(AttentionBackend):
diff -- python/sglang/srt/layers/attention/triton_backend.py
@@ -23,8 +23,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +100/-136; `python/sglang/srt/layers/attention/flashattention_backend.py` modified +57/-78; `python/sglang/srt/layers/attention/triton_backend.py` modified +56/-68; `python/sglang/srt/layers/attention/aiter_backend.py` modified +51/-62; `python/sglang/srt/layers/attention/base_attn_backend.py` modified +11/-84; `python/sglang/srt/layers/attention/flashinfer_mla_backend.py` modified +29/-40
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/flashinfer_backend.py`, `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/triton_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45434 - [Feat] cp: Add KV layout hooks and padded storage accounting

- 链接: https://github.com/sgl-project/sglang/pull/45434
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `15bb4a0fc967`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 32 个文件，+603/-62，可读 patch 1369 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-0 (1 lines); hunks: -255,6 +255,7 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: test_streaming_session_release_frees_compressed_slots，涉及 `test_streaming_session_release_frees_compressed_slots`；`python/sglang/srt/layers/cp/utils.py` modified +123/-1 (124 lines); hunks: -17,6 +17,8; -36,12 +38,132; symbols: get_cp_sharded_padded, from_cp_sharded, get_cp_sharded_padded_cache_indices, from_cp_sharded_expanded_indices，涉及 `get_cp_sharded_padded, from_cp_sharded, get_cp_sharded_padded_cache_indices`；`python/sglang/srt/layers/cp/base.py` modified +58/-14 (72 lines); hunks: -28,8 +28,9; -97,6 +98,7 @@ class ContextParallelStrategy(ABC):; symbols: ContextParallelStrategy, __init__, _is_dsa_active, register_cp_kv_layout，涉及 `ContextParallelStrategy, __init__, _is_dsa_active`；`python/sglang/srt/layers/attention/flashattention_backend.py` modified +19/-2 (21 lines); hunks: -33,8 +33,15; -824,6 +831,11 @@ def _init_full_cg_prefill_metadata(; symbols: _init_full_cg_prefill_metadata, init_forward_metadata，涉及 `_init_full_cg_prefill_metadata, init_forward_metadata`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-0 (1 lines); hunks: -255,6 +255,7 @@ def test_streaming_session_release_frees_compressed_slots():; symbols: test_streaming_session_release_frees_compressed_slots
  - `python/sglang/srt/layers/cp/utils.py` modified +123/-1 (124 lines); hunks: -17,6 +17,8; -36,12 +38,132; symbols: get_cp_sharded_padded, from_cp_sharded, get_cp_sharded_padded_cache_indices, from_cp_sharded_expanded_indices
  - `python/sglang/srt/layers/cp/base.py` modified +58/-14 (72 lines); hunks: -28,8 +28,9; -97,6 +98,7 @@ class ContextParallelStrategy(ABC):; symbols: ContextParallelStrategy, __init__, _is_dsa_active, register_cp_kv_layout
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +19/-2 (21 lines); hunks: -33,8 +33,15; -824,6 +831,11 @@ def _init_full_cg_prefill_metadata(; symbols: _init_full_cg_prefill_metadata, init_forward_metadata
  - `python/sglang/srt/mem_cache/prefill_budget.py` modified +84/-20 (104 lines); hunks: -21,6 +21,13; -72,7 +79,10 @@ class PrefillBudget:; symbols: PrefillBudget, __init__, _available_and_evictable, remaining_total
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -255,6 +255,7 @@ def test_streaming_session_release_frees_compressed_slots():
+        logical_page_size=allocator.page_size,
diff -- python/sglang/srt/layers/cp/utils.py
@@ -17,6 +17,8 @@
+import torch
@@ -36,12 +38,132 @@
-from sglang.srt.runtime_context import get_parallel, uses_mla_backend
+from sglang.srt.runtime_context import get_parallel, get_schedule, uses_mla_backend
+def get_cp_sharded_padded(value):
+    """Convert a global KV count to local storage for sharded CP storage."""
diff -- python/sglang/srt/layers/cp/base.py
@@ -28,8 +28,9 @@
-from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple
+from typing import TYPE_CHECKING, Any, Callable, List, Literal, Optional, Tuple
+from sglang.srt.arg_groups.choices import add_cp_kv_layout_choices
@@ -97,6 +98,7 @@ class ContextParallelStrategy(ABC):
+    cp_kv_sharded: bool = False
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-0
  - runtime: `python/sglang/srt/layers/cp/utils.py` modified +123/-1; `python/sglang/srt/layers/cp/base.py` modified +58/-14; `python/sglang/srt/layers/attention/flashattention_backend.py` modified +19/-2; `python/sglang/srt/mem_cache/prefill_budget.py` modified +84/-20; `python/sglang/srt/mem_cache/allocation.py` modified +96/-7; `python/sglang/srt/managers/schedule_policy.py` modified +36/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47300 - [Fix] TensorMatcher: keep symbol device/dtype options; use kDLGPU aliases

- 链接: https://github.com/sgl-project/sglang/pull/47300
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh`；关联提交 `f00cd37b4696`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 112 个文件，+272/-244，可读 patch 1826 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` modified +6/-6 (12 lines); hunks: -135,28 +135,28 @@ void verify_inputs(; -171,7 +171,7 @@ void get_block_table(。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` modified +6/-6 (12 lines); hunks: -135,28 +135,28 @@ void verify_inputs(; -171,7 +171,7 @@ void get_block_table(
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh
@@ -135,28 +135,28 @@ void verify_inputs(
-      .with_device<kDLCUDA>(device)
+      .with_device<kDLGPU>(device)
-      .with_device<kDLCUDA>(device)
+      .with_device<kDLGPU>(device)
-      .with_device<kDLCUDA>(device)
+      .with_device<kDLGPU>(device)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` modified +6/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43903 - [Refactor] scheduler: Hold a launched prefill in one list until its next holder takes it

- 链接: https://github.com/sgl-project/sglang/pull/43903
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `3674c7173f6b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+252/-136，可读 patch 877 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2 (2 lines); hunks: -218,7 +218,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; -293,7 +292,6 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slot...; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots，涉及 `test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots`；`python/sglang/srt/managers/scheduler_components/running_reqs.py` modified +12/-48 (60 lines); hunks: -1,62 +1,26; symbols: RunningReqs, __init__, join, leave，涉及 `RunningReqs, __init__, join`；`python/sglang/srt/managers/scheduler.py` modified +25/-21 (46 lines); hunks: -288,6 +288,7; -1370,6 +1371,10 @@ def init_running_status(self):; symbols: init_running_status, init_invariant_checker, init_batch_result_processor, init_internal_state，涉及 `init_running_status, init_invariant_checker, init_batch_result_processor`；`python/sglang/srt/managers/scheduler_components/request_list.py` added +40/-0 (40 lines); hunks: -0,0 +1,40; symbols: RequestList, __init__, join, leave，涉及 `RequestList, __init__, join`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2 (2 lines); hunks: -218,7 +218,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; -293,7 +292,6 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slot...; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots
  - `python/sglang/srt/managers/scheduler_components/running_reqs.py` modified +12/-48 (60 lines); hunks: -1,62 +1,26; symbols: RunningReqs, __init__, join, leave
  - `python/sglang/srt/managers/scheduler.py` modified +25/-21 (46 lines); hunks: -288,6 +288,7; -1370,6 +1371,10 @@ def init_running_status(self):; symbols: init_running_status, init_invariant_checker, init_batch_result_processor, init_internal_state
  - `python/sglang/srt/managers/scheduler_components/request_list.py` added +40/-0 (40 lines); hunks: -0,0 +1,40; symbols: RequestList, __init__, join, leave
  - `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +19/-20 (39 lines); hunks: -62,7 +62,6 @@ class SchedulerInvariantChecker:; -71,8 +70,6 @@ class SchedulerInvariantChecker:; symbols: SchedulerInvariantChecker, _check_mamba_pool_with_int8, _requests_owning_rows, maybe_check_running_reqs
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -218,7 +218,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invariant():
-        get_running_batch=lambda: None,
@@ -293,7 +292,6 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slots():
-        get_running_batch=lambda: None,
diff -- python/sglang/srt/managers/scheduler_components/running_reqs.py
@@ -1,62 +1,26 @@
-from typing import TYPE_CHECKING, Dict, Iterable, Iterator, Optional, Set
+from typing import TYPE_CHECKING, Iterable, Optional
+from sglang.srt.managers.scheduler_components.request_list import RequestList
-    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
+    from sglang.srt.managers.schedule_batch import Req
-class RunningReqs:
diff -- python/sglang/srt/managers/scheduler.py
@@ -288,6 +288,7 @@
+from sglang.srt.managers.scheduler_components.request_list import RequestList
@@ -1370,6 +1371,10 @@ def init_running_status(self):
+        # Prefill requests out of the chunked slot whose launched steps their next
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2
  - runtime: `python/sglang/srt/managers/scheduler_components/running_reqs.py` modified +12/-48; `python/sglang/srt/managers/scheduler.py` modified +25/-21; `python/sglang/srt/managers/scheduler_components/request_list.py` added +40/-0; `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +19/-20; `python/sglang/srt/disaggregation/prefill.py` modified +10/-1; `python/sglang/srt/managers/scheduler_components/batch_result_processor.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- 链接: https://github.com/sgl-project/sglang/pull/47731
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpm.py`, `python/sglang/srt/multimodal/processors/minicpmv4_6.py`；关联提交 `efdcb420c75e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 597 个文件，+1964/-2096，可读 patch 9318 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +4/-7 (11 lines); hunks: -43,19 +43,16；`python/sglang/srt/models/minicpmv.py` modified +3/-5 (8 lines); hunks: -55,11 +55,8; -73,6 +70,7；`python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-5 (7 lines); hunks: -2,13 +2,10；`python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +2/-5 (7 lines); hunks: -26,16 +26,13。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +4/-7 (11 lines); hunks: -43,19 +43,16
  - `python/sglang/srt/models/minicpmv.py` modified +3/-5 (8 lines); hunks: -55,11 +55,8; -73,6 +70,7
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-5 (7 lines); hunks: -2,13 +2,10
  - `python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +2/-5 (7 lines); hunks: -26,16 +26,13
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -43,19 +43,16 @@
-from sglang.srt.managers.schedule_batch import (
-    MultimodalDataItem,
-    MultimodalInputFormat,
-    MultimodalInputs,
-    flatten_nested_list,
-)
diff -- python/sglang/srt/models/minicpmv.py
@@ -55,11 +55,8 @@
-from sglang.srt.managers.schedule_batch import (
-    MultimodalDataItem,
-    MultimodalInputFormat,
-    MultimodalInputs,
-)
+from sglang.srt.managers.req_types import MultimodalDataItem
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -2,13 +2,10 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +4/-7; `python/sglang/srt/models/minicpmv.py` modified +3/-5; `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-5; `python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +2/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/multimodal/processors/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43906 - [Fix] scheduler: Tell a step's middle chunk from the batch's chunked request, not a per-request counter

- 链接: https://github.com/sgl-project/sglang/pull/43906
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `dbeecc932d0c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+76/-124，可读 patch 622 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-4 (5 lines); hunks: -81,10 +81,7 @@ def make_pool_and_req(capacity: int = 64):; symbols: make_pool_and_req，涉及 `make_pool_and_req`；`python/sglang/srt/managers/scheduler_components/batch_result_processor.py` modified +19/-25 (44 lines); hunks: -369,10 +369,9 @@ def process_batch_result_prefill(; -404,15 +403,13 @@ def process_batch_result_prefill(; symbols: process_batch_result_prefill，涉及 `process_batch_result_prefill`；`python/sglang/srt/managers/scheduler.py` modified +8/-13 (21 lines); hunks: -3967,8 +3967,8 @@ def process_pending_chunked_abort(self) -> None:; -4546,9 +4546,6 @@ def _get_new_batch_prefill_raw(; symbols: process_pending_chunked_abort, _get_new_batch_prefill_raw, _on_step_processed, _reqs_finishing_inflight，涉及 `process_pending_chunked_abort, _get_new_batch_prefill_raw, _on_step_processed`；`python/sglang/srt/disaggregation/prefill.py` modified +6/-14 (20 lines); hunks: -1020,7 +1020,7 @@ def advance_logprob_pt(i: int, req: Req) -> None:; -1128,16 +1128,9 @@ def advance_logprob_pt(i: int, req: Req) -> None:; symbols: advance_logprob_pt, process_prefill_chunk，涉及 `advance_logprob_pt, process_prefill_chunk`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-4 (5 lines); hunks: -81,10 +81,7 @@ def make_pool_and_req(capacity: int = 64):; symbols: make_pool_and_req
  - `python/sglang/srt/managers/scheduler_components/batch_result_processor.py` modified +19/-25 (44 lines); hunks: -369,10 +369,9 @@ def process_batch_result_prefill(; -404,15 +403,13 @@ def process_batch_result_prefill(; symbols: process_batch_result_prefill
  - `python/sglang/srt/managers/scheduler.py` modified +8/-13 (21 lines); hunks: -3967,8 +3967,8 @@ def process_pending_chunked_abort(self) -> None:; -4546,9 +4546,6 @@ def _get_new_batch_prefill_raw(; symbols: process_pending_chunked_abort, _get_new_batch_prefill_raw, _on_step_processed, _reqs_finishing_inflight
  - `python/sglang/srt/disaggregation/prefill.py` modified +6/-14 (20 lines); hunks: -1020,7 +1020,7 @@ def advance_logprob_pt(i: int, req: Req) -> None:; -1128,16 +1128,9 @@ def advance_logprob_pt(i: int, req: Req) -> None:; symbols: advance_logprob_pt, process_prefill_chunk
  - `python/sglang/srt/managers/schedule_batch.py` modified +1/-6 (7 lines); hunks: -943,11 +943,6 @@ def __init__(; -1785,7 +1780,6 @@ def reset_for_retract(self):; symbols: __init__, reset_for_retract, copy
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -81,10 +81,7 @@ def make_pool_and_req(capacity: int = 64):
-    req = SimpleNamespace(
-        inflight_middle_chunks=0,
-        kv=ReqKvInfo(),
-    )
+    req = SimpleNamespace(kv=ReqKvInfo())
diff -- python/sglang/srt/managers/scheduler_components/batch_result_processor.py
@@ -369,10 +369,9 @@ def process_batch_result_prefill(
+                is_middle_chunk = req is batch.chunked_req
-                    not req.finished()
-                    and not req.is_retracted
-                    and req.inflight_middle_chunks <= 0
+                    not req.finished() and not req.is_retracted and not is_middle_chunk
@@ -404,15 +403,13 @@ def process_batch_result_prefill(
diff -- python/sglang/srt/managers/scheduler.py
@@ -3967,8 +3967,8 @@ def process_pending_chunked_abort(self) -> None:
-        the result lands a step later, so the batch-result processors keep
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-4
  - runtime: `python/sglang/srt/managers/scheduler_components/batch_result_processor.py` modified +19/-25; `python/sglang/srt/managers/scheduler.py` modified +8/-13; `python/sglang/srt/disaggregation/prefill.py` modified +6/-14; `python/sglang/srt/managers/schedule_batch.py` modified +1/-6; `python/sglang/srt/dllm/mixin/scheduler.py` modified +0/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- 链接: https://github.com/sgl-project/sglang/pull/47990
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`, `python/sglang/srt/models/minicpm.py` 等 7 个文件；关联提交 `5bffd7427425`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 648 个文件，+1559/-3192，可读 patch 13111 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -44,7 +44,7; -61,7 +61,7；`docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,4 +1,4；`docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -2,7 +2,7；`docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +1/-1 (2 lines); hunks: -94,7 +94,7 @@ export const config = {。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -44,7 +44,7; -61,7 +61,7
  - `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,4 +1,4
  - `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -2,7 +2,7
  - `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +1/-1 (2 lines); hunks: -94,7 +94,7 @@ export const config = {
  - `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -44,7 +44,7; symbols: MiniCPMMLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -44,7 +44,7 @@
-from transformers import PretrainedConfig
+from transformers import LlamaConfig, PretrainedConfig
@@ -61,7 +61,7 @@
-from sglang.srt.models.llama import LlamaConfig, LlamaForCausalLM
+from sglang.srt.models.llama import LlamaForCausalLM
diff -- docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx
@@ -1,4 +1,4 @@
-// Speed: `python3 -m sglang.bench_serving --flush-cache` against the exact cell
+// Speed: `python3 -m sglang.benchmark.serving --flush-cache` against the exact cell
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx
@@ -2,7 +2,7 @@
-// `python3 -m sglang.bench_serving`, random 1024/1024, against the exact cell
+// `python3 -m sglang.benchmark.serving`, random 1024/1024, against the exact cell
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b.jsx
@@ -94,7 +94,7 @@ export const config = {
-`python3 -m sglang.bench_serving \\
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +2/-2; `python/sglang/srt/models/minicpm.py` modified +1/-1; `python/sglang/srt/models/minicpm3.py` modified +1/-1
  - docs: `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +1/-1; `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1; `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +1/-1; `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +4/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- 链接: https://github.com/sgl-project/sglang/pull/48087
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `751fa99d7e9e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 134 个文件，+646/-672，可读 patch 2382 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +1/-2 (3 lines); hunks: -43,8 +43,7；`python/sglang/srt/models/minicpmv.py` modified +1/-2 (3 lines); hunks: -55,8 +55,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +1/-2 (3 lines); hunks: -43,8 +43,7
  - `python/sglang/srt/models/minicpmv.py` modified +1/-2 (3 lines); hunks: -55,8 +55,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -43,8 +43,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
diff -- python/sglang/srt/models/minicpmv.py
@@ -55,8 +55,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +1/-2; `python/sglang/srt/models/minicpmv.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48053 - [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small

- 链接: https://github.com/sgl-project/sglang/pull/48053
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py`；关联提交 `29e9bbfa856f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 368 个文件，+387/-379，可读 patch 3363 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7；`test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py` modified +1/-1 (2 lines); hunks: -4,7 +4,7；`test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7; symbols: test_compress_k_writes_each_head_once，涉及 `test_compress_k_writes_each_head_once`。
- 代码 diff 细节:
  - `test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7
  - `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py` modified +1/-1 (2 lines); hunks: -4,7 +4,7
  - `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7; symbols: test_compress_k_writes_each_head_once
- 关键代码摘录:

```diff
diff -- test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py
@@ -5,7 +5,7 @@
-    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
+    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
diff -- test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py
@@ -4,7 +4,7 @@
-register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
diff -- test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py
@@ -7,7 +7,7 @@
-register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py` modified +1/-1; `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py` modified +1/-1; `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/benchmark/attention/minicpm_sala/bench_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48758 - [Refactor] utils: Move domain-dependent modules out of `srt.utils`

- 链接: https://github.com/sgl-project/sglang/pull/48758
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；关联提交 `93cfea6b12a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 185 个文件，+355/-380，可读 patch 2976 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -21,6 +21,7; -44,7 +45,6; symbols: MiniCPMMLP，涉及 `MiniCPMMLP`；`python/sglang/srt/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -20,6 +20,7; -40,7 +41,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -21,6 +21,7; -44,7 +45,6; symbols: MiniCPMMLP
  - `python/sglang/srt/models/minicpm3.py` modified +1/-1 (2 lines); hunks: -20,6 +20,7; -40,7 +41,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -21,6 +21,7 @@
+from sglang.srt.hf_transformers import get_rope_config
@@ -44,7 +45,6 @@
-from sglang.srt.utils.hf_transformers import get_rope_config
diff -- python/sglang/srt/models/minicpm3.py
@@ -20,6 +20,7 @@
+from sglang.srt.hf_transformers import get_rope_config
@@ -40,7 +41,6 @@
-from sglang.srt.utils.hf_transformers import get_rope_config
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm.py` modified +1/-1; `python/sglang/srt/models/minicpm3.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmv_vit.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm3.py` modified +2/-1 (3 lines); hunks: -33,14 +33,15；`python/sglang/srt/models/minicpmv.py` modified +2/-1 (3 lines); hunks: -50,6 +50,7; -70,7 +71,7；`python/sglang/srt/models/minicpmv_vit.py` modified +2/-1 (3 lines); hunks: -37,12 +37,13; symbols: MiniCPMV_ViTWindowAttentionMerger，涉及 `MiniCPMV_ViTWindowAttentionMerger`；`python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -34,6 +34,7; -44,7 +45,6; symbols: MiniCPMMLP，涉及 `MiniCPMMLP`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm3.py` modified +2/-1 (3 lines); hunks: -33,14 +33,15
  - `python/sglang/srt/models/minicpmv.py` modified +2/-1 (3 lines); hunks: -50,6 +50,7; -70,7 +71,7
  - `python/sglang/srt/models/minicpmv_vit.py` modified +2/-1 (3 lines); hunks: -37,12 +37,13; symbols: MiniCPMV_ViTWindowAttentionMerger
  - `python/sglang/srt/models/minicpm.py` modified +1/-1 (2 lines); hunks: -34,6 +34,7; -44,7 +45,6; symbols: MiniCPMMLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm3.py
@@ -33,14 +33,15 @@
+from sglang.srt.layers.utils.common import add_prefix
-from sglang.srt.utils import add_prefix, is_cuda
+from sglang.srt.utils import is_cuda
diff -- python/sglang/srt/models/minicpmv.py
@@ -50,6 +50,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -70,7 +71,7 @@
-from sglang.srt.utils import add_prefix, flatten_nested_list, get_device
+from sglang.srt.utils import flatten_nested_list, get_device
diff -- python/sglang/srt/models/minicpmv_vit.py
@@ -37,12 +37,13 @@
+from sglang.srt.layers.utils.common import add_prefix
-from sglang.srt.utils import add_prefix, is_npu
+from sglang.srt.utils import is_npu
diff -- python/sglang/srt/models/minicpm.py
@@ -34,6 +34,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm3.py` modified +2/-1; `python/sglang/srt/models/minicpmv.py` modified +2/-1; `python/sglang/srt/models/minicpmv_vit.py` modified +2/-1; `python/sglang/srt/models/minicpm.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmv_vit.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44399 - [Feat] gemma4: per-layer attention backend

- 链接: https://github.com/sgl-project/sglang/pull/44399
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`；关联提交 `62384de1ae5e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+546/-58，可读 patch 947 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/flashattention_backend.py` modified +113/-34 (147 lines); hunks: -74,6 +74,34; -277,7 +305,27 @@ def __init__(; symbols: _load_fa4_kernels, _should_disable_scheduler_metadata_precompute, __init__, _init_flash_attention_functions，涉及 `_load_fa4_kernels, _should_disable_scheduler_metadata_precompute, __init__`；`python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-0 (2 lines); hunks: -658,6 +658,7 @@ def forward_extend(; -791,6 +792,7 @@ def forward_decode(; symbols: forward_extend, forward_decode，涉及 `forward_extend, forward_decode`；`python/sglang/srt/hardware_backend/sail/attention/flashattention_backend.py` modified +3/-2 (5 lines); hunks: -24,8 +24,9 @@ def _init_flash_attention_functions(self, device_capability):; symbols: _init_flash_attention_functions，涉及 `_init_flash_attention_functions`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +113/-34 (147 lines); hunks: -74,6 +74,34; -277,7 +305,27 @@ def __init__(; symbols: _load_fa4_kernels, _should_disable_scheduler_metadata_precompute, __init__, _init_flash_attention_functions
  - `python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-0 (2 lines); hunks: -658,6 +658,7 @@ def forward_extend(; -791,6 +792,7 @@ def forward_decode(; symbols: forward_extend, forward_decode
  - `python/sglang/srt/hardware_backend/sail/attention/flashattention_backend.py` modified +3/-2 (5 lines); hunks: -24,8 +24,9 @@ def _init_flash_attention_functions(self, device_capability):; symbols: _init_flash_attention_functions
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/flashattention_backend.py
@@ -74,6 +74,34 @@
+def _load_fa4_kernels(device_capability):
+    """FA4 (varlen, kvcache, runtime policy) for this device."""
+    if device_capability[0] == 12:
+        from sglang.kernels.ops.attention.flash_attention_v4_sm120 import (
+            flash_attn_varlen_func,
+            flash_attn_with_kvcache,
diff -- python/sglang/srt/layers/attention/minicpm/backend.py
@@ -658,6 +658,7 @@ def forward_extend(
+                ver=self.flash_attn_backend.fa_impl_ver,
@@ -791,6 +792,7 @@ def forward_decode(
+                ver=self.flash_attn_backend.fa_impl_ver,
diff -- python/sglang/srt/hardware_backend/sail/attention/flashattention_backend.py
@@ -24,8 +24,9 @@ def _init_flash_attention_functions(self, device_capability):
-        self.flash_attn_varlen_func = flash_attn_varlen_func
-        self.flash_attn_with_kvcache = flash_attn_with_kvcache
+        if self.fa3_upgrades_to_fa4:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/flashattention_backend.py` modified +113/-34; `python/sglang/srt/layers/attention/minicpm/backend.py` modified +2/-0; `python/sglang/srt/hardware_backend/sail/attention/flashattention_backend.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/hardware_backend/sail/attention/flashattention_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48997 - [Feat] scheduler: Run the state checks in the PD and PP loops and after a flush

- 链接: https://github.com/sgl-project/sglang/pull/48997
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `baef1bbb2cdb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+216/-157，可读 patch 875 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2 (2 lines); hunks: -214,7 +214,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; -288,7 +287,6 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slot...; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots，涉及 `test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots`；`python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +81/-92 (173 lines); hunks: -3,7 +3,6; -28,6 +27,12; symbols: CheckPhase, StateCheck, _raise_if_any, SchedulerInvariantChecker，涉及 `CheckPhase, StateCheck, _raise_if_any`；`python/sglang/srt/managers/scheduler_components/state_check.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: CheckPhase, StateCheck, StateCheckError, Severity，涉及 `CheckPhase, StateCheck, StateCheckError`；`python/sglang/srt/utils/common.py` modified +0/-10 (10 lines); hunks: -806,16 +806,6 @@ def calc_diff(x, y):; symbols: calc_diff, raise_error_or_warn, get_or_create_event_loop，涉及 `calc_diff, raise_error_or_warn, get_or_create_event_loop`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2 (2 lines); hunks: -214,7 +214,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; -288,7 +287,6 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slot...; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant, test_mamba_leak_diagnostic_does_not_report_reserved_slots
  - `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +81/-92 (173 lines); hunks: -3,7 +3,6; -28,6 +27,12; symbols: CheckPhase, StateCheck, _raise_if_any, SchedulerInvariantChecker
  - `python/sglang/srt/managers/scheduler_components/state_check.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: CheckPhase, StateCheck, StateCheckError, Severity
  - `python/sglang/srt/utils/common.py` modified +0/-10 (10 lines); hunks: -806,16 +806,6 @@ def calc_diff(x, y):; symbols: calc_diff, raise_error_or_warn, get_or_create_event_loop
  - `python/sglang/srt/managers/scheduler_pp_mixin.py` modified +9/-0 (9 lines); hunks: -19,6 +19,7; -208,6 +209,10 @@ def event_loop_pp(self: Scheduler):; symbols: event_loop_pp, event_loop_pp_disagg_prefill, event_loop_pp_disagg_decode
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -214,7 +214,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invariant():
-        get_last_batch=lambda: None,
@@ -288,7 +287,6 @@ def test_mamba_leak_diagnostic_does_not_report_reserved_slots():
-        get_last_batch=lambda: None,
diff -- python/sglang/srt/managers/scheduler_components/invariant_checker.py
@@ -3,7 +3,6 @@
-from enum import Enum
@@ -28,6 +27,12 @@
+from sglang.srt.managers.scheduler_components.state_check import (
+    CheckPhase,
+    FailureReporter,
+    Severity,
diff -- python/sglang/srt/managers/scheduler_components/state_check.py
@@ -0,0 +1,78 @@
+"""The vocabulary of a scheduler state check.
+A leaf module: it imports nothing heavy, so a component can import it to
+register its own checks without a cycle through the scheduler.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-2
  - runtime: `python/sglang/srt/managers/scheduler_components/invariant_checker.py` modified +81/-92; `python/sglang/srt/managers/scheduler_components/state_check.py` added +78/-0; `python/sglang/srt/utils/common.py` modified +0/-10; `python/sglang/srt/managers/scheduler_pp_mixin.py` modified +9/-0; `python/sglang/srt/managers/scheduler.py` modified +4/-4; `python/sglang/srt/hardware_backend/mlx/scheduler_mixin.py` modified +3/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49300 - [Refactor] mem_cache: Ask unified memory every capacity question as a demand

- 链接: https://github.com/sgl-project/sglang/pull/49300
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`；关联提交 `2a7c267efaa9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 55 个文件，+1618/-739，可读 patch 4135 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +6/-0 (6 lines); hunks: -54,6 +54,12 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides，涉及 `_minicpm_sala_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +6/-0 (6 lines); hunks: -54,6 +54,12 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/minicpm.py
@@ -54,6 +54,12 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any) -> dict:
+        if uses_sparse_backend and cfg.enable_unified_memory:
+            raise ValueError(
+                "MiniCPM sparse attention does not support "
+                "--enable-unified-memory: its compressed cache is attached to "
+                "a request pool the unified pool does not use"
+            )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +6/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49189 - [Refactor] cleanup: Prune dead code and env vars, fix silent failures found by the code-cleanup skill

- 链接: https://github.com/sgl-project/sglang/pull/49189
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `f9b90d33e2c6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 259 个文件，+1062/-5140，可读 patch 9456 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmo.py` modified +0/-98 (98 lines); hunks: -20,7 +20,6; -722,66 +721,6 @@ def prefill_text(; symbols: prefill_text, prefill_audio_ids, generate, decode_to_mel_specs，涉及 `prefill_text, prefill_audio_ids, generate`；`python/sglang/srt/models/minicpmv.py` modified +0/-3 (3 lines); hunks: -41,7 +41,6; -73,8 +72,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmo.py` modified +0/-98 (98 lines); hunks: -20,7 +20,6; -722,66 +721,6 @@ def prefill_text(; symbols: prefill_text, prefill_audio_ids, generate, decode_to_mel_specs
  - `python/sglang/srt/models/minicpmv.py` modified +0/-3 (3 lines); hunks: -41,7 +41,6; -73,8 +72,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmo.py
@@ -20,7 +20,6 @@
-import numpy as np
@@ -722,66 +721,6 @@ def prefill_text(
-    @torch.inference_mode()
-    def prefill_audio_ids(
-        self,
-        input_ids: torch.Tensor,
diff -- python/sglang/srt/models/minicpmv.py
@@ -41,7 +41,6 @@
-from PIL import Image
@@ -73,8 +72,6 @@
-RawImageType = Union[Image.Image, torch.Tensor]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmo.py` modified +0/-98; `python/sglang/srt/models/minicpmv.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50874 - [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check

- 链接: https://github.com/sgl-project/sglang/pull/50874
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py`；关联提交 `31e55a512052`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 972 个文件，+2408/-5845，可读 patch 18337 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7；`.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:。
- 代码 diff 细节:
  - `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:
- 关键代码摘录:

```diff
diff -- test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py
@@ -6,7 +6,7 @@
-    suite="full-4-npu-a3",
+    suite="full-test-4-npu-a3",
diff -- .github/workflows/pr-test-multimodal-gen.yml
@@ -77,7 +77,8 @@ jobs:
-      runner_config: diffusion-1-gpu-h100
+      stage: base-b-diffusion
+      runner_config: 1-gpu-large
@@ -91,7 +92,8 @@ jobs:
-      runner_config: diffusion-1-gpu-5090
+      stage: base-b-diffusion
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py` modified +1/-1
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/vlm_models/test_npu_minicpm_o_2_6.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51074 - [Refactor] server_args: Remove deprecated flags, choice values and environment variables

- 链接: https://github.com/sgl-project/sglang/pull/51074
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`；关联提交 `7946e589c54d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 392 个文件，+1478/-2385，可读 patch 10590 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ import { MiniCPMV46Deployment } from '/src/snippets/autoregres...；`python/sglang/srt/entrypoints/http_server.py` modified +7/-7 (14 lines); hunks: -1750,18 +1750,18 @@ async def parse_function_call_request(; symbols: parse_function_call_request，涉及 `parse_function_call_request`；`python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12 (12 lines); hunks: -1,5 +1,4; -207,17 +206,6 @@ def create_qsa_backend(runner):; symbols: create_qsa_backend, _create_nsa_compat, create_dsv4_backend，涉及 `create_qsa_backend, _create_nsa_compat, create_dsv4_backend`；`python/sglang/srt/entrypoints/engine.py` modified +7/-1 (8 lines); hunks: -143,7 +143,12; -311,6 +316,7 @@ def __init__(self, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ import { MiniCPMV46Deployment } from '/src/snippets/autoregres...
  - `python/sglang/srt/entrypoints/http_server.py` modified +7/-7 (14 lines); hunks: -1750,18 +1750,18 @@ async def parse_function_call_request(; symbols: parse_function_call_request
  - `python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12 (12 lines); hunks: -1,5 +1,4; -207,17 +206,6 @@ def create_qsa_backend(runner):; symbols: create_qsa_backend, _create_nsa_compat, create_dsv4_backend
  - `python/sglang/srt/entrypoints/engine.py` modified +7/-1 (8 lines); hunks: -143,7 +143,12; -311,6 +316,7 @@ def __init__(self, **kwargs):; symbols: __init__
  - `python/sglang/srt/function_call/function_call_parser.py` modified +5/-3 (8 lines); hunks: -2,6 +2,7; -89,7 +90,6 @@ class FunctionCallParser:; symbols: FunctionCallParser, __init__
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx
@@ -57,7 +57,7 @@ import { MiniCPMV46Deployment } from '/src/snippets/autoregressive/minicpm-v-4_6
-- **CUDA IPC Transport**: Add `SGLANG_USE_CUDA_IPC_TRANSPORT=1` as an environment variable to use CUDA IPC for transferring multimodal features, significantly improving TTFT (Time
+- **CUDA IPC Transport**: Pass `--mm-feature-transport cuda_ipc` to use CUDA IPC for transferring multimodal features, significantly improving TTFT (Time To First Token). Note: th
diff -- python/sglang/srt/entrypoints/http_server.py
@@ -1750,18 +1750,18 @@ async def parse_function_call_request(
+        if text_parser is None:
+            # 1) Initialize the parser based on the request body
+            parser = FunctionCallParser(
+                tools=obj.tools,
+                tool_call_parser=obj.tool_call_parser,
+                tokenizer=get_global_state().tokenizer_manager.tokenizer,
diff -- python/sglang/srt/layers/attention/attention_registry.py
@@ -1,5 +1,4 @@
-import warnings
@@ -207,17 +206,6 @@ def create_qsa_backend(runner):
-@register_attention_backend("nsa")
-def _create_nsa_compat(runner):
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +1/-1
  - runtime: `python/sglang/srt/entrypoints/http_server.py` modified +7/-7; `python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12; `python/sglang/srt/entrypoints/engine.py` modified +7/-1; `python/sglang/srt/function_call/function_call_parser.py` modified +5/-3; `python/sglang/srt/models/sarvam_moe.py` modified +1/-4; `python/sglang/srt/multimodal/token_space_mm_process/serving_processor.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/entrypoints/http_server.py`, `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/entrypoints/engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50805 - [Refactor] kernels: Fix silent failures and prune dead code in the kernels package (3/4)

- 链接: https://github.com/sgl-project/sglang/pull/50805
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minicpm_sala/__init__.py`；关联提交 `bbf0b4e89b84`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+390/-986，可读 patch 2547 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/attention/cute_utils/__init__.py` modified +0/-46 (46 lines); hunks: -8,14 +8,7; -94,42 +87,3 @@ def mma_bf16(; symbols: recast_val, simple_tma_copy, mma_bf16, _bf16x2_abs，涉及 `recast_val, simple_tma_copy, mma_bf16`；`python/sglang/kernels/ops/attention/minicpm_sala/__init__.py` modified +3/-24 (27 lines); hunks: -1,28 +1,7; symbols: __getattr__, __dir__，涉及 `__getattr__, __dir__`；`python/sglang/kernels/ops/attention/dsa/__init__.py` modified +0/-10 (10 lines); hunks: -1,6 +1,5; -15,16 +14,7 @@ def pick_dsl_expand(*args, **kwargs):; symbols: pick_dsl_expand, __getattr__，涉及 `pick_dsl_expand, __getattr__`；`python/sglang/kernels/ops/attention/fp8_fa_sm120/__init__.py` modified +2/-8 (10 lines); hunks: -1,12 +1,6。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/attention/cute_utils/__init__.py` modified +0/-46 (46 lines); hunks: -8,14 +8,7; -94,42 +87,3 @@ def mma_bf16(; symbols: recast_val, simple_tma_copy, mma_bf16, _bf16x2_abs
  - `python/sglang/kernels/ops/attention/minicpm_sala/__init__.py` modified +3/-24 (27 lines); hunks: -1,28 +1,7; symbols: __getattr__, __dir__
  - `python/sglang/kernels/ops/attention/dsa/__init__.py` modified +0/-10 (10 lines); hunks: -1,6 +1,5; -15,16 +14,7 @@ def pick_dsl_expand(*args, **kwargs):; symbols: pick_dsl_expand, __getattr__
  - `python/sglang/kernels/ops/attention/fp8_fa_sm120/__init__.py` modified +2/-8 (10 lines); hunks: -1,12 +1,6
  - `python/sglang/kernels/jit/__init__.py` modified +3/-3 (6 lines); hunks: -1,6 +1,6
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/attention/cute_utils/__init__.py
@@ -8,14 +8,7 @@
-EVICT_NORMAL = Int64(0x1000000000000000)
-EVICT_LAST = Int64(0x14F0000000000000)
-@dsl_user_op
-def recast_val(x, dtype, *, loc=None, ip=None):
-    return dtype(llvm.bitcast(dtype.mlir_type, x.ir_value(loc=loc, ip=ip)))
@@ -94,42 +87,3 @@ def mma_bf16(
diff -- python/sglang/kernels/ops/attention/minicpm_sala/__init__.py
@@ -1,28 +1,7 @@
-from __future__ import annotations
-from typing import TYPE_CHECKING, Any
-if TYPE_CHECKING:
-    from sglang.kernels.ops.attention.minicpm_sala.get_block_table import (
-        get_block_table,
-    )
diff -- python/sglang/kernels/ops/attention/dsa/__init__.py
@@ -1,6 +1,5 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/attention/cute_utils/__init__.py` modified +0/-46; `python/sglang/kernels/ops/attention/minicpm_sala/__init__.py` modified +3/-24; `python/sglang/kernels/ops/attention/dsa/__init__.py` modified +0/-10; `python/sglang/kernels/ops/attention/fp8_fa_sm120/__init__.py` modified +2/-8; `python/sglang/kernels/jit/__init__.py` modified +3/-3; `python/sglang/kernels/ops/__init__.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/attention/cute_utils/__init__.py`, `python/sglang/kernels/ops/attention/minicpm_sala/__init__.py`, `python/sglang/kernels/ops/attention/dsa/__init__.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- 链接: https://github.com/sgl-project/sglang/pull/50106
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-1B.json`, `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-FP8.json`, `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-int4.json`, `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B.json`, `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json`；关联提交 `b1970bc473cf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+1357/-137，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6；`python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-1B.json` added +5/-0 (5 lines); hunks: -0,0 +1,5；`python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-FP8.json` added +5/-0 (5 lines); hunks: -0,0 +1,5；`python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-int4.json` added +5/-0 (5 lines); hunks: -0,0 +1,5。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-1B.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-FP8.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-int4.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
- 关键代码摘录:

```diff
diff -- python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM5-2B#hw=h200&variant=default&quant=bf16&nod
+  {"hw":"rtx6000","mode":null,"verified":"in-progress","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM5-2B#hw=rtx6000&variant=default&quant
+  {"hw":"rtx5090","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM5-2B#hw=rtx5090&variant=default&quant=bf
+  {"hw":"dgx-spark","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM5-2B#hw=dgx-spark&variant=default&quan
+]
diff -- python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-1B.json
@@ -0,0 +1,5 @@
+[
+  {"hw":"gb300","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7#hw=gb300&variant=1b&quant=bf16&node
+  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7#hw=h200&variant=1b&quant=bf16&nodes=
+  {"hw":"h100","mode":null,"verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7#hw=h100&variant=1b&quant=bf16&node
+]
diff -- python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-FP8.json
@@ -0,0 +1,5 @@
+[
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json` added +6/-0; `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-1B.json` added +5/-0; `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-FP8.json` added +5/-0; `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-int4.json` added +5/-0; `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B.json` added +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json`, `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-1B.json`, `python/sglang/cli/_commands/openbmb--MiniCPM-V-4.7-35B-A3B-FP8.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51951 - [Doc] cookbook: Use one hardware id, rtxpro6000, for the RTX PRO 6000

- 链接: https://github.com/sgl-project/sglang/pull/51951
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`, `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json`；关联提交 `f4858fcff9f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 37 个文件，+116/-116，可读 patch 867 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +4/-4 (8 lines); hunks: -28,13 +28,13; -109,7 +109,7 @@ export const config = {；`docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -51,5 +51,5 @@ export const benchmarks = [；`python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json` modified +1/-1 (2 lines); hunks: -1,6 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +4/-4 (8 lines); hunks: -28,13 +28,13; -109,7 +109,7 @@ export const config = {
  - `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -51,5 +51,5 @@ export const benchmarks = [
  - `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json` modified +1/-1 (2 lines); hunks: -1,6 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b.jsx
@@ -28,13 +28,13 @@
-  supportedHardware: ["h200", "rtx6000", "rtx5090", "dgx-spark"],
+  supportedHardware: ["h200", "rtxpro6000", "rtx5090", "dgx-spark"],
-    { id: "rtx6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
+    { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
@@ -109,7 +109,7 @@ export const config = {
-    rtx6000: "lmsysorg/sglang:dev",
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx
@@ -51,5 +51,5 @@ export const benchmarks = [
-  { match: { hw: "rtx6000", variant: "default", quant: "bf16", nodes: "single" } },
+  { match: { hw: "rtxpro6000", variant: "default", quant: "bf16", nodes: "single" } },
diff -- python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json
@@ -1,6 +1,6 @@
-  {"hw":"rtx6000","mode":null,"verified":"in-progress","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM5-2B#hw=rtx6000&variant=default&quant
+  {"hw":"rtxpro6000","mode":null,"verified":"in-progress","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM5-2B#hw=rtxpro6000&variant=default
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +4/-4; `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1
  - runtime: `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/openbmb--MiniCPM5-2B.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- 链接: https://github.com/sgl-project/sglang/pull/50804
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `b1ef3a60797a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 311 个文件，+3324/-5988，可读 patch 15825 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +54/-291 (345 lines); hunks: -810,92 +810,6 @@ def init_llm(; -1006,7 +920,7 @@ def pad_input_ids(self, input_ids: array, image_inputs: Mul...; symbols: init_llm, init_vision_module, init_resampler, get_vision_embedding，涉及 `init_llm, init_vision_module, init_resampler`；`python/sglang/srt/models/minicpmo.py` modified +2/-67 (69 lines); hunks: -44,13 +44,11; -1397,26 +1395,6 @@ def init_vision_module(; symbols: init_vision_module, init_resampler, pad_input_ids, get_omni_embedding，涉及 `init_vision_module, init_resampler, pad_input_ids`；`test/registered/unit/models/test_minicpmv.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: TestMiniCPMVVersionDispatch, setUp, test_versionless_config_is_rejected_before_construction，涉及 `TestMiniCPMVVersionDispatch, setUp, test_versionless_config_is_rejected_before_construction`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +54/-291 (345 lines); hunks: -810,92 +810,6 @@ def init_llm(; -1006,7 +920,7 @@ def pad_input_ids(self, input_ids: array, image_inputs: Mul...; symbols: init_llm, init_vision_module, init_resampler, get_vision_embedding
  - `python/sglang/srt/models/minicpmo.py` modified +2/-67 (69 lines); hunks: -44,13 +44,11; -1397,26 +1395,6 @@ def init_vision_module(; symbols: init_vision_module, init_resampler, pad_input_ids, get_omni_embedding
  - `test/registered/unit/models/test_minicpmv.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: TestMiniCPMVVersionDispatch, setUp, test_versionless_config_is_rejected_before_construction
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -810,92 +810,6 @@ def init_llm(
-    def init_vision_module(
-        self,
-        config: PretrainedConfig,
-        quant_config: Optional[QuantizationConfig],
-        prefix: str = "",
-    ) -> nn.Module:
diff -- python/sglang/srt/models/minicpmo.py
@@ -44,13 +44,11 @@
-from sglang.srt.model_loader.utils import set_default_torch_dtype
-from sglang.srt.models.minicpmv import MiniCPMBaseModel, Resampler2_5
+from sglang.srt.models.minicpmv import MiniCPMBaseModel
-from sglang.srt.multimodal.modality import MultimodalInputFormat
-from sglang.srt.utils import flatten_nested_list, get_device, logger
+from sglang.srt.utils import flatten_nested_list, logger
diff -- test/registered/unit/models/test_minicpmv.py
@@ -0,0 +1,64 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +54/-291; `python/sglang/srt/models/minicpmo.py` modified +2/-67
  - tests: `test/registered/unit/models/test_minicpmv.py` added +64/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minicpmv.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53185 - [Fix] attention: Size per-request tables from the req_to_token row width

- 链接: https://github.com/sgl-project/sglang/pull/53185
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`；关联提交 `098d5e9b1efd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+151/-110，可读 patch 607 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minicpm/backend.py` modified +4/-2 (6 lines); hunks: -204,10 +204,12 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +2/-2 (4 lines); hunks: -354,13 +354,13 @@ def __init__(self, runner=None) -> None:; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/attention/aiter_backend.py` modified +1/-1 (2 lines); hunks: -868,7 +868,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/attention/flashattention_backend.py` modified +1/-1 (2 lines); hunks: -217,7 +217,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minicpm/backend.py` modified +4/-2 (6 lines); hunks: -204,10 +204,12 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +2/-2 (4 lines); hunks: -354,13 +354,13 @@ def __init__(self, runner=None) -> None:; symbols: __init__
  - `python/sglang/srt/layers/attention/aiter_backend.py` modified +1/-1 (2 lines); hunks: -868,7 +868,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +1/-1 (2 lines); hunks: -217,7 +217,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +1/-1 (2 lines); hunks: -439,7 +439,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minicpm/backend.py
@@ -204,10 +204,12 @@ def __init__(
-        if self.max_context_len < required_context_len:
+        # The model's context, not the table row width, which carries headroom.
+        model_context_len = model_runner.model_config.context_len
+        if model_context_len < required_context_len:
-                f"{required_context_len}, got {self.max_context_len}."
+                f"{required_context_len}, got {model_context_len}."
diff -- python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
@@ -354,13 +354,13 @@ def __init__(self, runner=None) -> None:
-        self.max_context_len = int(getattr(model_config, "context_len", 0))
+        req_pool = getattr(runner, "req_to_token_pool", None)
+        self.max_context_len = int(getattr(req_pool, "max_context_len", 0))
-        req_pool = getattr(runner, "req_to_token_pool", None)
diff -- python/sglang/srt/layers/attention/aiter_backend.py
@@ -868,7 +868,7 @@ def __init__(
-        self.max_context_len = model_runner.model_config.context_len
+        self.max_context_len = model_runner.req_to_token_pool.max_context_len
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minicpm/backend.py` modified +4/-2; `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +2/-2; `python/sglang/srt/layers/attention/aiter_backend.py` modified +1/-1; `python/sglang/srt/layers/attention/flashattention_backend.py` modified +1/-1; `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +1/-1; `python/sglang/srt/layers/attention/flashinfer_mla_backend.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`, `python/sglang/srt/layers/attention/aiter_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53249 - [Refactor] mem_cache: Own the req_to_token row width on the pool as row_width

- 链接: https://github.com/sgl-project/sglang/pull/53249
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/layers/attention/minicpm/cache.py`, `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `62891face2ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 193 个文件，+687/-615，可读 patch 5356 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/flashattention_backend.py` modified +35/-27 (62 lines); hunks: -217,7 +217,6 @@ def __init__(; -233,7 +232,7 @@ def __init__(; symbols: __init__, _maybe_init_local_attn_builder, supports_draft_extend_metadata_staging, stage_draft_extend_metadata，涉及 `__init__, _maybe_init_local_attn_builder, supports_draft_extend_metadata_staging`；`python/sglang/srt/layers/attention/aiter_backend.py` modified +21/-24 (45 lines); hunks: -868,7 +868,6 @@ def __init__(; -966,7 +965,9 @@ def __init__(; symbols: __init__, _build_unified_page_table_from_ragged，涉及 `__init__, _build_unified_page_table_from_ragged`；`python/sglang/srt/layers/attention/flashinfer_backend.py` modified +10/-16 (26 lines); hunks: -439,7 +439,6 @@ def __init__(; -1251,7 +1250,7 @@ def init_cuda_graph_state(; symbols: __init__, init_cuda_graph_state, _create_full_cg_prefill_wrappers，涉及 `__init__, init_cuda_graph_state, _create_full_cg_prefill_wrappers`；`python/sglang/srt/layers/attention/triton_backend.py` modified +10/-13 (23 lines); hunks: -343,7 +343,6 @@ def __init__(; -360,7 +359,7 @@ def __init__(; symbols: __init__, init_forward_metadata，涉及 `__init__, init_forward_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +35/-27 (62 lines); hunks: -217,7 +217,6 @@ def __init__(; -233,7 +232,7 @@ def __init__(; symbols: __init__, _maybe_init_local_attn_builder, supports_draft_extend_metadata_staging, stage_draft_extend_metadata
  - `python/sglang/srt/layers/attention/aiter_backend.py` modified +21/-24 (45 lines); hunks: -868,7 +868,6 @@ def __init__(; -966,7 +965,9 @@ def __init__(; symbols: __init__, _build_unified_page_table_from_ragged
  - `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +10/-16 (26 lines); hunks: -439,7 +439,6 @@ def __init__(; -1251,7 +1250,7 @@ def init_cuda_graph_state(; symbols: __init__, init_cuda_graph_state, _create_full_cg_prefill_wrappers
  - `python/sglang/srt/layers/attention/triton_backend.py` modified +10/-13 (23 lines); hunks: -343,7 +343,6 @@ def __init__(; -360,7 +359,7 @@ def __init__(; symbols: __init__, init_forward_metadata
  - `python/sglang/srt/layers/attention/xpu_backend.py` modified +13/-10 (23 lines); hunks: -173,7 +173,6 @@ def __init__(; -699,7 +698,7 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: __init__, init_forward_metadata, get_cuda_graph_seq_len_fill_value, init_cuda_graph_state
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/flashattention_backend.py
@@ -217,7 +217,6 @@ def __init__(
-        self.max_context_len = model_runner.req_to_token_pool.max_context_len
@@ -233,7 +232,7 @@ def __init__(
-            self.max_context_len + self.page_size - 1
+            self.req_to_token_pool.row_width + self.page_size - 1
@@ -496,7 +495,7 @@ def _maybe_init_local_attn_builder(
-            max_context_len=self.max_context_len,
diff -- python/sglang/srt/layers/attention/aiter_backend.py
@@ -868,7 +868,6 @@ def __init__(
-        self.max_context_len = model_runner.req_to_token_pool.max_context_len
@@ -966,7 +965,9 @@ def __init__(
-                chunk if chunk is not None and chunk > 0 else self.max_context_len
+                chunk
+                if chunk is not None and chunk > 0
+                else self.req_to_token_pool.row_width
diff -- python/sglang/srt/layers/attention/flashinfer_backend.py
@@ -439,7 +439,6 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/flashattention_backend.py` modified +35/-27; `python/sglang/srt/layers/attention/aiter_backend.py` modified +21/-24; `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +10/-16; `python/sglang/srt/layers/attention/triton_backend.py` modified +10/-13; `python/sglang/srt/layers/attention/xpu_backend.py` modified +13/-10; `python/sglang/srt/layers/attention/minicpm/backend.py` modified +9/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/layers/attention/flashinfer_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53314 - [Refactor] attention: Derive each backend's KV table bounds once from the pool

- 链接: https://github.com/sgl-project/sglang/pull/53314
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`；关联提交 `c6b72da53d04`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+206/-204，可读 patch 1747 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/flashattention_backend.py` modified +33/-39 (72 lines); hunks: -236,11 +236,10 @@ def __init__(; -502,7 +501,7 @@ def _maybe_init_local_attn_builder(; symbols: __init__, _maybe_init_local_attn_builder, supports_draft_extend_metadata_staging, stage_draft_extend_metadata，涉及 `__init__, _maybe_init_local_attn_builder, supports_draft_extend_metadata_staging`；`python/sglang/srt/layers/attention/aiter_backend.py` modified +25/-44 (69 lines); hunks: -911,6 +911,8 @@ def __init__(; -965,14 +967,12 @@ def __init__(; symbols: __init__, _build_unified_page_table_from_ragged，涉及 `__init__, _build_unified_page_table_from_ragged`；`python/sglang/srt/layers/attention/xpu_backend.py` modified +12/-16 (28 lines); hunks: -267,6 +267,8 @@ def __init__(; -698,7 +700,7 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: __init__, init_forward_metadata, get_cuda_graph_seq_len_fill_value, init_cuda_graph_state，涉及 `__init__, init_forward_metadata, get_cuda_graph_seq_len_fill_value`；`python/sglang/srt/layers/attention/triton_backend.py` modified +12/-10 (22 lines); hunks: -254,6 +254,7 @@ def __init__(; -359,7 +360,7 @@ def __init__(; symbols: __init__, init_forward_metadata，涉及 `__init__, init_forward_metadata`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +33/-39 (72 lines); hunks: -236,11 +236,10 @@ def __init__(; -502,7 +501,7 @@ def _maybe_init_local_attn_builder(; symbols: __init__, _maybe_init_local_attn_builder, supports_draft_extend_metadata_staging, stage_draft_extend_metadata
  - `python/sglang/srt/layers/attention/aiter_backend.py` modified +25/-44 (69 lines); hunks: -911,6 +911,8 @@ def __init__(; -965,14 +967,12 @@ def __init__(; symbols: __init__, _build_unified_page_table_from_ragged
  - `python/sglang/srt/layers/attention/xpu_backend.py` modified +12/-16 (28 lines); hunks: -267,6 +267,8 @@ def __init__(; -698,7 +700,7 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: __init__, init_forward_metadata, get_cuda_graph_seq_len_fill_value, init_cuda_graph_state
  - `python/sglang/srt/layers/attention/triton_backend.py` modified +12/-10 (22 lines); hunks: -254,6 +254,7 @@ def __init__(; -359,7 +360,7 @@ def __init__(; symbols: __init__, init_forward_metadata
  - `python/sglang/srt/layers/attention/dsa_backend.py` modified +10/-11 (21 lines); hunks: -392,7 +392,7 @@ class DSAMetadata:; -881,6 +881,7 @@ def __init__(; symbols: DSAMetadata, __init__, _with_draft_chain, _graph_page_table_width
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/flashattention_backend.py
@@ -236,11 +236,10 @@ def __init__(
+        self.max_kv_len = self.req_to_token_pool.row_width
-        self.max_num_pages = (
-            self.req_to_token_pool.row_width + self.page_size - 1
-        ) // self.page_size
+        self.max_num_pages = (self.max_kv_len + self.page_size - 1) // self.page_size
@@ -502,7 +501,7 @@ def _maybe_init_local_attn_builder(
diff -- python/sglang/srt/layers/attention/aiter_backend.py
@@ -911,6 +911,8 @@ def __init__(
+        self.max_kv_len = self.req_to_token_pool.row_width
+        self.max_num_pages = (self.max_kv_len + self.page_size - 1) // self.page_size
@@ -965,14 +967,12 @@ def __init__(
-                chunk
-                if chunk is not None and chunk > 0
-                else self.req_to_token_pool.row_width
diff -- python/sglang/srt/layers/attention/xpu_backend.py
@@ -267,6 +267,8 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/flashattention_backend.py` modified +33/-39; `python/sglang/srt/layers/attention/aiter_backend.py` modified +25/-44; `python/sglang/srt/layers/attention/xpu_backend.py` modified +12/-16; `python/sglang/srt/layers/attention/triton_backend.py` modified +12/-10; `python/sglang/srt/layers/attention/dsa_backend.py` modified +10/-11; `python/sglang/srt/layers/attention/minicpm/backend.py` modified +9/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/layers/attention/xpu_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53348 - [Fix] attention: Size the remaining KV row bounds by the req_to_token row width

- 链接: https://github.com/sgl-project/sglang/pull/53348
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minicpm/backend.py`, `python/sglang/srt/layers/attention/minicpm/sparse_utils.py`；关联提交 `a138d776b7f2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+125/-137，可读 patch 1061 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minicpm/sparse_utils.py` modified +11/-11 (22 lines); hunks: -45,7 +45,7 @@ def compress_k_core_new(; -56,8 +56,8 @@ def compress_k_core_new(; symbols: compress_k_core_new, get_compress_k_v2, allocate_and_compress_keys，涉及 `compress_k_core_new, get_compress_k_v2, allocate_and_compress_keys`；`python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-7 (14 lines); hunks: -1408,7 +1408,7 @@ def __init__(; -2431,7 +2431,7 @@ def make_forward_metadata_from_raw_verify(; symbols: __init__, make_forward_metadata_from_raw_verify, make_forward_metadata_from_raw_decode, init_forward_metadata_out_graph，涉及 `__init__, make_forward_metadata_from_raw_verify, make_forward_metadata_from_raw_decode`；`python/sglang/srt/layers/attention/triton_backend.py` modified +3/-4 (7 lines); hunks: -88,12 +88,12; -1345,7 +1345,7 @@ def init_cuda_graph_state(; symbols: _mla_decode_kv_splits_cap, init_cuda_graph_state, __init__，涉及 `_mla_decode_kv_splits_cap, init_cuda_graph_state, __init__`；`python/sglang/srt/layers/attention/minicpm/backend.py` modified +3/-3 (6 lines); hunks: -428,7 +428,7 @@ def _compress_decode_keys(; -459,7 +459,7 @@ def get_topk_for_sparse(; symbols: _compress_decode_keys, get_topk_for_sparse, forward_extend，涉及 `_compress_decode_keys, get_topk_for_sparse, forward_extend`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minicpm/sparse_utils.py` modified +11/-11 (22 lines); hunks: -45,7 +45,7 @@ def compress_k_core_new(; -56,8 +56,8 @@ def compress_k_core_new(; symbols: compress_k_core_new, get_compress_k_v2, allocate_and_compress_keys
  - `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-7 (14 lines); hunks: -1408,7 +1408,7 @@ def __init__(; -2431,7 +2431,7 @@ def make_forward_metadata_from_raw_verify(; symbols: __init__, make_forward_metadata_from_raw_verify, make_forward_metadata_from_raw_decode, init_forward_metadata_out_graph
  - `python/sglang/srt/layers/attention/triton_backend.py` modified +3/-4 (7 lines); hunks: -88,12 +88,12; -1345,7 +1345,7 @@ def init_cuda_graph_state(; symbols: _mla_decode_kv_splits_cap, init_cuda_graph_state, __init__
  - `python/sglang/srt/layers/attention/minicpm/backend.py` modified +3/-3 (6 lines); hunks: -428,7 +428,7 @@ def _compress_decode_keys(; -459,7 +459,7 @@ def get_topk_for_sparse(; symbols: _compress_decode_keys, get_topk_for_sparse, forward_extend
  - `python/sglang/srt/layers/attention/dsa_backend.py` modified +2/-2 (4 lines); hunks: -968,7 +968,7 @@ def __init__(; -1092,7 +1092,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minicpm/sparse_utils.py
@@ -45,7 +45,7 @@ def compress_k_core_new(
-    max_context_length,
+    max_kv_len,
@@ -56,8 +56,8 @@ def compress_k_core_new(
-    # given max_context_length, kernel_size, and kernel_stride
-    max_chunks_per_seq = max(0, (max_context_length - kernel_size) // kernel_stride + 1)
+    # given max_kv_len, kernel_size, and kernel_stride
diff -- python/sglang/srt/layers/attention/deepseek_v4_backend.py
@@ -1408,7 +1408,7 @@ def __init__(
-        self.MAX_SEQ_LEN_FOR_CAPTURE = self.req_to_token.shape[1]
+        self.max_kv_len = self.req_to_token_pool.row_width
@@ -2431,7 +2431,7 @@ def make_forward_metadata_from_raw_verify(
-            max_seq_len=self.MAX_SEQ_LEN_FOR_CAPTURE,
+            max_seq_len=self.max_kv_len,
@@ -2501,7 +2501,7 @@ def make_forward_metadata_from_raw_decode(
diff -- python/sglang/srt/layers/attention/triton_backend.py
@@ -88,12 +88,12 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minicpm/sparse_utils.py` modified +11/-11; `python/sglang/srt/layers/attention/deepseek_v4_backend.py` modified +7/-7; `python/sglang/srt/layers/attention/triton_backend.py` modified +3/-4; `python/sglang/srt/layers/attention/minicpm/backend.py` modified +3/-3; `python/sglang/srt/layers/attention/dsa_backend.py` modified +2/-2; `python/sglang/srt/layers/attention/aiter_backend.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/minicpm/sparse_utils.py`, `python/sglang/srt/layers/attention/deepseek_v4_backend.py`, `python/sglang/srt/layers/attention/triton_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51524 - [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does

- 链接: https://github.com/sgl-project/sglang/pull/51524
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py`；关联提交 `db8c562023fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 126 个文件，+268/-128，可读 patch 1615 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py` modified +2/-1 (3 lines); hunks: -2,9 +2,10；`test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` modified +2/-1 (3 lines); hunks: -5,9 +5,10; symbols: test_compress_k_writes_each_head_once，涉及 `test_compress_k_writes_each_head_once`。
- 代码 diff 细节:
  - `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py` modified +2/-1 (3 lines); hunks: -2,9 +2,10
  - `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` modified +2/-1 (3 lines); hunks: -5,9 +5,10; symbols: test_compress_k_writes_each_head_once
- 关键代码摘录:

```diff
diff -- test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py
@@ -2,9 +2,10 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
+register_amd_ci(est_time=25, stage="base-a-jit-kernel-unit", runner_config="amd")
diff -- test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py
@@ -5,9 +5,10 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
+register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py` modified +2/-1; `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/minicpm_sala/test_get_block_table.py`, `test/registered/kernels/ops/attention/minicpm_sala/test_minicpm_compress_k.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50787 - [Fix] jit: Correctness and host-check fixes across JIT CUDA kernels

- 链接: https://github.com/sgl-project/sglang/pull/50787
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh`；关联提交 `22de5c4b8f43`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+440/-431，可读 patch 1513 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` modified +12/-11 (23 lines); hunks: -49,8 +49,7 @@ __global__ void get_block_table_cuda_blockwise(; -83,23 +82,22 @@ __global__ void get_block_table_cuda_elementwise(。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` modified +12/-11 (23 lines); hunks: -49,8 +49,7 @@ __global__ void get_block_table_cuda_blockwise(; -83,23 +82,22 @@ __global__ void get_block_table_cuda_elementwise(
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh
@@ -49,8 +49,7 @@ __global__ void get_block_table_cuda_blockwise(
-  int sparse_block_idx =
-      topk_idx[head_group_idx * token_num * kSparseTopK + token_idx * kSparseTopK + topk_idx_in_head];
+  int sparse_block_idx = topk_idx[(uint64_t(head_group_idx) * token_num + token_idx) * kSparseTopK + topk_idx_in_head];
@@ -83,23 +82,22 @@ __global__ void get_block_table_cuda_elementwise(
-    topk_idx_share[tidx] = topk_idx[bidx * kTopkPerBlock + tidx];
+    topk_idx_share[tidx] = topk_idx[uint64_t(bidx) * kTopkPerBlock + tidx];
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh` modified +12/-11
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/minicpm_sala/get_block_table.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- 链接: https://github.com/sgl-project/sglang/pull/53964
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `356e47594239`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 982 个文件，+475/-152267，可读 patch 165295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-145 (145 lines); hunks: -103,37 +103,6 @@ def teardown_function(_):; -154,27 +123,6 @@ def test_decode_does_not_duplicate_sparse_slots():; symbols: teardown_function, test_extend_allocates_at_sparse_boundaries, test_chunk_reuse_only_allocates_new_sparse_slots, test_decode_does_not_duplicate_sparse_slots，涉及 `teardown_function, test_extend_allocates_at_sparse_boundaries, test_chunk_reuse_only_allocates_new_sparse_slots`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-145 (145 lines); hunks: -103,37 +103,6 @@ def teardown_function(_):; -154,27 +123,6 @@ def test_decode_does_not_duplicate_sparse_slots():; symbols: teardown_function, test_extend_allocates_at_sparse_boundaries, test_chunk_reuse_only_allocates_new_sparse_slots, test_decode_does_not_duplicate_sparse_slots
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -103,37 +103,6 @@ def teardown_function(_):
-def test_extend_allocates_at_sparse_boundaries():
-    pool, _, req_pool_idx, allocator = make_pool_and_req()
-    cache = pool._aux_cache
-    alloc_extend(pool, req_pool_idx, seq_len=3)
-    assert allocator.available_size() == 39
-    assert len(cache.free_slots) == 25
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-145
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52071 - [Feat] minicpm5: Add MiniCPM5-15B-A2.5B support

- 链接: https://github.com/sgl-project/sglang/pull/52071
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/minicpm5.py`, `python/sglang/srt/models/minicpm5.py`；关联提交 `4550d0d6e095`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+836/-0，可读 patch 866 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm5.py` added +719/-0 (719 lines); hunks: -0,0 +1,719; symbols: MiniCPM5Attention, __init__, forward, MiniCPM5Gate，涉及 `MiniCPM5Attention, __init__, forward`；`python/sglang/srt/configs/minicpm5.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: MiniCPM5Config, __init__，涉及 `MiniCPM5Config, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm5.py` added +719/-0 (719 lines); hunks: -0,0 +1,719; symbols: MiniCPM5Attention, __init__, forward, MiniCPM5Gate
  - `python/sglang/srt/configs/minicpm5.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: MiniCPM5Config, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm5.py
@@ -0,0 +1,719 @@
+# Copyright 2025-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/configs/minicpm5.py
@@ -0,0 +1,113 @@
+# Copyright 2025-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm5.py` added +719/-0; `python/sglang/srt/configs/minicpm5.py` added +113/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm5.py`, `python/sglang/srt/configs/minicpm5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54065 - [Refactor] scheduler: Move Req into managers/req.py

- 链接: https://github.com/sgl-project/sglang/pull/54065
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `57d58964020f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 216 个文件，+1914/-1871，可读 patch 5536 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7；`python/sglang/srt/model_executor/model_runner_components/ngram_embedding_manager.py` modified +2/-1 (3 lines); hunks: -31,7 +31,8；`python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +2/-1 (3 lines); hunks: -41,7 +41,8；`python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-1 (3 lines); hunks: -37,7 +37,8。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7
  - `python/sglang/srt/model_executor/model_runner_components/ngram_embedding_manager.py` modified +2/-1 (3 lines); hunks: -31,7 +31,8
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +2/-1 (3 lines); hunks: -41,7 +41,8
  - `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-1 (3 lines); hunks: -37,7 +37,8
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +1/-1 (2 lines); hunks: -36,8 +36,8
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -8,7 +8,7 @@
-from sglang.srt.managers.schedule_batch import ReqKvInfo
+from sglang.srt.managers.req import ReqKvInfo
diff -- python/sglang/srt/model_executor/model_runner_components/ngram_embedding_manager.py
@@ -31,7 +31,8 @@
-    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
+    from sglang.srt.managers.req import Req
+    from sglang.srt.managers.schedule_batch import ScheduleBatch
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py
@@ -41,7 +41,8 @@
-    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
+    from sglang.srt.managers.req import Req
+    from sglang.srt.managers.schedule_batch import ScheduleBatch
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py
@@ -37,7 +37,8 @@
-    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
+    from sglang.srt.managers.req import Req
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1
  - runtime: `python/sglang/srt/model_executor/model_runner_components/ngram_embedding_manager.py` modified +2/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` modified +2/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/scheduler_runtime.py` modified +2/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/document_prefetch.py` modified +1/-1; `python/sglang/srt/models/unlimited_ocr_v2_support/retained_window.py` modified +1/-1; `python/sglang/srt/managers/schedule_batch.py` modified +8/-1624
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50277 - [Fix] minicpmv: Set loader attributes such as shared_experts_config on the inner model

- 链接: https://github.com/sgl-project/sglang/pull/50277
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `99f30aa43fbe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+7/-0，可读 patch 14 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +7/-0 (7 lines); hunks: -1530,6 +1530,13 @@ def __getattr__(self, name):; symbols: __getattr__, __setattr__, __call__，涉及 `__getattr__, __setattr__, __call__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +7/-0 (7 lines); hunks: -1530,6 +1530,13 @@ def __getattr__(self, name):; symbols: __getattr__, __setattr__, __call__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -1530,6 +1530,13 @@ def __getattr__(self, name):
+    def __setattr__(self, name, value):
+        # eval() returns the inner model, so attributes the loader sets must land on it.
+        if name in ("minicpmv", "config"):
+            super().__setattr__(name, value)
+        else:
+            setattr(self.minicpmv, name, value)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +7/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7；`docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7；`docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +1/-0; `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +1/-0; `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #52072 - [Fix] minicpm5: Recover XML calls and preserve Responses tools

- 链接: https://github.com/sgl-project/sglang/pull/52072
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/entrypoints/openai/responses_tools/minicpm.py`, `python/sglang/srt/function_call/minicpm5_detector.py`, `test/registered/unit/function_call/test_minicpm5_detector.py`；关联提交 `30fd0df4b5e3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+840/-514，可读 patch 1650 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/minicpm5_detector.py` modified +265/-244 (509 lines); hunks: -1,63 +1,210; -68,247 +215,121 @@ def __init__(self):; symbols: _extract_param_value, _parameter_text, _find_function_close, get_argument_type，涉及 `_extract_param_value, _parameter_text, _find_function_close`；`test/registered/unit/function_call/test_minicpm5_detector.py` modified +257/-222 (479 lines); hunks: -1,162 +1,64; -165,117 +67,250 @@ def test_multiple_calls_interleaved_text_v3():; symbols: make_tools_weather, make_tools_sum, make_tools_config, _tool，涉及 `make_tools_weather, make_tools_sum, make_tools_config`；`python/sglang/srt/entrypoints/openai/responses_tools/minicpm.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: tools_with_search_results, MiniCPMToolAdapter, from_request, input_item，涉及 `tools_with_search_results, MiniCPMToolAdapter, from_request`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/minicpm5_detector.py` modified +265/-244 (509 lines); hunks: -1,63 +1,210; -68,247 +215,121 @@ def __init__(self):; symbols: _extract_param_value, _parameter_text, _find_function_close, get_argument_type
  - `test/registered/unit/function_call/test_minicpm5_detector.py` modified +257/-222 (479 lines); hunks: -1,162 +1,64; -165,117 +67,250 @@ def test_multiple_calls_interleaved_text_v3():; symbols: make_tools_weather, make_tools_sum, make_tools_config, _tool
  - `python/sglang/srt/entrypoints/openai/responses_tools/minicpm.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: tools_with_search_results, MiniCPMToolAdapter, from_request, input_item
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/minicpm5_detector.py
@@ -1,63 +1,210 @@
-import re
-from typing import Dict, List, Optional
+import xml.etree.ElementTree as ET
+from typing import Dict, List, Optional, Tuple
+import regex
-from sglang.srt.function_call.core_types import (
diff -- test/registered/unit/function_call/test_minicpm5_detector.py
@@ -1,162 +1,64 @@
+import sys
-from sglang.srt.function_call.minicpm5_detector import (
-    MiniCPM5Detector,
-)
+from sglang.srt.function_call.minicpm5_detector import MiniCPM5Detector
-def make_tools_weather():
diff -- python/sglang/srt/entrypoints/openai/responses_tools/minicpm.py
@@ -0,0 +1,68 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/minicpm5_detector.py` modified +265/-244; `python/sglang/srt/entrypoints/openai/responses_tools/minicpm.py` added +68/-0
  - tests: `test/registered/unit/function_call/test_minicpm5_detector.py` modified +257/-222
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_minicpm5_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54331 - [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change

- 链接: https://github.com/sgl-project/sglang/pull/54331
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `918b20cc1a62`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 129 个文件，+31/-1605，可读 patch 2940 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +0/-26 (26 lines); hunks: -846,19 +846,6 @@ def init_resampler(; -1279,19 +1266,6 @@ def init_resampler(; symbols: init_resampler, get_vision_embedding, get_image_feature，涉及 `init_resampler, get_vision_embedding, get_image_feature`；`python/sglang/srt/models/minicpmo.py` modified +0/-2 (2 lines); hunks: -1678,8 +1678,6 @@ def get_omni_embedding(; symbols: get_omni_embedding，涉及 `get_omni_embedding`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +0/-26 (26 lines); hunks: -846,19 +846,6 @@ def init_resampler(; -1279,19 +1266,6 @@ def init_resampler(; symbols: init_resampler, get_vision_embedding, get_image_feature
  - `python/sglang/srt/models/minicpmo.py` modified +0/-2 (2 lines); hunks: -1678,8 +1678,6 @@ def get_omni_embedding(; symbols: get_omni_embedding
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -846,19 +846,6 @@ def init_resampler(
-    def get_vision_embedding(
-        self,
-        pixel_values: List[torch.Tensor],
-        patch_attn_mask: Optional[torch.Tensor] = None,
-        tgt_sizes: Optional[torch.Tensor] = None,
-    ) -> torch.Tensor:
diff -- python/sglang/srt/models/minicpmo.py
@@ -1678,8 +1678,6 @@ def get_omni_embedding(
-        bs = len(audio_embeddings)
-        # batch size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +0/-26; `python/sglang/srt/models/minicpmo.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`, `python/sglang/srt/models/minicpmo.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49863 - [Refactor] scheduler: Give the PD queues and preemption the retirer explicitly, and read the PD role from config

- 链接: https://github.com/sgl-project/sglang/pull/49863
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `54c761448668`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 61 个文件，+278/-301，可读 patch 2388 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-1 (1 lines); hunks: -156,7 +156,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant，涉及 `test_reserved_slots_are_excluded_from_full_pool_invariant`；`python/sglang/srt/managers/scheduler.py` modified +23/-36 (59 lines); hunks: -112,7 +112,10; -777,15 +780,23 @@ def __init__(; symbols: __init__, init_watch_dog_memory_saver_input_blocker, disaggregation_mode, init_disaggregation，涉及 `__init__, init_watch_dog_memory_saver_input_blocker, disaggregation_mode`；`python/sglang/srt/disaggregation/decode.py` modified +17/-16 (33 lines); hunks: -186,6 +186,9; -504,6 +507,7 @@ def __init__(; symbols: __init__, add, _check_if_req_exceed_kv_capacity, _abort_prealloc，涉及 `__init__, add, _check_if_req_exceed_kv_capacity`；`python/sglang/srt/managers/scheduler_components/load_inquirer.py` modified +11/-7 (18 lines); hunks: -5,7 +5,10; -34,7 +37,6; symbols: SchedulerLoadInquirer, _get_num_pending_tokens, get_num_waiting_uncached_tokens, get_loads，涉及 `SchedulerLoadInquirer, _get_num_pending_tokens, get_num_waiting_uncached_tokens`。
- 代码 diff 细节:
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-1 (1 lines); hunks: -156,7 +156,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invarian...; symbols: test_reserved_slots_are_excluded_from_full_pool_invariant
  - `python/sglang/srt/managers/scheduler.py` modified +23/-36 (59 lines); hunks: -112,7 +112,10; -777,15 +780,23 @@ def __init__(; symbols: __init__, init_watch_dog_memory_saver_input_blocker, disaggregation_mode, init_disaggregation
  - `python/sglang/srt/disaggregation/decode.py` modified +17/-16 (33 lines); hunks: -186,6 +186,9; -504,6 +507,7 @@ def __init__(; symbols: __init__, add, _check_if_req_exceed_kv_capacity, _abort_prealloc
  - `python/sglang/srt/managers/scheduler_components/load_inquirer.py` modified +11/-7 (18 lines); hunks: -5,7 +5,10; -34,7 +37,6; symbols: SchedulerLoadInquirer, _get_num_pending_tokens, get_num_waiting_uncached_tokens, get_loads
  - `python/sglang/srt/disaggregation/prefill.py` modified +8/-5 (13 lines); hunks: -130,6 +130,9; -298,6 +301,7 @@ def __init__(; symbols: __init__, add, _abort_room_waiters, _abort
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -156,7 +156,6 @@ def test_reserved_slots_are_excluded_from_full_pool_invariant():
-        disaggregation_mode=None,
diff -- python/sglang/srt/managers/scheduler.py
@@ -112,7 +112,10 @@
-from sglang.srt.disaggregation.mode import DisaggregationMode
+from sglang.srt.disaggregation.mode import (
+    DisaggregationMode,
+    current_disaggregation_mode,
+)
@@ -777,15 +780,23 @@ def __init__(
diff -- python/sglang/srt/disaggregation/decode.py
@@ -186,6 +186,9 @@
+    from sglang.srt.managers.scheduler_components.request_retirer import (
+        RequestRetirer,
+    )
@@ -504,6 +507,7 @@ def __init__(
+        request_retirer: RequestRetirer,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +0/-1
  - runtime: `python/sglang/srt/managers/scheduler.py` modified +23/-36; `python/sglang/srt/disaggregation/decode.py` modified +17/-16; `python/sglang/srt/managers/scheduler_components/load_inquirer.py` modified +11/-7; `python/sglang/srt/disaggregation/prefill.py` modified +8/-5; `python/sglang/srt/managers/scheduler_components/output_streamer.py` modified +6/-4; `python/sglang/srt/managers/scheduler_components/deferred_responses.py` modified +5/-4
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_minicpm5_detector.py`, `test/registered/unit/layers/test_minicpm_sparse_cache.py`；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_minicpm5_detector.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7; symbols: _tool，涉及 `_tool`；`test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7; symbols: RecordingAllocator，涉及 `RecordingAllocator`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_minicpm5_detector.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7; symbols: _tool
  - `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7; symbols: RecordingAllocator
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_minicpm5_detector.py
@@ -7,7 +7,7 @@
-register_cpu_ci(1.0, "base-a-test-cpu")
+register_cpu_ci(2, "base-a-test-cpu")
diff -- test/registered/unit/layers/test_minicpm_sparse_cache.py
@@ -24,7 +24,7 @@
-register_cpu_ci(est_time=10, suite="base-a-test-cpu")
+register_cpu_ci(est_time=3, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_minicpm5_detector.py` modified +1/-1; `test/registered/unit/layers/test_minicpm_sparse_cache.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_minicpm5_detector.py`, `test/registered/unit/layers/test_minicpm_sparse_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55790 - [Refactor] qwen: Decide shared-expert fusion once per model

- 链接: https://github.com/sgl-project/sglang/pull/55790
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`；关联提交 `436aaf05c23f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+893/-179，可读 patch 1562 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpmv.py` modified +10/-2 (12 lines); hunks: -1461,14 +1461,22 @@ class MiniCPMV:; symbols: MiniCPMV, shared_experts_fusion_disable_reason, num_fusable_shared_experts, __init__，涉及 `MiniCPMV, shared_experts_fusion_disable_reason, num_fusable_shared_experts`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpmv.py` modified +10/-2 (12 lines); hunks: -1461,14 +1461,22 @@ class MiniCPMV:; symbols: MiniCPMV, shared_experts_fusion_disable_reason, num_fusable_shared_experts, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpmv.py
@@ -1461,14 +1461,22 @@ class MiniCPMV:
+    # 4.6/4.7 nest a Qwen3.5 config (dense or MoE) under ``text_config``;
+    # older versions are dense, for which the Qwen3.5 hooks fuse nothing.
+    shared_experts_appended_by_layer = True
-        # 4.6/4.7 nest a Qwen3.5 config (dense or MoE) under ``text_config``;
-        # older versions are dense, for which the Qwen3.5 gate answers None.
+    @staticmethod
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +10/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpmv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55847 - [Refactor] aiter: Decide whether AITER is on in one use_aiter() helper

- 链接: https://github.com/sgl-project/sglang/pull/55847
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm5.py`；关联提交 `f59ded83a258`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+254/-199，可读 patch 1807 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minicpm5.py` modified +3/-2 (5 lines); hunks: -66,12 +66,13。
- 代码 diff 细节:
  - `python/sglang/srt/models/minicpm5.py` modified +3/-2 (5 lines); hunks: -66,12 +66,13
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minicpm5.py
@@ -66,12 +66,13 @@
-from sglang.srt.utils import get_bool_env_var, is_cuda, is_hip, is_npu
+from sglang.srt.utils import is_cuda, is_hip, is_npu
+from sglang.srt.utils.aiter import use_aiter
-_use_aiter = _is_hip and get_bool_env_var("SGLANG_USE_AITER")
+_use_aiter = use_aiter()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minicpm5.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minicpm5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55849 - [Fix] minicpmv: Fix MiniCPM-V 4.5 Resampler4_5 2D pos_embed swap and chat template enable_thinking handling

- 链接: https://github.com/sgl-project/sglang/pull/55849
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpmv.py`, `test/registered/unit/models/test_minicpmv_resampler.py`；关联提交 `d48456e66dfd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+218/-10，可读 patch 320 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_minicpmv_resampler.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: _IdentityLinear, forward, _SpyAttention, __init__，涉及 `_IdentityLinear, forward, _SpyAttention`；`python/sglang/srt/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -520,8 +520,8 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_minicpmv_resampler.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: _IdentityLinear, forward, _SpyAttention, __init__
  - `python/sglang/srt/models/minicpmv.py` modified +2/-2 (4 lines); hunks: -520,8 +520,8 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_minicpmv_resampler.py
@@ -0,0 +1,84 @@
+"""Unit test for MiniCPM-V 4.5 Resampler4_5 2D positional embedding placement."""
+import unittest
+import torch
+import torch.nn as nn
+from sglang.srt.models.minicpmv import Resampler4_5
+from sglang.test.ci.ci_register import register_cpu_ci
diff -- python/sglang/srt/models/minicpmv.py
@@ -520,8 +520,8 @@ def forward(
-        k = x
-        v = x + pos_embed_2d
+        k = x + pos_embed_2d
+        v = x
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_minicpmv_resampler.py` added +84/-0
  - runtime: `python/sglang/srt/models/minicpmv.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minicpmv_resampler.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- 状态/时间: merged / 2026-12-07T22:50:30Z

加载器与模型实现以前通过 models 包取得权重名映射和自动加载器，现在统一从 model_loader.auto_loader 引入。应同时检查模块导入与使用重映射名称的权重加载。此次迁移本身不能用来估计服务速度变化。

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [改动源码: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [完整补丁 1,231 行，42 个文件，+290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #56374 - [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for LLaDA-2.1, Intern-S2-Mobius, MiniCPM5-2B, and LFM3

- 链接: https://github.com/sgl-project/sglang/pull/56374
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`；关联提交 `3cb2ac5a0e30`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+115/-10，可读 patch 275 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +23/-1 (24 lines); hunks: -28,15 +28,17; -59,6 +61,7 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +23/-1 (24 lines); hunks: -28,15 +28,17; -59,6 +61,7 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b.jsx
@@ -28,15 +28,17 @@
-  supportedHardware: ["h200", "rtxpro6000", "rtx5090", "dgx-spark"],
+  supportedHardware: ["h200", "rtxpro6000", "rtx5090", "dgx-spark", "xeon"],
+    { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
+  runModes: (s) => s.hw === "xeon" ? ["python"] : ["python", "docker"],
@@ -59,6 +61,7 @@ export const config = {
+          disabled: (sel) => sel.hw === "xeon",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +23/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- 链接: https://github.com/sgl-project/sglang/pull/57391
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`；关联提交 `c1e8dcc57aa1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 352 个文件，+8440/-8966，可读 patch 17764 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +18/-18 (36 lines); hunks: -1,8 +1,8; -22,7 +22,7 @@ export const benchmarks = [；`docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -2,7 +2,7; -15,7 +15,7；`docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ export const config = {；`docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +6/-6 (12 lines); hunks: -371,12 +371,12 @@ Overall accuracy: 0.527; -430,7 +430,7 @@ Max ITL (ms): 5.79。
- 代码 diff 细节:
  - `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +18/-18 (36 lines); hunks: -1,8 +1,8; -22,7 +22,7 @@ export const benchmarks = [
  - `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -2,7 +2,7; -15,7 +15,7
  - `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ export const config = {
  - `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +6/-6 (12 lines); hunks: -371,12 +371,12 @@ Overall accuracy: 0.527; -430,7 +430,7 @@ Max ITL (ms): 5.79
  - `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx
@@ -1,8 +1,8 @@
-// Speed: `python3 -m sglang.benchmark.serving --flush-cache` against the exact cell
+// Speed: `python3 -m sglang.benchmark.server_traffic --flush-cache` against the exact cell
-// tokens_per_sec_per_gpu is bench_serving's total (input+output) throughput;
+// tokens_per_sec_per_gpu is server_traffic's total (input+output) throughput;
@@ -22,7 +22,7 @@ export const benchmarks = [
-    notes: "1×GB300, TP=1. Speed: bench_serving random 8192/1024, --flush-cache. GSM8K stop rate 100%.",
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx
@@ -2,7 +2,7 @@
-// `python3 -m sglang.benchmark.serving`, random 1024/1024, against the exact cell
+// `python3 -m sglang.benchmark.server_traffic`, random 1024/1024, against the exact cell
@@ -15,7 +15,7 @@
-// Mean (bench_serving's headline lines) rather than claimed as P50 — same
+// Mean (server_traffic's headline lines) rather than claimed as P50 — same
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b.jsx
@@ -97,7 +97,7 @@ export const config = {
-`python3 -m sglang.benchmark.serving \\
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/openbmb/minicpm-v-4.7-benchmarks.jsx` modified +18/-18; `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +2/-2; `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +1/-1; `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +6/-6
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915; `python/sglang/benchmark/server_traffic.py` added +2923/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- 链接: https://github.com/sgl-project/sglang/pull/54831
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`；关联提交 `4629df29925d`
- 自动提取（不是人工审计）: GitHub files API，128 个文件，+1671/-381，可读补丁 2898 行。

- `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ title: MiniCPM-V 4.6
- `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ title: MiniCPM-V 4.7

```diff
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx
@@ -3,6 +3,7 @@ title: MiniCPM-V 4.6
+capabilities: [vlm, mllm, vqa, video-understanding]
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx
@@ -3,6 +3,7 @@ title: MiniCPM-V 4.7
+capabilities: [vlm, mllm, vqa, video-understanding]
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +3/-1 (4 lines); hunks: -3,9 +3,11 @@ title: MiniCPM-V 4.6
- `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +3/-1 (4 lines); hunks: -3,9 +3,11 @@ title: MiniCPM-V 4.7
- `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` modified +3/-0 (3 lines); hunks: -2,8 +2,11

```diff
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx
@@ -3,9 +3,11 @@ title: MiniCPM-V 4.6
-capabilities: [vlm, mllm, vqa, video-understanding]
+capabilities: [vlm, mllm, vqa, video-understanding, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx
@@ -3,9 +3,11 @@ title: MiniCPM-V 4.7
-capabilities: [vlm, mllm, vqa, video-understanding]
+capabilities: [vlm, mllm, vqa, video-understanding, moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx
@@ -2,8 +2,11 @@
+capabilities: [reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- 链接: https://github.com/sgl-project/sglang/pull/58989
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx`, `docs/src/snippets/configs/openbmb/minicpm-v-4_6.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`；关联提交 `6db9b2958649`
- 自动提取（不是人工审计）: GitHub files API，268 个文件，+17824/-17086，可读补丁 38126 行。

- `docs/src/snippets/configs/openbmb/minicpm-v-4_6.jsx` added +287/-0 (287 lines); hunks: -0,0 +1,287
- `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +2/-2 (4 lines); hunks: -55,7 +55,7 @@ export const config = {; -93,7 +93,7 @@ export const config = {
- `docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx` modified +1/-1 (2 lines); hunks: -34,7 +34,7 @@ export const config = {
- `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +3/-2 (5 lines); hunks: -49,9 +49,10 @@ For the general SGLang installation guide (PyPI, source, Dock...

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm-v-4_6.jsx
@@ -0,0 +1,287 @@
+// Migrated from legacy minicpm-v-4_6-deployment.jsx to unified <Deployment /> config.
+export const config = (() => {
+  // NVIDIA platforms listed in chronological generation order:
+  //   - A100 (Ampere, sm_80): FA3 falls back to flashinfer.
+  //   - H100 / H200 (Hopper, sm_90a): same kernel family.
+  //   - B200 (Blackwell, sm_100a): sglang auto-picks trtllm_mha; pinned
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b.jsx
@@ -55,7 +55,7 @@ export const config = {
-      title: "Speculative Decoding",
+      title: "Speculative",
@@ -93,7 +93,7 @@ export const config = {
-  // Reproduce command for the Benchmark card's "⚡ Reproduce" modal. No
+  // Reproduce command for the Benchmark card's "Reproduce" modal. No
diff -- docs/src/snippets/configs/openbmb/minicpm-v-4.7.jsx
@@ -34,7 +34,7 @@ export const config = {
-      title: "Speculative Decoding",
```

### PR #59225 - [Doc] docs: Polish site-wide layout, accessibility, icons, and configs

- 链接: https://github.com/sgl-project/sglang/pull/59225
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx`；关联提交 `5c9fe937312f`
- 自动提取（不是人工审计）: GitHub files API，129 个文件，+2562/-1586，可读补丁 8848 行。

- `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx` modified +2/-2 (4 lines); hunks: -330,7 +330,7 @@ Prompt token counts from the validation probes. The counts d...; -340,7 +340,7 @@ Prompt token counts from the validation probes. The counts d...

```diff
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_7.mdx
@@ -330,7 +330,7 @@ Prompt token counts from the validation probes. The counts depend on the image s
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>none (<code>"16x"</code>)</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>none (<code>{"\"16x\""}</code>)</td>
@@ -340,7 +340,7 @@ Prompt token counts from the validation probes. The counts depend on the image s
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>none (<code>"16x"</code>)</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>none (<code>{"\"16x\""}</code>)</td>
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- 链接: https://github.com/sgl-project/sglang/pull/58324
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`, `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx`, `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx`, `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx`；关联提交 `7ee124b5277c`
- 自动提取（不是人工审计）: GitHub files API，57 个文件，+158/-136，可读补丁 846 行。

- `docs/src/snippets/configs/openbmb/minicpm5-2b.jsx` modified +4/-4 (8 lines); hunks: -111,10 +111,10 @@ export const config = {
- `docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,7 +1,7
- `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +2/-2 (4 lines); hunks: -34,7 +34,7 @@ Pull the nightly Docker image (rolling tag, tracks `main`):; -301,7 +301,7 @@ To get the final natural-language answer, feed the tool's re...
- `docs/cookbook/autoregressive/OpenBMB/MiniCPM5-2B.mdx` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ Then run the **Python** output of the command panel below in t...
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b.jsx
@@ -111,10 +111,10 @@ export const config = {
-    h200:    "lmsysorg/sglang:dev",
-    rtxpro6000: "lmsysorg/sglang:dev",
-    rtx5090: "lmsysorg/sglang:dev",
-    "dgx-spark": "lmsysorg/sglang:dev",
+    h200:    "lmsysorg/sglang-nightly:dev",
+    rtxpro6000: "lmsysorg/sglang-nightly:dev",
diff -- docs/src/snippets/configs/openbmb/minicpm5-2b-benchmarks.jsx
@@ -1,7 +1,7 @@
-// RTX 5090 32GB (`zijiexia-5090-1gpu`, `lmsysorg/sglang:dev` @ 30705c004c) with
+// RTX 5090 32GB (`zijiexia-5090-1gpu`, `lmsysorg/sglang-nightly:dev` @ 30705c004c) with
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx
@@ -34,7 +34,7 @@ Pull the nightly Docker image (rolling tag, tracks `main`):
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
@@ -301,7 +301,7 @@ To get the final natural-language answer, feed the tool's result back as a `tool
-- Docker Image: `lmsysorg/sglang:dev` (transformers 5.6.0, sgl-kernel 0.4.2.post1)
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- 链接: https://github.com/sgl-project/sglang/pull/59086
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minicpm.py`, `python/sglang/srt/models/minicpm3.py`, `python/sglang/srt/models/minicpmo.py`, `python/sglang/srt/models/minicpmv.py`；关联提交 `38aa6c343b0e`
- 自动提取（不是人工审计）: GitHub files API，331 个文件，+7634/-15000，可读补丁 36306 行。

- `python/sglang/srt/models/minicpm.py` modified +3/-14 (17 lines); hunks: -26,9 +26,9; -57,19 +57,8 @@ def __init__(; symbols: __init__
- `python/sglang/srt/models/minicpm3.py` modified +3/-14 (17 lines); hunks: -25,9 +25,9; -57,19 +57,8 @@ def __init__(; symbols: __init__
- `python/sglang/srt/models/minicpmv.py` modified +2/-9 (11 lines); hunks: -57,7 +57,7; -1530,14 +1530,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; symbols: load_weights
- `python/sglang/srt/models/minicpmo.py` modified +2/-8 (10 lines); hunks: -44,6 +44,7; -1700,14 +1701,7 @@ def forward(; symbols: forward, load_weights

```diff
diff -- python/sglang/srt/models/minicpm.py
@@ -26,9 +26,9 @@
-    MergedColumnParallelLinear,
+    init_gated_mlp_projections,
@@ -57,19 +57,8 @@ def __init__(
-        self.gate_up_proj = MergedColumnParallelLinear(
-            hidden_size,
-            [intermediate_size] * 2,
diff -- python/sglang/srt/models/minicpm3.py
@@ -25,9 +25,9 @@
-    MergedColumnParallelLinear,
+    init_gated_mlp_projections,
@@ -57,19 +57,8 @@ def __init__(
-        self.gate_up_proj = MergedColumnParallelLinear(
-            hidden_size,
-            [intermediate_size] * 2,
diff -- python/sglang/srt/models/minicpmv.py
@@ -57,7 +57,7 @@
```

### PR #60237 - [Fix] multimodal: Fix MiniCPM-V 4.6/4.7 video preprocessing CUDA/CPU device mismatch

- 链接: https://github.com/sgl-project/sglang/pull/60237
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minicpmv4_6.py`；关联提交 `e97f27cfc124`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+4/-1，可读补丁 19 行。

- `python/sglang/srt/multimodal/processors/minicpmv4_6.py` modified +4/-1 (5 lines); hunks: -243,7 +243,9 @@ def pad_divisor(self) -> int:; -315,6 +317,7 @@ class MiniCPMV4_6MultimodalProcessor(BaseMultimodalProcessor):; symbols: pad_divisor, _normalize, __call__, MiniCPMV4_6MultimodalProcessor

```diff
diff -- python/sglang/srt/multimodal/processors/minicpmv4_6.py
@@ -243,7 +243,9 @@ def pad_divisor(self) -> int:
-        return (t - self.image_mean.to(t.dtype)) / self.image_std.to(t.dtype)
+        mean = self.image_mean.to(device=t.device, dtype=t.dtype)
+        std = self.image_std.to(device=t.device, dtype=t.dtype)
+        return (t - mean) / std
@@ -315,6 +317,7 @@ class MiniCPMV4_6MultimodalProcessor(BaseMultimodalProcessor):
+    gpu_video_decode = False
```

### PR #60271 - [Refactor] env: Remove redundant runtime switches and unused private arguments

- 链接: https://github.com/sgl-project/sglang/pull/60271
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minicpm.py`；关联提交 `2bc4165345a5`
- 自动提取（不是人工审计）: GitHub files API，321 个文件，+1749/-2781，可读补丁 11192 行。

- `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +1/-18 (19 lines); hunks: -7,7 +7,6; -25,23 +24,7 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/minicpm.py
@@ -7,7 +7,6 @@
-from sglang.srt.environ import envs
@@ -25,23 +24,7 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any) -> dict:
-    if envs.SGLANG_MINICPM_FORCE_DENSE.get():
-        dense_backends = {
-            "minicpm_flashattn": ("fa4" if get_platform().is_blackwell else "fa3"),
-            "minicpm_flashinfer": "flashinfer",
```

### PR #61279 - [Doc] docs: Migrate python -m sglang.launch_server examples to sglang serve

- 链接: https://github.com/sgl-project/sglang/pull/61279
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx`；关联提交 `eb4ccf97aea6`
- 自动提取（不是人工审计）: GitHub files API，208 个文件，+686/-690，可读补丁 6072 行。

- `docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx` modified +1/-1 (2 lines); hunks: -307,7 +307,7 @@ To get the final natural-language answer, feed the tool's re...

```diff
diff -- docs/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx
@@ -307,7 +307,7 @@ To get the final natural-language answer, feed the tool's result back as a `tool
-CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server \
+CUDA_VISIBLE_DEVICES=0 sglang serve \
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
