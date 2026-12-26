# SGLang Ling 3.0 (BailingMoeV3) 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` | [#38434](https://github.com/sgl-project/sglang/pull/38434), [#38527](https://github.com/sgl-project/sglang/pull/38527), [#38539](https://github.com/sgl-project/sglang/pull/38539), [#39419](https://github.com/sgl-project/sglang/pull/39419), [#44301](https://github.com/sgl-project/sglang/pull/44301) |
| `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` | [#33556](https://github.com/sgl-project/sglang/pull/33556), [#33882](https://github.com/sgl-project/sglang/pull/33882), [#34363](https://github.com/sgl-project/sglang/pull/34363), [#35861](https://github.com/sgl-project/sglang/pull/35861), [#36204](https://github.com/sgl-project/sglang/pull/36204), [#38434](https://github.com/sgl-project/sglang/pull/38434) |
| `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` | [#34283](https://github.com/sgl-project/sglang/pull/34283), [#34395](https://github.com/sgl-project/sglang/pull/34395), [#38434](https://github.com/sgl-project/sglang/pull/38434) |
| `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` | [#44301](https://github.com/sgl-project/sglang/pull/44301), [#44307](https://github.com/sgl-project/sglang/pull/44307), [#52598](https://github.com/sgl-project/sglang/pull/52598) |
| `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` | [#52598](https://github.com/sgl-project/sglang/pull/52598), [#53082](https://github.com/sgl-project/sglang/pull/53082), [#56003](https://github.com/sgl-project/sglang/pull/56003) |
| `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx` | [#56003](https://github.com/sgl-project/sglang/pull/56003), [#61157](https://github.com/sgl-project/sglang/pull/61157), [#61528](https://github.com/sgl-project/sglang/pull/61528) |
| `docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx` | [#61528](https://github.com/sgl-project/sglang/pull/61528), [#61557](https://github.com/sgl-project/sglang/pull/61557) |
| `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` | [#33556](https://github.com/sgl-project/sglang/pull/33556), [#34363](https://github.com/sgl-project/sglang/pull/34363), [#35861](https://github.com/sgl-project/sglang/pull/35861), [#36204](https://github.com/sgl-project/sglang/pull/36204), [#36364](https://github.com/sgl-project/sglang/pull/36364) |
| `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` | [#38434](https://github.com/sgl-project/sglang/pull/38434), [#38527](https://github.com/sgl-project/sglang/pull/38527), [#39419](https://github.com/sgl-project/sglang/pull/39419) |
| `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` | [#38434](https://github.com/sgl-project/sglang/pull/38434), [#38527](https://github.com/sgl-project/sglang/pull/38527), [#39419](https://github.com/sgl-project/sglang/pull/39419) |
| `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` | [#33556](https://github.com/sgl-project/sglang/pull/33556), [#33882](https://github.com/sgl-project/sglang/pull/33882), [#34363](https://github.com/sgl-project/sglang/pull/34363), [#35861](https://github.com/sgl-project/sglang/pull/35861), [#36204](https://github.com/sgl-project/sglang/pull/36204), [#36364](https://github.com/sgl-project/sglang/pull/36364) |
| `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx` | [#34283](https://github.com/sgl-project/sglang/pull/34283), [#34395](https://github.com/sgl-project/sglang/pull/34395) |
| `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` | [#34283](https://github.com/sgl-project/sglang/pull/34283), [#34395](https://github.com/sgl-project/sglang/pull/34395), [#56778](https://github.com/sgl-project/sglang/pull/56778) |
| `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx` | [#44301](https://github.com/sgl-project/sglang/pull/44301), [#44307](https://github.com/sgl-project/sglang/pull/44307) |
| `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx` | [#44301](https://github.com/sgl-project/sglang/pull/44301), [#44307](https://github.com/sgl-project/sglang/pull/44307) |
| `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx` | [#52598](https://github.com/sgl-project/sglang/pull/52598), [#53082](https://github.com/sgl-project/sglang/pull/53082) |
| `docs/src/snippets/configs/inclusionAI/ling-3.2-air.jsx` | [#52598](https://github.com/sgl-project/sglang/pull/52598) |
| `docs/src/snippets/configs/inclusionAI/ling-3.2-flash-benchmarks.jsx` | [#56003](https://github.com/sgl-project/sglang/pull/56003) |
| `docs/src/snippets/configs/inclusionAI/ling-3.2-flash.jsx` | [#56003](https://github.com/sgl-project/sglang/pull/56003), [#61157](https://github.com/sgl-project/sglang/pull/61157) |
| `docs/src/snippets/configs/inclusionAI/ling-3.3-flash-benchmarks.jsx` | [#61557](https://github.com/sgl-project/sglang/pull/61557) |
| `docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx` | [#61528](https://github.com/sgl-project/sglang/pull/61528), [#61557](https://github.com/sgl-project/sglang/pull/61557) |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-flash-VL-FP8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-flash-VL-fp4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-flash-VL-int4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-flash-VL.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-flash-fp4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-flash-fp8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-flash-int4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-flash.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-tiny-fp8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-tiny-int4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.0-tiny.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.1-flash.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.2-air.json` | [#52598](https://github.com/sgl-project/sglang/pull/52598) |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.2-flash.json` | [#56003](https://github.com/sgl-project/sglang/pull/56003) |
| `python/sglang/cli/_commands/inclusionAI--Ling-3.3-flash.json` | [#61528](https://github.com/sgl-project/sglang/pull/61528), [#61557](https://github.com/sgl-project/sglang/pull/61557) |
| `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` | [#38526](https://github.com/sgl-project/sglang/pull/38526), [#52593](https://github.com/sgl-project/sglang/pull/52593) |
| `python/sglang/srt/function_call/ling3_detector.py` | [#33561](https://github.com/sgl-project/sglang/pull/33561), [#56021](https://github.com/sgl-project/sglang/pull/56021), [#57831](https://github.com/sgl-project/sglang/pull/57831) |
| `python/sglang/srt/models/bailing_mm_v3.py` | [#38526](https://github.com/sgl-project/sglang/pull/38526), [#52593](https://github.com/sgl-project/sglang/pull/52593) |
| `python/sglang/srt/models/bailing_moe_v3.py` | [#33561](https://github.com/sgl-project/sglang/pull/33561), [#36584](https://github.com/sgl-project/sglang/pull/36584), [#38526](https://github.com/sgl-project/sglang/pull/38526), [#48390](https://github.com/sgl-project/sglang/pull/48390), [#52593](https://github.com/sgl-project/sglang/pull/52593) |
| `test/registered/unit/models/test_bailing_moe_v3_shared_expert_fusion_layout.py` | 未匹配到收录的 PR |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 28
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 28
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-08-05 | [#33556](https://github.com/sgl-project/sglang/pull/33556) | merged | Add Ling-3.0-flash cookbook | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` |
| 2026-08-07 | [#33882](https://github.com/sgl-project/sglang/pull/33882) | merged | Docs: Ling-3.0-flash cookbook — serve native 256K, drop YaRN override | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` |
| 2026-08-10 | [#34283](https://github.com/sgl-project/sglang/pull/34283) | merged | Cookbook: add Ling-3.0-tiny | `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` |
| 2026-08-11 | [#34363](https://github.com/sgl-project/sglang/pull/34363) | merged | [Docs] Add Ling-3.0-flash INT4 and MXFP4 recipes | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` |
| 2026-08-11 | [#34395](https://github.com/sgl-project/sglang/pull/34395) | merged | [Docs] Add Ling-3.0-tiny INT4 recipes | `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` |
| 2026-08-21 | [#35861](https://github.com/sgl-project/sglang/pull/35861) | merged | docs: add DSPARK speculative decoding option to Ling-3.0-flash cookbook | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` |
| 2026-08-24 | [#36204](https://github.com/sgl-project/sglang/pull/36204) | merged | docs: mark Ling-3.0-flash DSPARK verified for all four quantizations on H200 | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` |
| 2026-08-27 | [#33561](https://github.com/sgl-project/sglang/pull/33561) | merged | [Model] Support Ling-3.0-flash (BailingMoeV3) | `python/sglang/srt/models/bailing_moe_v3.py`, `python/sglang/srt/function_call/ling3_detector.py` |
| 2026-08-27 | [#36364](https://github.com/sgl-project/sglang/pull/36364) | merged | docs(cookbook): add GB10 (DGX Spark) MXFP4 cells for Ling-3.0-flash | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` |
| 2026-08-27 | [#36584](https://github.com/sgl-project/sglang/pull/36584) | merged | Fix BailingMoeV3 reading enable_dp_lm_head off live topology instead of config | `python/sglang/srt/models/bailing_moe_v3.py` |
| 2026-09-08 | [#38434](https://github.com/sgl-project/sglang/pull/38434) | merged | Add Ling-3.0-flash-VL cookbook | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` |
| 2026-09-08 | [#38539](https://github.com/sgl-project/sglang/pull/38539) | merged | Point Ling-3.0-flash-VL cookbook install section at the model image | `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` |
| 2026-09-10 | [#38527](https://github.com/sgl-project/sglang/pull/38527) | merged | Add INT4 and FP4 lanes to the Ling-3.0-flash-VL cookbook | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` |
| 2026-09-16 | [#38526](https://github.com/sgl-project/sglang/pull/38526) | merged | Add Ling-3.0-flash-VL model support | `python/sglang/srt/models/bailing_mm_v3.py`, `python/sglang/srt/models/bailing_moe_v3.py`, `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` |
| 2026-09-18 | [#39419](https://github.com/sgl-project/sglang/pull/39419) | merged | Verify the Ling-3.0-flash-VL FP4 lane on H200 and disable shared-expert fusion in quant recipes | `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` |
| 2026-10-14 | [#44301](https://github.com/sgl-project/sglang/pull/44301) | merged | [Doc] cookbook: add Ling-3.1-flash | `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` |
| 2026-10-19 | [#44307](https://github.com/sgl-project/sglang/pull/44307) | merged | [Doc] cookbook: GB300 full-set accuracy and tool follow-up output for Ling-3.1-flash | `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` |
| 2026-11-23 | [#52598](https://github.com/sgl-project/sglang/pull/52598) | merged | [Doc] cookbook: Add Ling-3.2-air | `docs/src/snippets/configs/inclusionAI/ling-3.2-air.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` |
| 2026-11-25 | [#53082](https://github.com/sgl-project/sglang/pull/53082) | merged | [Doc] cookbook: Update Ling-3.2-air MTP benchmarks | `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` |
| 2026-12-03 | [#48390](https://github.com/sgl-project/sglang/pull/48390) | merged | [Feat] bailing: add TP-only FP8 and native Ling3 serving support | `python/sglang/srt/models/bailing_moe_v3.py` |
| 2026-12-07 | [#56003](https://github.com/sgl-project/sglang/pull/56003) | merged | [Doc] cookbook: Add Ling-3.2-flash | `docs/src/snippets/configs/inclusionAI/ling-3.2-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.2-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx` |
| 2026-12-08 | [#56021](https://github.com/sgl-project/sglang/pull/56021) | merged | [Fix] function_call: Preserve text around streamed Ling3 tool calls | `python/sglang/srt/function_call/ling3_detector.py` |
| 2026-12-10 | [#52593](https://github.com/sgl-project/sglang/pull/52593) | merged | [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark | `python/sglang/srt/models/bailing_moe_v3.py`, `python/sglang/srt/models/bailing_mm_v3.py`, `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` |
| 2026-12-17 | [#56778](https://github.com/sgl-project/sglang/pull/56778) | merged | [Doc] [Intel] cookbook: Add Intel Arc B-Series (BMG) configs for Ornith-1.0/1.5, Laguna-XS-2.1, and Ling-3.0-Tiny | `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` |
| 2026-12-22 | [#57831](https://github.com/sgl-project/sglang/pull/57831) | merged | [Fix] function_call: Preserve text around non-streaming Ling3 tool calls | `python/sglang/srt/function_call/ling3_detector.py` |
| 2026-12-24 | [#61157](https://github.com/sgl-project/sglang/pull/61157) | merged | [Doc] cookbook: Update Ling-3.2-flash image tag to v1.0.1 | `docs/src/snippets/configs/inclusionAI/ling-3.2-flash.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx` |
| 2026-12-25 | [#61528](https://github.com/sgl-project/sglang/pull/61528) | merged | [Doc] cookbook: Add Ling-3.3-flash deployment and CLI recipes | `docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx`, `python/sglang/cli/_commands/inclusionAI--Ling-3.3-flash.json` |
| 2026-12-25 | [#61557](https://github.com/sgl-project/sglang/pull/61557) | merged | [Doc] cookbook: Upgrade Ling-3.3-flash cookbook with benchmarks and Playground axes | `docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx` |

## 逐 PR diff 审计卡

### PR #33556 - Add Ling-3.0-flash cookbook

- 链接: https://github.com/sgl-project/sglang/pull/33556
- 状态/时间: merged / 2026-08-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；关联提交 `b3cdd016baeb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+990/-19，可读 patch 1138 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` added +615/-0 (615 lines); hunks: -0,0 +1,615；`docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` added +97/-0 (97 lines); hunks: -0,0 +1,97；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` added +206/-0 (206 lines); hunks: -0,0 +1,206; symbols: cards，涉及 `cards`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` added +615/-0 (615 lines); hunks: -0,0 +1,615
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` added +97/-0 (97 lines); hunks: -0,0 +1,97
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` added +206/-0 (206 lines); hunks: -0,0 +1,206; symbols: cards
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx
@@ -0,0 +1,615 @@
+export const config = {
+  modelName: "Ling-3.0-flash",
+  supportedHardware: ["h20-3e", "h200", "h800", "h100", "b200", "gb300"],
+  groupHardware: false,
+  variants: [
+    { id: "default", label: "Ling-3.0-flash" },
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx
@@ -0,0 +1,97 @@
+// Ling-3.0-flash per-cell benchmark numbers, keyed by the same `match` tuple as
+// ling-3.0-flash.jsx cells. See _deployment.jsx for the speed/accuracy schema.
+//
+// Accuracy harness (one harness for the whole GSM8K column, per
+// config.benchmarkCommands.accuracy): sgl-eval run gsm8k, full 1319 questions,
+// --num-threads 32. Every filled entry below also recorded 100% stop /
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx
@@ -0,0 +1,206 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` added +615/-0; `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` added +97/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` added +206/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/cookbook/autoregressive/InclusionAI/Ring-2.6-1T.mdx`, `docs/cookbook/autoregressive/intro.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #33882 - Docs: Ling-3.0-flash cookbook — serve native 256K, drop YaRN override

- 链接: https://github.com/sgl-project/sglang/pull/33882
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；关联提交 `0da25ee6f79a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-86，可读 patch 426 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +0/-84 (84 lines); hunks: -125,13 +125,10 @@ sgl-eval run gsm8k \\; -140,13 +137,10 @@ sgl-eval run gsm8k \\；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +2/-2 (4 lines); hunks: -42,7 +42,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -61,7 +61,7 @@ It is a hybrid-reasoning model with thinking enabled by defaul...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +0/-84 (84 lines); hunks: -125,13 +125,10 @@ sgl-eval run gsm8k \\; -140,13 +137,10 @@ sgl-eval run gsm8k \\
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +2/-2 (4 lines); hunks: -42,7 +42,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -61,7 +61,7 @@ It is a hybrid-reasoning model with thinking enabled by defaul...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx
@@ -125,13 +125,10 @@ sgl-eval run gsm8k \\
-      env: ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1"],
-        "--context-length 262144",
-        "--json-model-override-args '{\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":2.0,\"rope_theta\":6000000,\"partial_rotary_factor\":0.5,\"original_max_position_embeddin
@@ -140,13 +137,10 @@ sgl-eval run gsm8k \\
-      env: ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1"],
-        "--context-length 262144",
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx
@@ -42,7 +42,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-It is a hybrid-reasoning model with thinking enabled by default, and it supports structured tool calling. Native context length is 128K, extendable to 256K with YaRN.
+It is a hybrid-reasoning model with thinking enabled by default, and it supports structured tool calling. Native context length is 256K.
@@ -61,7 +61,7 @@ It is a hybrid-reasoning model with thinking enabled by default, and it supports
-- Native context is 128K. The recipes set `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` to acknowledge the longer context explicitly, then use `--context-length 262144` and YaRN w
+- Native context is 256K; SGLang reads it from the checkpoint's `max_position_embeddings`, so no `--context-length` flag is needed.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +0/-84; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +2/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34283 - Cookbook: add Ling-3.0-tiny

- 链接: https://github.com/sgl-project/sglang/pull/34283
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx`；关联提交 `77c90e7e5493`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+386/-0，可读 patch 396 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` added +191/-0 (191 lines); hunks: -0,0 +1,191；`docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx` added +28/-0 (28 lines); hunks: -0,0 +1,28；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` added +166/-0 (166 lines); hunks: -0,0 +1,166。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` added +191/-0 (191 lines); hunks: -0,0 +1,191
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx` added +28/-0 (28 lines); hunks: -0,0 +1,28
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` added +166/-0 (166 lines); hunks: -0,0 +1,166
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx
@@ -0,0 +1,191 @@
+export const config = {
+  modelName: "Ling-3.0-tiny",
+  supportedHardware: ["h20-3e", "h200", "h800", "h100", "b200", "gb300"],
+  groupHardware: false,
+  variants: [
+    { id: "default", label: "Ling-3.0-tiny" },
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx
@@ -0,0 +1,28 @@
+// Measured on lmsysorg/sglang:dev-Ling-3.0-tiny, 1× H200. TTFT/TPOT are P50
+// (median) from sglang.bench_serving (random ISL 8192 / OSL 1024, --flush-cache);
+// tokens_per_sec_per_gpu = output tok/s × (isl+osl)/osl. Accuracy from sgl-eval
+// full GSM8K (1319).
+export const benchmarks = [
+  {
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx
@@ -0,0 +1,166 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` added +191/-0; `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx` added +28/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` added +166/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx`, `docs/docs.json`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34363 - [Docs] Add Ling-3.0-flash INT4 and MXFP4 recipes

- 链接: https://github.com/sgl-project/sglang/pull/34363
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；关联提交 `1c06c160f99c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+117/-8，可读 patch 196 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +60/-0 (60 lines); hunks: -10,6 +10,8 @@ export const config = {; -23,6 +25,8 @@ export const config = {；`docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +51/-6 (57 lines); hunks: -1,12 +1,9; -40,6 +37,30 @@ export const benchmarks = [；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +6/-2 (8 lines); hunks: -1,6 +1,6; -48,6 +48,8 @@ It is a hybrid-reasoning model with thinking enabled by defaul...; symbols: cards，涉及 `cards`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +60/-0 (60 lines); hunks: -10,6 +10,8 @@ export const config = {; -23,6 +25,8 @@ export const config = {
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +51/-6 (57 lines); hunks: -1,12 +1,9; -40,6 +37,30 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +6/-2 (8 lines); hunks: -1,6 +1,6; -48,6 +48,8 @@ It is a hybrid-reasoning model with thinking enabled by defaul...; symbols: cards
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx
@@ -10,6 +10,8 @@ export const config = {
+    { id: "int4", label: "INT4" },
+    { id: "mxfp4", label: "MXFP4" },
@@ -23,6 +25,8 @@ export const config = {
+    "default|int4": "inclusionAI/Ling-3.0-flash-int4",
+    "default|mxfp4": "inclusionAI/Ling-3.0-flash-fp4",
@@ -58,6 +62,7 @@ export const config = {
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx
@@ -1,12 +1,9 @@
-// Accuracy harness (one harness for the whole GSM8K column, per
-// config.benchmarkCommands.accuracy): sgl-eval run gsm8k, full 1319 questions,
-// --num-threads 32. Every filled entry below also recorded 100% stop /
-// 0% truncated / 0% error.
-//
-// Speed numbers are not measured yet — entries carry accuracy only.
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +60/-0; `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +51/-6; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +6/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34395 - [Docs] Add Ling-3.0-tiny INT4 recipes

- 链接: https://github.com/sgl-project/sglang/pull/34395
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx`；关联提交 `d5d41d07edae`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+92/-8，可读 patch 163 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` modified +60/-1 (61 lines); hunks: -10,6 +10,7 @@ export const config = {; -21,6 +22,7 @@ export const config = {；`docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx` modified +27/-4 (31 lines); hunks: -1,7 +1,6; -25,4 +24,28 @@ export const benchmarks = [；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` modified +5/-3 (8 lines); hunks: -1,6 +1,6; -46,16 +46,18 @@ It is a thinking model with chain-of-thought enabled by defa...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` modified +60/-1 (61 lines); hunks: -10,6 +10,7 @@ export const config = {; -21,6 +22,7 @@ export const config = {
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx` modified +27/-4 (31 lines); hunks: -1,7 +1,6; -25,4 +24,28 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` modified +5/-3 (8 lines); hunks: -1,6 +1,6; -46,16 +46,18 @@ It is a thinking model with chain-of-thought enabled by defa...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx
@@ -10,6 +10,7 @@ export const config = {
+    { id: "int4", label: "INT4" },
@@ -21,6 +22,7 @@ export const config = {
+    "default|int4": "inclusionAI/Ling-3.0-tiny-int4",
@@ -51,13 +53,16 @@ export const config = {
+  --random-range-ratio 1 \\
-  --num-threads 32`,
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx
@@ -1,7 +1,6 @@
-// Measured on lmsysorg/sglang:dev-Ling-3.0-tiny, 1× H200. TTFT/TPOT are P50
-// (median) from sglang.bench_serving (random ISL 8192 / OSL 1024, --flush-cache);
-// tokens_per_sec_per_gpu = output tok/s × (isl+osl)/osl. Accuracy from sgl-eval
-// full GSM8K (1319).
+// TTFT/TPOT are P50. INT4 uses 80 exact ISL 8192 / OSL 1024 requests with
+// --flush-cache; BF16/FP8 retain their original published measurements.
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` modified +60/-1; `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx` modified +27/-4; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` modified +5/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35861 - docs: add DSPARK speculative decoding option to Ling-3.0-flash cookbook

- 链接: https://github.com/sgl-project/sglang/pull/35861
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；关联提交 `05c584c44fb0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+153/-62，可读 patch 586 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +108/-40 (148 lines); hunks: -4,9 +4,7 @@ export const config = {; -18,9 +16,7 @@ export const config = {；`docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +37/-19 (56 lines); hunks: -12,14 +12,14 @@ export const benchmarks = [; -28,17 +28,17 @@ export const benchmarks = [；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +4/-2 (6 lines); hunks: -20,7 +20,7 @@ For how to launch the image, see [Install → Method 3: Using Do...; -50,6 +50,7 @@ It is a hybrid-reasoning model with thinking enabled by defaul...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +108/-40 (148 lines); hunks: -4,9 +4,7 @@ export const config = {; -18,9 +16,7 @@ export const config = {
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +37/-19 (56 lines); hunks: -12,14 +12,14 @@ export const benchmarks = [; -28,17 +28,17 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +4/-2 (6 lines); hunks: -20,7 +20,7 @@ For how to launch the image, see [Install → Method 3: Using Do...; -50,6 +50,7 @@ It is a hybrid-reasoning model with thinking enabled by defaul...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx
@@ -4,9 +4,7 @@ export const config = {
-  variants: [
-    { id: "default", label: "Ling-3.0-flash" },
-  ],
+  variants: [{ id: "default", label: "Ling-3.0-flash" }],
@@ -18,9 +16,7 @@ export const config = {
-  nodesOptions: [
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx
@@ -12,14 +12,14 @@ export const benchmarks = [
-    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "low-latency", nodes: "single" },
+    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "low-latency", spec: "nextn", nodes: "single" },
-    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "high-throughput", nodes: "single" },
+    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "high-throughput", spec: "off", nodes: "single" },
@@ -28,17 +28,17 @@ export const benchmarks = [
-    match: { hw: "h200", variant: "default", quant: "fp8", strategy: "low-latency", nodes: "single" },
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx
@@ -20,7 +20,7 @@ For how to launch the image, see [Install → Method 3: Using Docker](../../../d
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +108/-40; `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +37/-19; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +4/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/_playground.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36204 - docs: mark Ling-3.0-flash DSPARK verified for all four quantizations on H200

- 链接: https://github.com/sgl-project/sglang/pull/36204
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；关联提交 `6e2f87d58941`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+56/-2，可读 patch 94 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +31/-1 (32 lines); hunks: -187,6 +187,9 @@ sgl-eval run gsm8k \\; -342,8 +345,35 @@ sgl-eval run gsm8k \\；`docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +24/-0 (24 lines); hunks: -16,6 +16,12 @@ export const benchmarks = [; -37,6 +43,24 @@ export const benchmarks = [；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +1/-1 (2 lines); hunks: -66,7 +66,7 @@ It is a hybrid-reasoning model with thinking enabled by defaul...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +31/-1 (32 lines); hunks: -187,6 +187,9 @@ sgl-eval run gsm8k \\; -342,8 +345,35 @@ sgl-eval run gsm8k \\
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +24/-0 (24 lines); hunks: -16,6 +16,12 @@ export const benchmarks = [; -37,6 +43,24 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +1/-1 (2 lines); hunks: -66,7 +66,7 @@ It is a hybrid-reasoning model with thinking enabled by defaul...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx
@@ -187,6 +187,9 @@ sgl-eval run gsm8k \\
+    // hw|quant pairs with a measured full-GSM8K DSPARK run; see the mdx
+    // DSPARK tip for scores and stop rates.
+    const DSPARK_VERIFIED = new Set(["b200|bf16", "h200|bf16", "h200|fp8"]);
@@ -342,8 +345,35 @@ sgl-eval run gsm8k \\
-        dsparkTwin(c, c.match.hw === "b200" && c.match.quant === "bf16"),
+        dsparkTwin(c, DSPARK_VERIFIED.has(`${c.match.hw}|${c.match.quant}`)),
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx
@@ -16,6 +16,12 @@ export const benchmarks = [
+  {
+    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "low-latency", spec: "dspark", nodes: "single" },
+    sglang_version: "PR #33561 @ 76a3e673",
+    accuracy: { gsm8k_pct: 96.36 },
+    notes: "Full GSM8K stop rate 99.62%; accept length ~4.5-5.1.",
+  },
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx
@@ -66,7 +66,7 @@ It is a hybrid-reasoning model with thinking enabled by default, and it supports
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +31/-1; `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +24/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #33561 - [Model] Support Ling-3.0-flash (BailingMoeV3)

- 链接: https://github.com/sgl-project/sglang/pull/33561
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/ling3_detector.py`, `python/sglang/srt/models/bailing_moe_v3.py`；关联提交 `20621aa14bda`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 76 个文件，+5188/-319，可读 patch 7367 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_v3.py` added +1982/-0 (1982 lines); hunks: -0,0 +1,1982; symbols: DsV3MLA, __init__, forward, _forward_gated，涉及 `DsV3MLA, __init__, forward`；`python/sglang/srt/function_call/ling3_detector.py` added +28/-0 (28 lines); hunks: -0,0 +1,28; symbols: Ling3Detector, __init__，涉及 `Ling3Detector, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_v3.py` added +1982/-0 (1982 lines); hunks: -0,0 +1,1982; symbols: DsV3MLA, __init__, forward, _forward_gated
  - `python/sglang/srt/function_call/ling3_detector.py` added +28/-0 (28 lines); hunks: -0,0 +1,28; symbols: Ling3Detector, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_v3.py
@@ -0,0 +1,1982 @@
+# Copyright 2023 Antgroup and The HuggingFace Inc. team. All rights reserved.
+from __future__ import annotations
+import copy
+import logging
+from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union
+import torch
diff -- python/sglang/srt/function_call/ling3_detector.py
@@ -0,0 +1,28 @@
+import re
+from sglang.srt.function_call.glm4_moe_detector import Glm4MoeDetector
+class Ling3Detector(Glm4MoeDetector):
+    """
+    Detector for Ling3 tool calls.
+    Ling3 uses the GLM-4.5 XML format, but model outputs may either put a newline
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_v3.py` added +1982/-0; `python/sglang/srt/function_call/ling3_detector.py` added +28/-0
- 验证与风险: diff 自带测试面 `test/registered/attention/test_kda_kernels.py`, `test/registered/attention/test_kda_prefill_flashkda.py`, `test/registered/kernels/test_fused_kda_conv_recurrent_verify.py`, `test/registered/unit/configs/test_model_config_shapes.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36364 - docs(cookbook): add GB10 (DGX Spark) MXFP4 cells for Ling-3.0-flash

- 链接: https://github.com/sgl-project/sglang/pull/36364
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；关联提交 `11de5e228187`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+57/-1，可读 patch 93 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +29/-1 (30 lines); hunks: -1,7 +1,7; -46,6 +46,7 @@ export const config = {；`docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +28/-0 (28 lines); hunks: -165,6 +165,34 @@ export const benchmarks = [。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +29/-1 (30 lines); hunks: -1,7 +1,7; -46,6 +46,7 @@ export const config = {
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +28/-0 (28 lines); hunks: -165,6 +165,34 @@ export const benchmarks = [
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx
@@ -1,7 +1,7 @@
-  supportedHardware: ["h20-3e", "h200", "h800", "h100", "b200", "gb300"],
+  supportedHardware: ["h20-3e", "h200", "h800", "h100", "b200", "gb300", "dgx-spark"],
@@ -46,6 +46,7 @@ export const config = {
+    "dgx-spark": "lmsysorg/sglang:dev-Ling-3.0-flash",
@@ -374,6 +375,19 @@ sgl-eval run gsm8k \\
+    {
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx
@@ -165,6 +165,34 @@ export const benchmarks = [
+  // ====================================================================
+  // GB10 + MXFP4 (TP1, DGX Spark sm121)
+  // ====================================================================
+  {
+    match: { hw: "dgx-spark", variant: "default", quant: "mxfp4", strategy: "low-latency", spec: "dspark", nodes: "single" },
+    sglang_version: "PR #33561 @ 2f85329efe",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx` modified +29/-1; `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx` modified +28/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36584 - Fix BailingMoeV3 reading enable_dp_lm_head off live topology instead of config

- 链接: https://github.com/sgl-project/sglang/pull/36584
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_v3.py`；关联提交 `15688fea7d8b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-2，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_v3.py` modified +1/-1 (2 lines); hunks: -1333,7 +1333,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_v3.py` modified +1/-1 (2 lines); hunks: -1333,7 +1333,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_v3.py
@@ -1333,7 +1333,7 @@ def __init__(
-                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
+                    use_attn_tp_group=get_parallel().config.enable_dp_lm_head,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_v3.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/registered/unit/models/test_shared_experts_fusion_gates.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38434 - Add Ling-3.0-flash-VL cookbook

- 链接: https://github.com/sgl-project/sglang/pull/38434
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx`；关联提交 `482e9f257bb9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+628/-3，可读 patch 669 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` added +256/-0 (256 lines); hunks: -0,0 +1,256；`docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` added +55/-0 (55 lines); hunks: -0,0 +1,55；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` added +310/-0 (310 lines); hunks: -0,0 +1,310；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` added +256/-0 (256 lines); hunks: -0,0 +1,256
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` added +55/-0 (55 lines); hunks: -0,0 +1,55
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` added +310/-0 (310 lines); hunks: -0,0 +1,310
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx
@@ -0,0 +1,256 @@
+export const config = {
+  modelName: "Ling-3.0-flash-VL",
+  supportedHardware: ["gb300", "b300", "b200", "h200", "h100"],
+  groupHardware: false,
+  variants: [{ id: "default", label: "Ling-3.0-flash-VL" }],
+  quantizations: [
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx
@@ -0,0 +1,55 @@
+// Ling-3.0-flash-VL per-cell benchmark numbers, keyed by the same `match` tuple as
+// ling-3.0-flash-vl.jsx cells. See _deployment.jsx for the speed/accuracy schema.
+//
+// Speed: bench_serving --flush-cache --random-range-ratio 1, temperature 0. Speed cards
+// use the `random` dataset (text-only, isl 8192 / osl 1024) across LL (conc 1/16) and HT
+// (conc 1024/4096); per-cell notes carry the separate `image` workload (one random 720p
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx
@@ -0,0 +1,310 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` added +256/-0; `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` added +55/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` added +310/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx` modified +0/-1; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash.mdx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-tiny.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38539 - Point Ling-3.0-flash-VL cookbook install section at the model image

- 链接: https://github.com/sgl-project/sglang/pull/38539
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`；关联提交 `afe90a8bc908`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+11/-2，可读 patch 26 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +11/-2 (13 lines); hunks: -22,14 +22,23 @@ pip install uv。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +11/-2 (13 lines); hunks: -22,14 +22,23 @@ pip install uv
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx
@@ -22,14 +22,23 @@ pip install uv
-Then run the **Python** output of the command panel below in that environment.
+Then run the **Python** output of the command panel below in that environment. Ling-3.0-flash-VL support requires sglang with sgl-project/sglang#38526 (or newer); until it merges,
+'''bash Command
+pip install --upgrade pip
+pip install uv
+uv pip install "sglang @ git+https://github.com/sgl-project/sglang.git@refs/pull/38526/head#subdirectory=python"
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +11/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38527 - Add INT4 and FP4 lanes to the Ling-3.0-flash-VL cookbook

- 链接: https://github.com/sgl-project/sglang/pull/38527
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx`；关联提交 `9a2f17f41d18`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+250/-28，可读 patch 436 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` modified +188/-23 (211 lines); hunks: -1,26 +1,29; -44,6 +47,7 @@ export const config = {；`docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` modified +55/-3 (58 lines); hunks: -28,8 +28,8 @@ export const benchmarks = [; -50,6 +50,58 @@ export const benchmarks = [；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +7/-2 (9 lines); hunks: -49,7 +49,7 @@ For how to launch the image, see [Install → Method 3: Using Do...; -74,6 +74,9 @@ It is a thinking model: the chat template turns chain-of-thoug...; symbols: and，涉及 `and`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` modified +188/-23 (211 lines); hunks: -1,26 +1,29; -44,6 +47,7 @@ export const config = {
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` modified +55/-3 (58 lines); hunks: -28,8 +28,8 @@ export const benchmarks = [; -50,6 +50,58 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +7/-2 (9 lines); hunks: -49,7 +49,7 @@ For how to launch the image, see [Install → Method 3: Using Do...; -74,6 +74,9 @@ It is a thinking model: the chat template turns chain-of-thoug...; symbols: and
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx
@@ -1,26 +1,29 @@
-  supportedHardware: ["gb300", "b300", "b200", "h200", "h100"],
+  supportedHardware: ["gb300", "b300", "b200", "h200", "h100", "dgx-spark"],
+    { id: "int4", label: "INT4 (GPTQ)" },
+    { id: "fp4", label: "FP4 (MXFP4)" },
+    "default|int4": "inclusionAI/Ling-3.0-flash-VL-int4",
+    "default|fp4": "inclusionAI/Ling-3.0-flash-VL-fp4",
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx
@@ -28,8 +28,8 @@ export const benchmarks = [
-    accuracy: { mmmu_pro_pct: 76.01, gsm8k_pct: 97.19 },
-    notes: "4×GB300, TP=4. Measured with online dynamic FP8 (--quantization fp8 on the BF16 checkpoint), the same serving path the FP8 variant uses. Accuracy vs BF16 on the same b
+    accuracy: { mmmu_pro_pct: 77.34, gsm8k_pct: 97.19 },
+    notes: "GB300 TP=1, official FP8 checkpoint. MMMU-Pro 77.34% (stop 99.77%, truncated 0.23%, error 0) measured at TP=4 --ep 4 on 4×GB300; TP=1 serving smoke also verified on on
@@ -50,6 +50,58 @@ export const benchmarks = [
-  { match: { hw: "h200", variant: "default", quant: "fp8", strategy: "balanced", nodes: "single" } },
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx
@@ -49,7 +49,7 @@ For how to launch the image, see [Install → Method 3: Using Docker](../../../d
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` modified +188/-23; `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` modified +55/-3; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +7/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38526 - Add Ling-3.0-flash-VL model support

- 链接: https://github.com/sgl-project/sglang/pull/38526
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py`, `python/sglang/srt/models/bailing_mm_v3.py`, `python/sglang/srt/models/bailing_moe_v3.py`；关联提交 `f0bf652534c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 37 个文件，+3332/-123，可读 patch 4428 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_mm_v3.py` added +325/-0 (325 lines); hunks: -0,0 +1,325; symbols: BailingMoeV3VLForConditionalGeneration, shared_experts_fusion_disable_reason, __init__, get_input_embeddings，涉及 `BailingMoeV3VLForConditionalGeneration, shared_experts_fusion_disable_reason, __init__`；`python/sglang/srt/models/bailing_moe_v3.py` modified +160/-29 (189 lines); hunks: -18,6 +18,7; -50,6 +51,10; symbols: _get_awq_dequantize, __init__, forward, _get_bailing_num_shared_experts，涉及 `_get_awq_dequantize, __init__, forward`；`python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: _bailing_moe_v3_overrides，涉及 `_bailing_moe_v3_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_mm_v3.py` added +325/-0 (325 lines); hunks: -0,0 +1,325; symbols: BailingMoeV3VLForConditionalGeneration, shared_experts_fusion_disable_reason, __init__, get_input_embeddings
  - `python/sglang/srt/models/bailing_moe_v3.py` modified +160/-29 (189 lines); hunks: -18,6 +18,7; -50,6 +51,10; symbols: _get_awq_dequantize, __init__, forward, _get_bailing_num_shared_experts
  - `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: _bailing_moe_v3_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_mm_v3.py
@@ -0,0 +1,325 @@
+# Copyright 2023 Antgroup and The HuggingFace Inc. team. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/models/bailing_moe_v3.py
@@ -18,6 +18,7 @@
+from sglang.srt.configs.bailing_hybrid import is_bailing_multi_gate_enabled
@@ -50,6 +51,10 @@
+from sglang.srt.layers.multi_gate import (
+    create_multi_gate_mm_indices,
+    multi_gate_triton_kernel,
+)
diff -- python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py
@@ -0,0 +1,48 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_mm_v3.py` added +325/-0; `python/sglang/srt/models/bailing_moe_v3.py` modified +160/-29; `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` added +48/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/eplb/test_waterfill_eplb.py`, `test/registered/unit/layers/test_bailing_mrope_shape.py`, `test/registered/unit/managers/test_bailing_modality_metadata.py`, `test/registered/unit/models/test_bailing_vl_loader.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39419 - Verify the Ling-3.0-flash-VL FP4 lane on H200 and disable shared-expert fusion in quant recipes

- 链接: https://github.com/sgl-project/sglang/pull/39419
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx`；关联提交 `4dbba37965aa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+24/-2，可读 patch 47 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` modified +16/-0 (16 lines); hunks: -385,6 +385,22 @@ sgl-eval run gsm8k \\；`docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` modified +6/-0 (6 lines); hunks: -80,6 +80,12 @@ export const benchmarks = [；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +2/-2 (4 lines); hunks: -95,8 +95,8 @@ It is a thinking model: the chat template turns chain-of-thoug...; symbols: and，涉及 `and`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` modified +16/-0 (16 lines); hunks: -385,6 +385,22 @@ sgl-eval run gsm8k \\
  - `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` modified +6/-0 (6 lines); hunks: -80,6 +80,12 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +2/-2 (4 lines); hunks: -95,8 +95,8 @@ It is a thinking model: the chat template turns chain-of-thoug...; symbols: and
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx
@@ -385,6 +385,22 @@ sgl-eval run gsm8k \\
+    {
+      match: { hw: "h200", variant: "default", quant: "fp4", strategy: "balanced", nodes: "single" },
+      verified: true,
+      env: ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1"],
+      flags: [
+        "--trust-remote-code",
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx
@@ -80,6 +80,12 @@ export const benchmarks = [
+  {
+    match: { hw: "h200", variant: "default", quant: "fp4", strategy: "balanced", nodes: "single" },
+    sglang_version: "dev @ bf254483a1",
+    accuracy: { mmmu_pro_pct: 76.24, gsm8k_pct: 96.66 },
+    notes: "1×H200 (141 GB), TP=1, flashinfer_mxfp4 MoE backend (SM90 CUTLASS W4A16), auto-selected — verified without an explicit --moe-runner-backend flag (healthy in 330 s). Se
+  },
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx
@@ -95,8 +95,8 @@ It is a thinking model: the chat template turns chain-of-thought on by default a
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx` modified +16/-0; `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx` modified +6/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +2/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.0-flash-vl.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44301 - [Doc] cookbook: add Ling-3.1-flash

- 链接: https://github.com/sgl-project/sglang/pull/44301
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx`；关联提交 `ed40c7fc66e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+624/-2，可读 patch 650 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: hardware，涉及 `hardware`；`docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx` added +24/-0 (24 lines); hunks: -0,0 +1,24；`docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` added +364/-0 (364 lines); hunks: -0,0 +1,364; symbols: get_weather，涉及 `get_weather`；`docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: hardware
  - `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx` added +24/-0 (24 lines); hunks: -0,0 +1,24
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` added +364/-0 (364 lines); hunks: -0,0 +1,364; symbols: get_weather
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx
@@ -0,0 +1,234 @@
+export const config = {
+  modelName: "Ling-3.1-flash",
+  supportedHardware: ["h20-3e", "h200", "h800", "h100", "b200", "gb300"],
+  groupHardware: false,
+  variants: [{ id: "default", label: "Ling-3.1-flash" }],
+  quantizations: [{ id: "fp8", label: "FP8" }],
diff -- docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx
@@ -0,0 +1,24 @@
+export const benchmarks = [
+  {
+    match: { hw: "h200", variant: "default", quant: "fp8", strategy: "low-latency", nodes: "single" },
+    sglang_version: "dev-ling-3.1-flash",
+    speed: [
+      { workload: { dataset: "random", isl: 2048, osl: 512, max_concurrency: 1 },
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx
@@ -0,0 +1,364 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx` added +234/-0; `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx` added +24/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` added +364/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44307 - [Doc] cookbook: GB300 full-set accuracy and tool follow-up output for Ling-3.1-flash

- 链接: https://github.com/sgl-project/sglang/pull/44307
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx`；关联提交 `97857f9f96d5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+249/-40，可读 patch 434 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx` modified +161/-8 (169 lines); hunks: -1,10 +1,10; -17,7 +17,7 @@ export const config = {；`docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx` modified +32/-8 (40 lines); hunks: -4,21 +4,45 @@ export const benchmarks = [；`docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` modified +56/-24 (80 lines); hunks: -22,11 +22,23 @@ Select **Docker** in the command panel to launch the matchin...; -60,6 +72,8 @@ The model has about 560B total parameters (512 routed experts...; symbols: nodes，涉及 `nodes`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx` modified +161/-8 (169 lines); hunks: -1,10 +1,10; -17,7 +17,7 @@ export const config = {
  - `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx` modified +32/-8 (40 lines); hunks: -4,21 +4,45 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` modified +56/-24 (80 lines); hunks: -22,11 +22,23 @@ Select **Docker** in the command panel to launch the matchin...; -60,6 +72,8 @@ The model has about 560B total parameters (512 routed experts...; symbols: nodes
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx
@@ -1,10 +1,10 @@
-  supportedHardware: ["h20-3e", "h200", "h800", "h100", "b200", "gb300"],
+  supportedHardware: ["h20-3e", "h200", "h800", "h100", "b200", "gb300", "mi300x", "mi325x", "mi350x", "mi355x"],
-  strategies: [{ id: "low-latency", label: "Low-Latency" }],
+  strategies: [{ id: "low-latency", label: "Low-Latency" }, { id: "high-throughput", label: "High-Throughput" }],
@@ -17,7 +17,7 @@ export const config = {
-  dockerImages: { "h20-3e": "lmsysorg/sglang:dev-ling-3.1-flash", h200: "lmsysorg/sglang:dev-ling-3.1-flash", h800: "lmsysorg/sglang:dev-ling-3.1-flash", h100: "lmsysorg/sglang:de
diff -- docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx
@@ -4,21 +4,45 @@ export const benchmarks = [
-        ttft_ms: 217.91, tpot_ms: 3.63, tokens_per_sec_per_gpu: 156.7 },
-      { workload: { dataset: "random", isl: 4096, osl: 512, max_concurrency: 32 },
-        ttft_ms: 680.80, tpot_ms: 19.06, tokens_per_sec_per_gpu: 1640.8 },
+        ttft_ms: 228.0, tpot_ms: 3.35, tokens_per_sec_per_gpu: 168.3 },
-    accuracy: { gsm8k_pct: 96.89, stop_rate_pct: 99.85 },
-    notes: "NEXTN. Matched standard-decoding control: GSM8K 96.97%, stop rate 99.77%. bs=1 output 250.7 tok/s, acceptance length 2.61 (random) / 2.13 (real text).",
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx
@@ -22,11 +22,23 @@ Select **Docker** in the command panel to launch the matching image. The **Pytho
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx` modified +161/-8; `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx` modified +32/-8; `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` modified +56/-24
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/inclusionAI/ling-3.1-flash.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.1-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #52598 - [Doc] cookbook: Add Ling-3.2-air

- 链接: https://github.com/sgl-project/sglang/pull/52598
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.2-air.jsx`, `python/sglang/cli/_commands/inclusionAI--Ling-3.2-air.json`；关联提交 `563813c0d602`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+698/-2，可读 patch 725 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.2-air.jsx` added +199/-0 (199 lines); hunks: -0,0 +1,199；`docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx` added +62/-0 (62 lines); hunks: -0,0 +1,62；`docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` added +426/-0 (426 lines); hunks: -0,0 +1,426；`python/sglang/cli/_commands/inclusionAI--Ling-3.2-air.json` added +9/-0 (9 lines); hunks: -0,0 +1,9。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.2-air.jsx` added +199/-0 (199 lines); hunks: -0,0 +1,199
  - `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx` added +62/-0 (62 lines); hunks: -0,0 +1,62
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` added +426/-0 (426 lines); hunks: -0,0 +1,426
  - `python/sglang/cli/_commands/inclusionAI--Ling-3.2-air.json` added +9/-0 (9 lines); hunks: -0,0 +1,9
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.2-air.jsx
@@ -0,0 +1,199 @@
+export const config = {
+  modelName: "Ling-3.2-air",
+  supportedHardware: ["b200", "gb300", "b300", "h200", "h20-3e", "h100", "h800"],
+  // One measured or model-card layout per GPU; other TP sizes are Playground overrides.
+  matchDims: [],
+  overlayDims: [
diff -- docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx
@@ -0,0 +1,62 @@
+export const benchmarks = [
+  {
+    match: { hw: "b200", mtp: "nextn" },
+    sglang_version: "14290c76749e7c878cb95e01a8479ad407009979",
+    latencyPercentile: "Mean",
+    notes: "2× B200, TP2, MTP (NEXTN: 3 steps, top-k 1, 4 draft tokens), native 256K-token RoPE configuration. Random prompts with fixed lengths, --flush-cache, 32 requests at con
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx
@@ -0,0 +1,426 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.2-air.jsx` added +199/-0; `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx` added +62/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` added +426/-0; `docs/cookbook/autoregressive/InclusionAI/Ling-3.1-flash.mdx` modified +0/-1
  - runtime: `python/sglang/cli/_commands/inclusionAI--Ling-3.2-air.json` added +9/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/inclusionAI--Ling-3.2-air.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53082 - [Doc] cookbook: Update Ling-3.2-air MTP benchmarks

- 链接: https://github.com/sgl-project/sglang/pull/53082
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx`；关联提交 `b87ff3fe0ca2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+16/-30，可读 patch 93 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx` modified +6/-21 (27 lines); hunks: -1,19 +1,4; -31,18 +16,18 @@ export const benchmarks = [；`docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` modified +10/-9 (19 lines); hunks: -23,7 +23,7 @@ Select **Docker** in the command panel to launch the image on...; -119,9 +119,10 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx` modified +6/-21 (27 lines); hunks: -1,19 +1,4; -31,18 +16,18 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` modified +10/-9 (19 lines); hunks: -23,7 +23,7 @@ Select **Docker** in the command panel to launch the image on...; -119,9 +119,10 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx
@@ -1,19 +1,4 @@
-  {
-    match: { hw: "b200", mtp: "nextn" },
-    sglang_version: "14290c76749e7c878cb95e01a8479ad407009979",
-    latencyPercentile: "Mean",
-    notes: "2× B200, TP2, MTP (NEXTN: 3 steps, top-k 1, 4 draft tokens), native 256K-token RoPE configuration. Random prompts with fixed lengths, --flush-cache, 32 requests at con
-    speed: [
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx
@@ -23,7 +23,7 @@ Select **Docker** in the command panel to launch the image on the host. The **Py
-- **Spec Decode → MTP (NEXTN)** — speculative decoding with the MTP layer built into the checkpoint, on the same layout. On the measured GPUs it is slower than standard decoding;
+- **Spec Decode → MTP (NEXTN)** — speculative decoding with the MTP layer built into the checkpoint, on the same layout. On GB300 it raised output throughput over standard decodin
@@ -119,9 +119,10 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- Measured accept length was 2.81 on B200 TP2 and 2.79 on GB300 TP4 over full GSM8K, and 2.49 on GB300 TP4 over ShareGPT prompts (tokens per verify step, including the target's bo
+- On Blackwell GPUs, SGLang runs the MTP draft on the `trtllm_mla` attention backend with `--page-size 64` unless either is set, so every draft forward runs in a CUDA graph.
+- Measured accept length on GB300 TP4 was 2.86 over full GSM8K and 2.48 over ShareGPT prompts (tokens per verify step, including the target's bonus token). Full GSM8K accuracy wit
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx` modified +6/-21; `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx` modified +10/-9
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/inclusionAI/ling-3.2-air-benchmarks.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-air.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48390 - [Feat] bailing: add TP-only FP8 and native Ling3 serving support

- 链接: https://github.com/sgl-project/sglang/pull/48390
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_v3.py`；关联提交 `7df0542f727e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+858/-13，可读 patch 1103 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_v3.py` modified +853/-13 (866 lines); hunks: -3,6 +3,7; -16,10 +17,13; symbols: is_pp_missing_parameter, BailingMLP, requires_standalone_fp8_tail, standalone_fp8_tail_route，涉及 `is_pp_missing_parameter, BailingMLP, requires_standalone_fp8_tail`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_v3.py` modified +853/-13 (866 lines); hunks: -3,6 +3,7; -16,10 +17,13; symbols: is_pp_missing_parameter, BailingMLP, requires_standalone_fp8_tail, standalone_fp8_tail_route
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_v3.py
@@ -3,6 +3,7 @@
+from functools import partial
@@ -16,10 +17,13 @@
+    block_quant_fp8,
+from sglang.srt.configs.shared_experts import SharedExpertsConfig
+from sglang.srt.distributed.utils import get_group_rank_size
@@ -44,6 +48,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_v3.py` modified +853/-13
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_v3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56003 - [Doc] cookbook: Add Ling-3.2-flash

- 状态/时间:merged / 2026-12-07T14:22:58Z

Ling-3.2-flash cookbook 为采用 KDA/MLA 混合注意力的视觉语言模型补充了部署配方。部署面板支持同一 checkpoint 自带的 NEXTN（3 步、top-k 为 1、4 个 draft token）和外置 DSpark draft。这两个选项在实测配置上都把静态显存比例从 0.85 调到 0.8。CLI JSON 导出了 10 种硬件的默认命令，均关闭推测解码，只有 H200 TP8 与 GB300 TP4 标为验证通过。benchmark 数据则按硬件和解码模式共同索引。[部署选项](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/docs/src/snippets/configs/inclusionAI/ling-3.2-flash.jsx#L16-L44) · [CLI 导出](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/cli/_commands/inclusionAI--Ling-3.2-flash.json)。

```text
--speculative-draft-model-path inclusionAI/Ling-3.2-flash-dspark
```

上游实测使用当时仍开放的模型支持与模板改动的源码构建，并显式指定 Triton MoE、关闭 A2A、上下文 131072。发布镜像只做了导入检查。H200 上两次 NEXTN 的全量 GSM8K 各有 1,319 道题，第一次有 2 个请求触及长度上限，第二次全部正常结束；卡片的 100% 正常停止率取自第二次。复现时需要同时记录精度和结束原因，并在相同负载、并发下比较吞吐。cookbook 还记录了 video 使用服务器本地文件路径的条件，以及 HiCache 恢复后与冷前缀生成结果之间的差异。审阅范围包括模型页面、部署与基准配置、CLI 导出和导航改动。[基准输入与记录](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/docs/src/snippets/configs/inclusionAI/ling-3.2-flash-benchmarks.jsx) · [完整审阅的 diff，共 1,163 行、8 个文件、+1,093/−2](https://github.com/sgl-project/sglang/pull/56003/files) · [上游验证与源码版本](https://github.com/sgl-project/sglang/pull/56003)。

### PR #56021 - [Fix] function_call: Preserve text around streamed Ling3 tool calls

- 链接: https://github.com/sgl-project/sglang/pull/56021
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/ling3_detector.py`；关联提交 `d89ff3ccd009`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+209/-0，可读 patch 238 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/ling3_detector.py` modified +52/-0 (52 lines); hunks: -1,5 +1,7; -23,8 +25,58 @@ class Ling3Detector(Glm4MoeDetector):; symbols: Ling3Detector, __init__, parse_streaming_increment, finish，涉及 `Ling3Detector, __init__, parse_streaming_increment`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/ling3_detector.py` modified +52/-0 (52 lines); hunks: -1,5 +1,7; -23,8 +25,58 @@ class Ling3Detector(Glm4MoeDetector):; symbols: Ling3Detector, __init__, parse_streaming_increment, finish
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/ling3_detector.py
@@ -1,5 +1,7 @@
+from sglang.srt.entrypoints.openai.protocol import Tool
+from sglang.srt.function_call.core_types import StreamingParseResult
@@ -23,8 +25,58 @@ class Ling3Detector(Glm4MoeDetector):
+        self._pending_whitespace = ""
+        self._after_tool_call = False
+    def parse_streaming_increment(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/ling3_detector.py` modified +52/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/ling3_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52593 - [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark

- 链接: https://github.com/sgl-project/sglang/pull/52593
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py`, `python/sglang/srt/models/bailing_mm_v3.py`, `python/sglang/srt/models/bailing_moe_v3.py`；关联提交 `3051a62e879b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 70 个文件，+5174/-276，可读 patch 7360 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_v3.py` modified +164/-15 (179 lines); hunks: -28,6 +28,7; -42,6 +43,7; symbols: _get_awq_dequantize, resolve_bailing_mla_rope, isolate_bailing_video_rope, DsV3MLA，涉及 `_get_awq_dequantize, resolve_bailing_mla_rope, isolate_bailing_video_rope`；`python/sglang/srt/models/bailing_mm_v3.py` modified +46/-0 (46 lines); hunks: -59,6 +59,13; -135,6 +142,45 @@ def __init__(; symbols: BailingMoeV3VLForConditionalGeneration, lm_head, set_dspark_layers_to_capture, shared_experts_fusion_disable_reason，涉及 `BailingMoeV3VLForConditionalGeneration, lm_head, set_dspark_layers_to_capture`；`python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` modified +29/-0 (29 lines); hunks: -6,12 +6,20; -42,3 +50,24 @@ def _bailing_moe_v3_overrides(server_args: Any, hf_config: An...; symbols: _bailing_moe_v3_overrides, _bailing_moe_v3_vl_nextn_overrides，涉及 `_bailing_moe_v3_overrides, _bailing_moe_v3_vl_nextn_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_v3.py` modified +164/-15 (179 lines); hunks: -28,6 +28,7; -42,6 +43,7; symbols: _get_awq_dequantize, resolve_bailing_mla_rope, isolate_bailing_video_rope, DsV3MLA
  - `python/sglang/srt/models/bailing_mm_v3.py` modified +46/-0 (46 lines); hunks: -59,6 +59,13; -135,6 +142,45 @@ def __init__(; symbols: BailingMoeV3VLForConditionalGeneration, lm_head, set_dspark_layers_to_capture, shared_experts_fusion_disable_reason
  - `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` modified +29/-0 (29 lines); hunks: -6,12 +6,20; -42,3 +50,24 @@ def _bailing_moe_v3_overrides(server_args: Any, hf_config: An...; symbols: _bailing_moe_v3_overrides, _bailing_moe_v3_vl_nextn_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_v3.py
@@ -28,6 +28,7 @@
+from sglang.srt.layers.dcp.planner import prepare_decode_context_parallel_metadata
@@ -42,6 +43,7 @@
+    ReplicatedLinear,
@@ -81,6 +83,7 @@
+from sglang.srt.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
@@ -89,6 +92,7 @@
diff -- python/sglang/srt/models/bailing_mm_v3.py
@@ -59,6 +59,13 @@
+    @property
+    def lm_head(self):
+        return self.model.lm_head
+    def set_dspark_layers_to_capture(self, layer_ids: List[int]) -> None:
+        self.model.set_dspark_layers_to_capture(layer_ids)
@@ -135,6 +142,45 @@ def __init__(
diff -- python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py
@@ -6,12 +6,20 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_v3.py` modified +164/-15; `python/sglang/srt/models/bailing_mm_v3.py` modified +46/-0; `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py` modified +29/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_v3.py`, `python/sglang/srt/models/bailing_mm_v3.py`, `python/sglang/srt/arg_groups/model_overrides/bailing_moe_v3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56778 - [Doc] [Intel] cookbook: Add Intel Arc B-Series (BMG) configs for Ornith-1.0/1.5, Laguna-XS-2.1, and Ling-3.0-Tiny

- 链接: https://github.com/sgl-project/sglang/pull/56778
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx`；关联提交 `85f125655b15`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+126/-10，可读补丁 212 行。

- `docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx` modified +2/-2 (4 lines); hunks: -88,7 +88,7 @@ sgl-eval run gsm8k \\; -99,7 +99,7 @@ sgl-eval run gsm8k \\

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.0-tiny.jsx
@@ -88,7 +88,7 @@ sgl-eval run gsm8k \\
-      verified: false,
+      verified: true,
@@ -99,7 +99,7 @@ sgl-eval run gsm8k \\
-      verified: false,
+      verified: true,
```

### PR #57831 - [Fix] function_call: Preserve text around non-streaming Ling3 tool calls

- 链接: https://github.com/sgl-project/sglang/pull/57831
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/ling3_detector.py`；关联提交 `da20af49d21d`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+62/-0，可读补丁 76 行。

- `python/sglang/srt/function_call/ling3_detector.py` modified +20/-0 (20 lines); hunks: -33,6 +33,26 @@ def __init__(self):; symbols: __init__, detect_and_parse, parse_streaming_increment

```diff
diff -- python/sglang/srt/function_call/ling3_detector.py
@@ -33,6 +33,26 @@ def __init__(self):
+    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
+        result = super().detect_and_parse(text, tools)
+        # Leave prose-only input and the parent's parse-error fallback alone.
+        if result.normal_text == text:
+            return result
+        # Use the same call boundaries as the parent (including an unfinished
```

### PR #61157 - [Doc] cookbook: Update Ling-3.2-flash image tag to v1.0.1

- 链接: https://github.com/sgl-project/sglang/pull/61157
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.2-flash.jsx`；关联提交 `42da372894a3`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+11/-11，可读补丁 48 行。

- `docs/src/snippets/configs/inclusionAI/ling-3.2-flash.jsx` modified +6/-6 (12 lines); hunks: -45,12 +45,12 @@ export const config = {
- `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx` modified +5/-5 (10 lines); hunks: -14,15 +14,15 @@ capabilities: [vlm, mllm, video-understanding, moe, reasonin...; -61,7 +61,7 @@ import { Playground } from "/src/snippets/_playground.jsx";

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.2-flash.jsx
@@ -45,12 +45,12 @@ export const config = {
-    h200: "lmsysorg/sglang:ling-3.2-flash",
-    gb300: "lmsysorg/sglang:ling-3.2-flash",
-    b200: "lmsysorg/sglang:ling-3.2-flash",
-    "h20-3e": "lmsysorg/sglang:ling-3.2-flash",
-    h100: "lmsysorg/sglang:ling-3.2-flash",
-    h800: "lmsysorg/sglang:ling-3.2-flash",
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx
@@ -14,15 +14,15 @@ capabilities: [vlm, mllm, video-understanding, moe, reasoning, tool-calling]
-Use the Ling-3.2-flash image, built from the model-support pull request [#52593](https://github.com/sgl-project/sglang/pull/52593) with the chat-template detection from [#55910](h
+Pull the SGLang v1.0.1 image for `linux/amd64` or `linux/arm64` (GB300).
-docker pull lmsysorg/sglang:ling-3.2-flash
+docker pull lmsysorg/sglang:v1.0.1
-Select **Docker** in the command panel to launch the image on the host. The **Python** command runs inside a container started from the same image. See [Install with Docker](/docs
+Select **Docker** in the command panel to launch the image on the host. The **Python** command runs inside a container started from the same image. See [Install with Docker](/docs
```

### PR #61528 - [Doc] cookbook: Add Ling-3.3-flash deployment and CLI recipes

- 链接: https://github.com/sgl-project/sglang/pull/61528
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx`, `docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx`, `python/sglang/cli/_commands/inclusionAI--Ling-3.3-flash.json`；关联提交 `86ca62022dfe`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+221/-1，可读补丁 246 行。

- `docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx` added +119/-0 (119 lines); hunks: -0,0 +1,119
- `docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx` added +95/-0 (95 lines); hunks: -0,0 +1,95
- `python/sglang/cli/_commands/inclusionAI--Ling-3.3-flash.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
- `docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx
@@ -0,0 +1,119 @@
+export const config = {
+  modelName: "Ling-3.3-flash",
+  supportedHardware: ["gb300", "b200", "h200"],
+  matchDims: [],
+  overlayDims: [
+    {
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx
@@ -0,0 +1,95 @@
+---
+title: Ling-3.3-flash
+description: "Deploy Ling-3.3-flash, a 560B FP8 vision-language MoE, with SGLang on NVIDIA GB300, B200 or H200 GPUs. Configure DSpark, HiCache and disaggregated serving."
+tag: NEW
+modalities: [text]
+capabilities: [vlm, mllm, moe, reasoning, tool-calling]
diff -- python/sglang/cli/_commands/inclusionAI--Ling-3.3-flash.json
@@ -0,0 +1,5 @@
```

### PR #61557 - [Doc] cookbook: Upgrade Ling-3.3-flash cookbook with benchmarks and Playground axes

- 链接: https://github.com/sgl-project/sglang/pull/61557
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx`, `docs/src/snippets/configs/inclusionAI/ling-3.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx`, `python/sglang/cli/_commands/inclusionAI--Ling-3.3-flash.json`；关联提交 `4b8eb1191604`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+487/-31，可读补丁 648 行。

- `docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx` modified +89/-2 (91 lines); hunks: -1,6 +1,6; -24,13 +24,15 @@ export const config = {
- `docs/src/snippets/configs/inclusionAI/ling-3.3-flash-benchmarks.jsx` added +55/-0 (55 lines); hunks: -0,0 +1,55
- `docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx` modified +341/-28 (369 lines); hunks: -1,71 +1,133; -78,18 +140,269 @@ Each streaming request generated 512 tokens with no cached...; symbols: encode, request, run, chat
- `python/sglang/cli/_commands/inclusionAI--Ling-3.3-flash.json` modified +1/-0 (1 lines); hunks: -1,5 +1,6

```diff
diff -- docs/src/snippets/configs/inclusionAI/ling-3.3-flash.jsx
@@ -1,6 +1,6 @@
-  supportedHardware: ["gb300", "b200", "h200"],
+  supportedHardware: ["gb300", "b300", "b200", "h200"],
@@ -24,13 +24,15 @@ export const config = {
+    b300: "lmsysorg/sglang:ling-3.3-flash",
+    HF_TOKEN: { target: "command", label: "HF token (Docker)", default: "$HF_TOKEN" },
@@ -43,16 +45,87 @@ export const config = {
diff -- docs/src/snippets/configs/inclusionAI/ling-3.3-flash-benchmarks.jsx
@@ -0,0 +1,55 @@
+// Four rounds of uncached, fixed-length streaming requests. Each speed row gives
+// the prompt count per round and the geometric mean of burst-level measurements.
+// Throughput includes both prompt and generated tokens, divided by four GPUs.
+export const benchmarks = [
+  {
+    match: { hw: "gb300", spec: "off" },
diff -- docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx
@@ -1,71 +1,133 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
