# vLLM Mistral Large 4 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` | [#64527](https://github.com/vllm-project/vllm/pull/64527), [#64544](https://github.com/vllm-project/vllm/pull/64544), [#64792](https://github.com/vllm-project/vllm/pull/64792), [#67071](https://github.com/vllm-project/vllm/pull/67071), [#68126](https://github.com/vllm-project/vllm/pull/68126), [#68666](https://github.com/vllm-project/vllm/pull/68666) |
| `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` | [#69601](https://github.com/vllm-project/vllm/pull/69601), [#73313](https://github.com/vllm-project/vllm/pull/73313) |
| `tests/models/mistral/mistral_large4/amd_specialized_decode/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `tests/models/mistral/mistral_large4/amd_specialized_decode/test_fp8_kv_cache.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/dspark.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/model.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/model_state.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/README.md` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/ops.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/sync.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/plan/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/plan/build_key.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/plan/execution.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/plan/layout.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/plan/tiles.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#74297](https://github.com/vllm-project/vllm/pull/74297) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/plan/trace.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#71884](https://github.com/vllm-project/vllm/pull/71884) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/hip_ipc.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/peer_memory.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/step_begin.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/config.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#69975](https://github.com/vllm-project/vllm/pull/69975), [#74297](https://github.com/vllm-project/vllm/pull/74297) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/layer.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#69975](https://github.com/vllm-project/vllm/pull/69975) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/packing.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#69975](https://github.com/vllm-project/vllm/pull/69975) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/geometry.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/geometry_config.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#71884](https://github.com/vllm-project/vllm/pull/71884), [#74297](https://github.com/vllm-project/vllm/pull/74297) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#72653](https://github.com/vllm-project/vllm/pull/72653), [#74297](https://github.com/vllm-project/vllm/pull/74297) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/op.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/variant.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/decode.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/guards.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/runner.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/spec.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/variants.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/weights.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#68171](https://github.com/vllm-project/vllm/pull/68171) |
| `vllm/models/mistral/mistral_large4/nvidia/__init__.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/nvidia/dspark.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534) |
| `vllm/models/mistral/mistral_large4/nvidia/model.py` | [#64534](https://github.com/vllm-project/vllm/pull/64534), [#71088](https://github.com/vllm-project/vllm/pull/71088), [#71719](https://github.com/vllm-project/vllm/pull/71719) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 17
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 18
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-29 | [#64527](https://github.com/vllm-project/vllm/pull/64527) | merged | [Docs] Add Mistral-Large-4-1T-A52B recipe | `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` |
| 2026-10-29 | [#64544](https://github.com/vllm-project/vllm/pull/64544) | merged | [Docs][ROCm] Mistral Large 4 recipe: ROCm image tag, MI355X, TP4 replica launch | `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` |
| 2026-10-31 | [#64792](https://github.com/vllm-project/vllm/pull/64792) | merged | [Docs][ROCm] Mistral Large 4 recipe: adds TP4 and lowest-latency presets | `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-12 | [#67071](https://github.com/vllm-project/vllm/pull/67071) | merged | [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases | `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`, `vllm/entrypoints/llm.py`, `vllm/config/cache.py` |
| 2026-11-13 | [#64534](https://github.com/vllm-project/vllm/pull/64534) | merged | [Model] Add Mistral Large 4 | `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/op.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/ops.py` |
| 2026-11-17 | [#68126](https://github.com/vllm-project/vllm/pull/68126) | merged | [Misc] Update ML4 recipe | `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` |
| 2026-11-19 | [#68171](https://github.com/vllm-project/vllm/pull/68171) | merged | [Quantization] Lower peak memory of online requantization, support block-FP8 to MXFP4 | `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/weights.py` |
| 2026-11-24 | [#69601](https://github.com/vllm-project/vllm/pull/69601) | merged | [Rust Frontend] Parse Mistral v11+ tool calls | `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json`, `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` |
| 2026-11-26 | [#69975](https://github.com/vllm-project/vllm/pull/69975) | merged | [Refactor] Remove dead code in models | `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/layer.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/packing.py` |
| 2026-11-29 | [#68666](https://github.com/vllm-project/vllm/pull/68666) | merged | [ROCm][Recipe] Mistral Large 4: MI325X block-FP8 path with greedy DSpark | `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` |
| 2026-11-30 | [#62891](https://github.com/vllm-project/vllm/pull/62891) | merged | [MyPy][9/N] Parent rollups and enable `tests/` | `tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py` |
| 2026-12-02 | [#71088](https://github.com/vllm-project/vllm/pull/71088) | merged | [Bugfix][Mistral] Skip KV-cache quantization params in the Mistral Large 4 loader check | `vllm/models/mistral/mistral_large4/nvidia/model.py` |
| 2026-12-05 | [#71884](https://github.com/vllm-project/vllm/pull/71884) | merged | [Refactor] Remove dead code in models | `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/o_proj/kernel.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py` |
| 2026-12-08 | [#72653](https://github.com/vllm-project/vllm/pull/72653) | merged | [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups) | `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py`, `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_layout.py` |
| 2026-12-10 | [#73313](https://github.com/vllm-project/vllm/pull/73313) | merged | [Rust Frontend] Refuse an answer constraint that needs calls without a tool grammar | `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json`, `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` |
| 2026-12-12 | [#71719](https://github.com/vllm-project/vllm/pull/71719) | merged | [Bugfix][Spec Decode][PP] Keep the target input embedding on the last PP stage for drafters | `vllm/models/minicpm5_moe/nvidia/model.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py` |
| 2026-12-15 | [#74297](https://github.com/vllm-project/vllm/pull/74297) | merged | [Refactor] Remove multiple dead code in models | `vllm/models/kimi_k3/nvidia/kv_balanced_mla/kernel.py`, `vllm/models/minimax_m3/amd/glue/kernel.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` |

## 逐 PR diff 审计卡

### PR #64527 - [Docs] Add Mistral-Large-4-1T-A52B recipe

- 链接: https://github.com/vllm-project/vllm/pull/64527
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；关联提交 `5cdbd0520e15`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+881/-0，可读 patch 882 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` added +881/-0 (881 lines); hunks: -0,0 +1,881。
- 代码 diff 细节:
  - `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` added +881/-0 (881 lines); hunks: -0,0 +1,881
- 关键代码摘录:

```diff
diff -- recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml
@@ -0,0 +1,881 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+#
+# Every flag below comes from a launcher that ran on GB300, B300, B200, H200 or
+# MI350X; untested options are left out.
+meta:
+  title: "Mistral-Large-4-1T-A52B"
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` added +881/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #64544 - [Docs][ROCm] Mistral Large 4 recipe: ROCm image tag, MI355X, TP4 replica launch

- 链接: https://github.com/vllm-project/vllm/pull/64544
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；关联提交 `10579b71ebcc`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+7/-6，可读 patch 50 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +7/-6 (13 lines); hunks: -25,14 +25,14 @@ meta:; -550,11 +550,11 @@ presets:。
- 代码 diff 细节:
  - `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +7/-6 (13 lines); hunks: -25,14 +25,14 @@ meta:; -550,11 +550,11 @@ presets:
- 关键代码摘录:

```diff
diff -- recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml
@@ -25,14 +25,14 @@ meta:
+    mi355x: verified
-    # Not published yet.
-    amd: "vllm/vllm-openai-rocm:mistral-4-large"
+    amd: "vllm/vllm-openai-rocm:mistral-large-4"
@@ -550,11 +550,11 @@ presets:
-    description: "MXFP4 experts fit four MI350X GPUs, so one 8-GPU node runs two TP4 replicas (start the second with HIP_VISIBLE_DEVICES=4,5,6,7 and another port). Validated with
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +7/-6
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #64792 - [Docs][ROCm] Mistral Large 4 recipe: adds TP4 and lowest-latency presets

- 链接: https://github.com/vllm-project/vllm/pull/64792
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；关联提交 `564ac0de1b22`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+87/-13，可读 patch 141 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +87/-13 (100 lines); hunks: -9,7 +9,7 @@ meta:; -142,9 +142,11 @@ variants:。
- 代码 diff 细节:
  - `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +87/-13 (100 lines); hunks: -9,7 +9,7 @@ meta:; -142,9 +142,11 @@ variants:
- 关键代码摘录:

```diff
diff -- recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml
@@ -9,7 +9,7 @@ meta:
-  date_updated: 2026-10-29
+  date_updated: 2026-10-30
@@ -142,9 +142,11 @@ variants:
+        docker_serve_command: "vllm serve"
+        docker_serve_command: "vllm serve"
@@ -157,9 +159,11 @@ variants:
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +87/-13
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；关联提交 `1bd28e713bb9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+78/-100，可读 patch 268 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \；`docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm；`docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:；`requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \。
- 代码 diff 细节:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- 链接: https://github.com/vllm-project/vllm/pull/67071
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；关联提交 `3b95523ed904`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 153 个文件，+199/-462，可读 patch 2952 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +0/-2 (2 lines); hunks: -58,8 +58,6 @@ model:；`vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM，涉及 `LLM`；`vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization，涉及 `CacheConfig, device_memory_utilization`；`vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len，涉及 `_auto_fit_max_model_len`。
- 代码 diff 细节:
  - `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +0/-2 (2 lines); hunks: -58,8 +58,6 @@ model:
  - `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM
  - `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization
  - `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len
  - `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2 (3 lines); hunks: -202,8 +202,7 @@ def _dummy_pooler_run_task(; symbols: _dummy_pooler_run_task, dummy_pooler_run
- 关键代码摘录:

```diff
diff -- recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml
@@ -58,8 +58,6 @@ model:
-    - "--gpu-memory-utilization"
-    - "0.85"
diff -- vllm/entrypoints/llm.py
@@ -110,6 +110,10 @@ class LLM(
+            With the extensible KV cache (the default on CUDA and ROCm), leave
+            it unset unless the GPU is shared with other processes or
+            something else needs memory that vLLM does not measure; see the
+            "GPU Memory Utilization" section of the optimization guide.
diff -- vllm/config/cache.py
@@ -224,7 +224,14 @@ class CacheConfig:
-    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`."""
+    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`.
+    With the extensible KV cache (the default on CUDA and ROCm), leave this
+    unset unless something needs memory that vLLM does not measure: other
+    processes sharing the GPU (including ones that allocate after vLLM has
+    started), unified-memory devices whose memory the CPU also uses, weight
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +0/-2
  - runtime: `vllm/entrypoints/llm.py` modified +4/-0; `vllm/config/cache.py` modified +8/-1; `vllm/v1/core/kv_cache_planning.py` modified +7/-2; `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/entrypoints/llm.py`, `vllm/config/cache.py`, `vllm/v1/core/kv_cache_planning.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64534 - [Model] Add Mistral Large 4

- 链接: https://github.com/vllm-project/vllm/pull/64534
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/mistral/mistral_large4/amd_specialized_decode/__init__.py`, `tests/models/mistral/mistral_large4/amd_specialized_decode/test_fp8_kv_cache.py`, `tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py`, `vllm/models/mistral/mistral_large4/__init__.py`, `vllm/models/mistral/mistral_large4/amd/__init__.py` 等 47 个文件；关联提交 `25e9f7b3f247`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 118 个文件，+20739/-226，可读 patch 16497 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py` added +5584/-0 (5584 lines)；`vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/op.py` added +809/-0 (809 lines); hunks: -0,0 +1,809; symbols: prepare_ml4_weights, pair_rows, fault_word_offset, param_table，涉及 `prepare_ml4_weights, pair_rows, fault_word_offset`；`vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/ops.py` added +611/-0 (611 lines); hunks: -0,0 +1,611; symbols: kernel_symbol, launcher, jit, rsrc，涉及 `kernel_symbol, launcher, jit`；`vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` added +610/-0 (610 lines); hunks: -0,0 +1,610; symbols: split_acc_head, split_score_column, fp8_kv_upper_pair_lane, fp8_pe_upper_pair_lane，涉及 `split_acc_head, split_score_column, fp8_kv_upper_pair_lane`。
- 代码 diff 细节:
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py` added +5584/-0 (5584 lines)
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/op.py` added +809/-0 (809 lines); hunks: -0,0 +1,809; symbols: prepare_ml4_weights, pair_rows, fault_word_offset, param_table
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/ops.py` added +611/-0 (611 lines); hunks: -0,0 +1,611; symbols: kernel_symbol, launcher, jit, rsrc
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` added +610/-0 (610 lines); hunks: -0,0 +1,610; symbols: split_acc_head, split_score_column, fp8_kv_upper_pair_lane, fp8_pe_upper_pair_lane
  - `vllm/models/mistral/mistral_large4/amd/model.py` added +514/-0 (514 lines); hunks: -0,0 +1,514; symbols: defers_allreduce, MistralLarge4DecoderLayer, __init__, residual_norm
- 关键代码摘录:

```diff
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/op.py
@@ -0,0 +1,809 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# ruff: noqa: E501
+# Copyright (c) 2025 FlyDSL Project Contributors
+"""Host wrapper for the ML4 indexed decode MonoKernel."""
+from __future__ import annotations
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/ops.py
@@ -0,0 +1,611 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# ruff: noqa: E501
+# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
+# Copyright (C) 2026, Advanced Micro Devices, Inc.
+"""Device-side primitives of the mono kernels: wave reductions and shuffles, the
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py
@@ -0,0 +1,610 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py` added +5584/-0; `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/op.py` added +809/-0; `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/ops.py` added +611/-0; `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` added +610/-0; `vllm/models/mistral/mistral_large4/amd/model.py` added +514/-0; `vllm/models/mistral/mistral_large4/nvidia/model.py` added +490/-0
  - tests: `tests/models/mistral/test_fused_ops.py` added +429/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/mistral/test_fused_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68126 - [Misc] Update ML4 recipe

- 链接: https://github.com/vllm-project/vllm/pull/68126
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；关联提交 `f91a7779cad8`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+6/-30，可读 patch 78 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +6/-30 (36 lines); hunks: -9,7 +9,7 @@ meta:; -31,12 +31,8 @@ model:。
- 代码 diff 细节:
  - `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +6/-30 (36 lines); hunks: -9,7 +9,7 @@ meta:; -31,12 +31,8 @@ model:
- 关键代码摘录:

```diff
diff -- recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml
@@ -9,7 +9,7 @@ meta:
-  date_updated: 2026-10-30
+  date_updated: 2026-11-17
@@ -31,12 +31,8 @@ model:
-    nvidia: "vllm/vllm-openai:mistral-large-4"
-    amd: "vllm/vllm-openai-rocm:mistral-large-4"
-  install:
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +6/-30
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #68171 - [Quantization] Lower peak memory of online requantization, support block-FP8 to MXFP4

- 链接: https://github.com/vllm-project/vllm/pull/68171
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/weights.py`；关联提交 `fd2b7ac40fba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+715/-69，可读 patch 1158 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/weights.py` modified +2/-4 (6 lines); hunks: -16,9 +16,7; -151,7 +149,7 @@ def _shared_expert_mxfp4(mlp) -> dict[str, torch.Tensor]:; symbols: _shared_expert_mxfp4, mx，涉及 `_shared_expert_mxfp4, mx`。
- 代码 diff 细节:
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/weights.py` modified +2/-4 (6 lines); hunks: -16,9 +16,7; -151,7 +149,7 @@ def _shared_expert_mxfp4(mlp) -> dict[str, torch.Tensor]:; symbols: _shared_expert_mxfp4, mx
- 关键代码摘录:

```diff
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/weights.py
@@ -16,9 +16,7 @@
-from vllm.model_executor.layers.quantization.online.fp8_requant import (
-    dequant_block_fp8_to_bf16,
-)
+from vllm.model_executor.layers.quantization.utils.fp8_utils import dequant_block_fp8
@@ -151,7 +149,7 @@ def _shared_expert_mxfp4(mlp) -> dict[str, torch.Tensor]:
-        q, sc = mxfp4_quantize(dequant_block_fp8_to_bf16(w, s, FP8_BLOCK))
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/weights.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/weights.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #69601 - [Rust Frontend] Parse Mistral v11+ tool calls

- 链接: https://github.com/vllm-project/vllm/pull/69601
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json`, `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt`；关联提交 `fbf9dadde6e8`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 7 个文件，+558/-16，可读 patch 711 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json` added +40/-0 (40 lines); hunks: -0,0 +1,40；`rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` added +2/-0 (2 lines); hunks: -0,0 +1,2。
- 代码 diff 细节:
  - `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json` added +40/-0 (40 lines); hunks: -0,0 +1,40
  - `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` added +2/-0 (2 lines); hunks: -0,0 +1,2
- 关键代码摘录:

```diff
diff -- rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json
@@ -0,0 +1,40 @@
+{
+  "model_id": "mistralai/Mistral-Large-4-1T-A52B",
+  "vocab_size": 204800,
+  "all_stop_token_ids": [2],
+  "grammars": [
+    {
diff -- rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt
@@ -0,0 +1,2 @@
+# none_schema, auto_schema_content (final_output_only)
+json({ answer: string })
```

- 提取文件（未人工审阅）:
  - tests: `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json` added +40/-0; `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` added +2/-0
- 验证与风险: 选中的变更文件包含测试 `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json`, `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #69975 - [Refactor] Remove dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/69975
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/layer.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/packing.py`；关联提交 `848b88cdebd0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+1/-432，可读 patch 642 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py` modified +0/-67 (67 lines); hunks: -42,22 +42,6 @@ def _float_to_fp4_codes(x: torch.Tensor) -> torch.Tensor:; -87,54 +71,3 @@ def dequantize_mxfp4(q: torch.Tensor, scale: torch.Tensor) ->...; symbols: _float_to_fp4_codes, quantize_mxfp4, dequantize_mxfp4, quant_dequant_mxfp8，涉及 `_float_to_fp4_codes, quantize_mxfp4, dequantize_mxfp4`；`vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/layer.py` modified +0/-51 (51 lines); hunks: -85,57 +85,6 @@ def _unshuffle_linear_scale(; symbols: _unshuffle_linear_scale, linear_ptpc_fp8, linear_bf16，涉及 `_unshuffle_linear_scale, linear_ptpc_fp8, linear_bf16`；`vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/packing.py` modified +0/-30 (30 lines); hunks: -51,36 +51,6 @@ def pack_ptpc_fp8(q: torch.Tensor) -> torch.Tensor:; symbols: pack_ptpc_fp8, pack_mxfp8_weight, pack_mxfp8_scale, pack_bf16，涉及 `pack_ptpc_fp8, pack_mxfp8_weight, pack_mxfp8_scale`。
- 代码 diff 细节:
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py` modified +0/-67 (67 lines); hunks: -42,22 +42,6 @@ def _float_to_fp4_codes(x: torch.Tensor) -> torch.Tensor:; -87,54 +71,3 @@ def dequantize_mxfp4(q: torch.Tensor, scale: torch.Tensor) ->...; symbols: _float_to_fp4_codes, quantize_mxfp4, dequantize_mxfp4, quant_dequant_mxfp8
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/layer.py` modified +0/-51 (51 lines); hunks: -85,57 +85,6 @@ def _unshuffle_linear_scale(; symbols: _unshuffle_linear_scale, linear_ptpc_fp8, linear_bf16
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/packing.py` modified +0/-30 (30 lines); hunks: -51,36 +51,6 @@ def pack_ptpc_fp8(q: torch.Tensor) -> torch.Tensor:; symbols: pack_ptpc_fp8, pack_mxfp8_weight, pack_mxfp8_scale, pack_bf16
- 关键代码摘录:

```diff
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py
@@ -42,22 +42,6 @@ def _float_to_fp4_codes(x: torch.Tensor) -> torch.Tensor:
-def quantize_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
-    """Quantize `[..., K]` to packed MXFP4 plus row-major per-1x32 E8M0 scales."""
-    if w.shape[-1] % 32:
-        raise ValueError(
-            f"MXFP4 K dimension must be divisible by 32, got {w.shape[-1]}"
-        )
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/layer.py
@@ -85,57 +85,6 @@ def _unshuffle_linear_scale(
-def linear_ptpc_fp8(
-    linear,
-    *,
-    name: str,
-    logical_rows: int,
-    logical_cols: int,
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/packing.py
@@ -51,36 +51,6 @@ def pack_ptpc_fp8(q: torch.Tensor) -> torch.Tensor:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py` modified +0/-67; `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/layer.py` modified +0/-51; `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/packing.py` modified +0/-30
- 验证与风险: runtime 路径改动集中在 `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/layer.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/packing.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68666 - [ROCm][Recipe] Mistral Large 4: MI325X block-FP8 path with greedy DSpark

- 链接: https://github.com/vllm-project/vllm/pull/68666
- 状态/时间: merged / 2026-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；关联提交 `5bc1c2599126`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+85/-34，可读 patch 240 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +85/-34 (119 lines); hunks: -1,7 +1,7; -9,7 +9,7 @@ meta:。
- 代码 diff 细节:
  - `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +85/-34 (119 lines); hunks: -1,7 +1,7; -9,7 +9,7 @@ meta:
- 关键代码摘录:

```diff
diff -- recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml
@@ -1,7 +1,7 @@
-# Every flag below comes from a launcher that ran on GB300, B300, B200, H200 or
-# MI350X; untested options are left out.
+# Every flag below comes from a launcher that ran on GB300, B300, B200, H200,
+# MI350X or MI325X; untested options are left out.
@@ -9,7 +9,7 @@ meta:
-  date_updated: 2026-11-17
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml` modified +85/-34
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #62891 - [MyPy][9/N] Parent rollups and enable `tests/`

- 链接: https://github.com/vllm-project/vllm/pull/62891
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py`；关联提交 `deeb0ad9511b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 93 个文件，+433/-348，可读 patch 2703 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py` modified +1/-0 (1 lines); hunks: -272,6 +272,7 @@ def test_kv_scale_refusal(kv_cache_dtype, k_scale, refused):; symbols: test_kv_scale_refusal，涉及 `test_kv_scale_refusal`。
- 代码 diff 细节:
  - `tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py` modified +1/-0 (1 lines); hunks: -272,6 +272,7 @@ def test_kv_scale_refusal(kv_cache_dtype, k_scale, refused):; symbols: test_kv_scale_refusal
- 关键代码摘录:

```diff
diff -- tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py
@@ -272,6 +272,7 @@ def test_kv_scale_refusal(kv_cache_dtype, k_scale, refused):
+        assert reason is not None
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/mistral/mistral_large4/amd_specialized_decode/test_runtime.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71088 - [Bugfix][Mistral] Skip KV-cache quantization params in the Mistral Large 4 loader check

- 链接: https://github.com/vllm-project/vllm/pull/71088
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/mistral/mistral_large4/nvidia/model.py`；关联提交 `e842a19029e3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+266/-1，可读 patch 283 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/mistral/mistral_large4/nvidia/model.py` modified +11/-1 (12 lines); hunks: -23,6 +23,7; -436,8 +437,17 @@ def _load_weights(; symbols: _load_weights，涉及 `_load_weights`。
- 代码 diff 细节:
  - `vllm/models/mistral/mistral_large4/nvidia/model.py` modified +11/-1 (12 lines); hunks: -23,6 +23,7; -436,8 +437,17 @@ def _load_weights(; symbols: _load_weights
- 关键代码摘录:

```diff
diff -- vllm/models/mistral/mistral_large4/nvidia/model.py
@@ -23,6 +23,7 @@
+from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
@@ -436,8 +437,17 @@ def _load_weights(
+    # KV-cache quantization parameters (e.g. the q/k/v scales and zero points
+    # compressed-tensors creates on every attention layer) fall back to their
+    # defaults when the checkpoint has none, as in the default loader's check.
+    optional = {
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/mistral/mistral_large4/nvidia/model.py` modified +11/-1
- 验证与风险: runtime 路径改动集中在 `vllm/models/mistral/mistral_large4/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71884 - [Refactor] Remove dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/71884
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py`；关联提交 `2503f10dbfce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+0/-219，可读 patch 352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/o_proj/kernel.py` modified +0/-56 (56 lines); hunks: -606,27 +606,6 @@ def _ra_scale_cg(addr, *, loc=None, ip=None):; -726,37 +705,6 @@ def _ra_bfly(x, off, *, loc=None, ip=None):; symbols: _ra_scale_cg, _ra_e4m3x4, _ra_f, _ra_bfly，涉及 `_ra_scale_cg, _ra_e4m3x4, _ra_f`；`vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py` modified +0/-48 (48 lines); hunks: -27,51 +27,3 @@ def tp_agree(ok: bool, group) -> bool:; symbols: tp_agree, bind_agreed, tp_uniform_local_validation，涉及 `tp_agree, bind_agreed, tp_uniform_local_validation`；`vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py` modified +0/-23 (23 lines); hunks: -963,13 +963,6 @@ def _qptr(addr):; -1572,16 +1565,6 @@ def f(rl, n, v):; symbols: _qptr, _ld_pair, poll, f，涉及 `_qptr, _ld_pair, poll`；`vllm/models/minimax_m3/nvidia/specialized_decode/kernels/sparse_decode_kernel.py` modified +0/-7 (7 lines); hunks: -361,13 +361,6 @@ def _st_async_v2(addr, a, b, bar, *, loc=None, ip=None):; symbols: _st_async_v2, _st_async_f32, _try_wait_cluster，涉及 `_st_async_v2, _st_async_f32, _try_wait_cluster`。
- 代码 diff 细节:
  - `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/o_proj/kernel.py` modified +0/-56 (56 lines); hunks: -606,27 +606,6 @@ def _ra_scale_cg(addr, *, loc=None, ip=None):; -726,37 +705,6 @@ def _ra_bfly(x, off, *, loc=None, ip=None):; symbols: _ra_scale_cg, _ra_e4m3x4, _ra_f, _ra_bfly
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py` modified +0/-48 (48 lines); hunks: -27,51 +27,3 @@ def tp_agree(ok: bool, group) -> bool:; symbols: tp_agree, bind_agreed, tp_uniform_local_validation
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py` modified +0/-23 (23 lines); hunks: -963,13 +963,6 @@ def _qptr(addr):; -1572,16 +1565,6 @@ def f(rl, n, v):; symbols: _qptr, _ld_pair, poll, f
  - `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/sparse_decode_kernel.py` modified +0/-7 (7 lines); hunks: -361,13 +361,6 @@ def _st_async_v2(addr, a, b, bar, *, loc=None, ip=None):; symbols: _st_async_v2, _st_async_f32, _try_wait_cluster
- 关键代码摘录:

```diff
diff -- vllm/models/minimax_m3/nvidia/specialized_decode/kernels/o_proj/kernel.py
@@ -606,27 +606,6 @@ def _ra_scale_cg(addr, *, loc=None, ip=None):
-@dsl_user_op
-def _ra_e4m3x4(w, *, loc=None, ip=None):
-    """4 packed E4M3 (byte 0 first) -> 4 fp32 (exact)"""
-    from cutlass._mlir.dialects import llvm as _llvm
-    from cutlass._mlir.extras import types as _T
-    out = _asm(
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py
@@ -27,51 +27,3 @@ def tp_agree(ok: bool, group) -> bool:
-def bind_agreed(bind, group) -> None:
-    """`bind()` on this rank (raising `MonoUnsupported` to refuse), then every
-    rank's verdict agreed: a rank that raised re-raises, the others raise too."""
-    try:
-        bind()
-    except MonoUnsupported:
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py
@@ -963,13 +963,6 @@ def _qptr(addr):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/o_proj/kernel.py` modified +0/-56; `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py` modified +0/-48; `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py` modified +0/-23; `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/sparse_decode_kernel.py` modified +0/-7
- 验证与风险: runtime 路径改动集中在 `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/o_proj/kernel.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #72653 - [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups)

- 链接: https://github.com/vllm-project/vllm/pull/72653
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py`；关联提交 `0b7e4fefc40b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 54 个文件，+142/-850，可读 patch 2098 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` modified +1/-1 (2 lines); hunks: -125,7 +125,7 @@ def paged_row_contract(; symbols: paged_row_contract，涉及 `paged_row_contract`；`vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_layout.py` modified +7/-19 (26 lines); hunks: -3,7 +3,7; -395,10 +395,7 @@ def iter_layer_registration_regions(; symbols: iter_layer_registration_regions, compute_block_transfer_offsets, get_token_run_table, compute_token_run_offsets，涉及 `iter_layer_registration_regions, compute_block_transfer_offsets, get_token_run_table`。
- 代码 diff 细节:
  - `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` modified +1/-1 (2 lines); hunks: -125,7 +125,7 @@ def paged_row_contract(; symbols: paged_row_contract
  - `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_layout.py` modified +7/-19 (26 lines); hunks: -3,7 +3,7; -395,10 +395,7 @@ def iter_layer_registration_regions(; symbols: iter_layer_registration_regions, compute_block_transfer_offsets, get_token_run_table, compute_token_run_offsets
- 关键代码摘录:

```diff
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py
@@ -125,7 +125,7 @@ def paged_row_contract(
-        "safe_row": rows[0] if active else 0,  # type: ignore[misc]
+        "safe_row": next(iter(rows), 0),
diff -- vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_layout.py
@@ -3,7 +3,7 @@
-from typing import NamedTuple, cast
+from typing import NamedTuple
@@ -395,10 +395,7 @@ def iter_layer_registration_regions(
-    geometry = cast(
-        LayerTransferGeometry,
-        get_layer_transfer_geometry(layer_name, kv_cache, layer_to_spec),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` modified +1/-1; `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_layout.py` modified +7/-19
- 验证与风险: runtime 路径改动集中在 `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py`, `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_layout.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #73313 - [Rust Frontend] Refuse an answer constraint that needs calls without a tool grammar

- 链接: https://github.com/vllm-project/vllm/pull/73313
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json`, `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt`；关联提交 `ff4ddcac3df2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+277/-91，可读 patch 599 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json` modified +0/-4 (4 lines); hunks: -29,10 +29,6；`rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` modified +1/-1 (2 lines); hunks: -1,2 +1,2。
- 代码 diff 细节:
  - `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json` modified +0/-4 (4 lines); hunks: -29,10 +29,6
  - `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` modified +1/-1 (2 lines); hunks: -1,2 +1,2
- 关键代码摘录:

```diff
diff -- rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json
@@ -29,10 +29,6 @@
-        },
-        "auto_schema_content": {
-          "completion": "[THINK]Need call the weather and add tools.[/THINK]{\"answer\":\"sunny\"}",
-          "generation_token_ids": [34, 60332, 4811, 1327, 29317, 1413, 2867, 12017, 1046, 35, 3745, 29916, 1951, 44915, 7167, 23665, 2]
diff -- rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt
@@ -1,2 +1,2 @@
-# none_schema, auto_schema_content (final_output_only)
+# none_schema (final_output_only)
```

- 提取文件（未人工审阅）:
  - tests: `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json` modified +0/-4; `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json`, `rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71719 - [Bugfix][Spec Decode][PP] Keep the target input embedding on the last PP stage for drafters

- 链接: https://github.com/vllm-project/vllm/pull/71719
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/mistral/mistral_large4/nvidia/model.py`；关联提交 `6bd44f0c26e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+167/-203，可读 patch 901 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/minicpm5_moe/nvidia/model.py` modified +2/-5 (7 lines); hunks: -50,7 +50,6; -194,10 +193,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`vllm/models/qwen3_5/amd/model.py` modified +2/-5 (7 lines); hunks: -116,7 +116,6; -396,10 +395,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`vllm/models/qwen3_5/nvidia/model.py` modified +2/-5 (7 lines); hunks: -122,7 +122,6; -514,10 +513,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`vllm/models/mistral/mistral_large4/nvidia/model.py` modified +1/-3 (4 lines); hunks: -40,7 +40,6; -163,8 +162,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/models/minicpm5_moe/nvidia/model.py` modified +2/-5 (7 lines); hunks: -50,7 +50,6; -194,10 +193,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/qwen3_5/amd/model.py` modified +2/-5 (7 lines); hunks: -116,7 +116,6; -396,10 +395,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/qwen3_5/nvidia/model.py` modified +2/-5 (7 lines); hunks: -122,7 +122,6; -514,10 +513,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/mistral/mistral_large4/nvidia/model.py` modified +1/-3 (4 lines); hunks: -40,7 +40,6; -163,8 +162,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/models/deepseek_v4/nvidia/model.py` modified +1/-2 (3 lines); hunks: -66,7 +66,6; -890,7 +889,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/minicpm5_moe/nvidia/model.py` modified +2/-5; `vllm/models/qwen3_5/amd/model.py` modified +2/-5; `vllm/models/qwen3_5/nvidia/model.py` modified +2/-5; `vllm/models/mistral/mistral_large4/nvidia/model.py` modified +1/-3; `vllm/models/deepseek_v4/nvidia/model.py` modified +1/-2; `vllm/models/kimi_k3/nvidia/model.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/minicpm5_moe/nvidia/model.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #74297 - [Refactor] Remove multiple dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/74297
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/plan/tiles.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py`, `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py`；关联提交 `924b1288dc9a`
- 自动提取（不是人工审计）: GitHub files API，14 个文件，+0/-332，可读补丁 469 行。

- `vllm/models/kimi_k3/nvidia/kv_balanced_mla/kernel.py` modified +0/-98 (98 lines); hunks: -4742,101 +4742,3 @@ def initialize_workspace(; symbols: initialize_workspace, can_implement
- `vllm/models/minimax_m3/amd/glue/kernel.py` modified +0/-47 (47 lines); hunks: -431,43 +431,6 @@ def resolve(key: GlueBuild) -> GlueBuild:; -1325,16 +1288,6 @@ def peer_row(c, q):; symbols: resolve, tl_participants, peer_row, orouter_row_ctas
- `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py` modified +0/-47 (47 lines); hunks: -5,7 +5,6; -93,43 +92,6 @@ def index_fp8_scale_dword(page, row, page_size):; symbols: index_fp8_scale_dword, sparse_cache_rows, paged_row_contract, down_x_words
- `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/moe/kernel.py` modified +0/-32 (32 lines); hunks: -271,11 +271,6 @@ def _cfg(key: str, default):; -2018,33 +2013,6 @@ def _ar_in_reduce(; symbols: _cfg, _nkb2, _ar_in_reduce, _ar_in_rearm
- `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/front_kernel.py` modified +0/-25 (25 lines); hunks: -377,19 +377,6 @@ def ldg_nc_b32(addr, *, loc=None, ip=None):; -807,18 +794,6 @@ def poll_x(pend, g0, g1, g2, g3, gw, s0, s1, s2, s3, sw, *,...; symbols: ldg_nc_b32, ldv_v4, ldv_v4_pred, poll_x
- `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/weights/formats.py` modified +0/-23 (23 lines); hunks: -10,17 +10,6; -30,18 +19,6 @@ def e8m0_to_float(scale: torch.Tensor) -> torch.Tensor:; symbols: float_to_e8m0, e8m0_to_float, _float_to_fp4_codes, dequantize_mxfp4
- `vllm/models/minimax_m3/nvidia/specialized_decode/kernels/sparse_decode_kernel.py` modified +0/-12 (12 lines); hunks: -409,18 +409,6 @@ def _st_b8(addr, w, *, loc=None, ip=None):; symbols: _st_b8, _red_release_add1, _sts_f32_if
- `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/plan/tiles.py` modified +0/-10 (10 lines); hunks: -15,16 +15,6; symbols: atom_mxfp4_weight_index, atom_mxfp4_scale_index

```diff
diff -- vllm/models/kimi_k3/nvidia/kv_balanced_mla/kernel.py
@@ -4742,101 +4742,3 @@ def initialize_workspace(
-    @staticmethod
-    def can_implement(
-        B: int,
-        S: int,
-        K: int,
-        H: int,
diff -- vllm/models/minimax_m3/amd/glue/kernel.py
@@ -431,43 +431,6 @@ def resolve(key: GlueBuild) -> GlueBuild:
-def tl_participants(
-    s: int, orouter: bool = False, afinish: bool = False
-) -> dict[str, list[int]]:
-    """The CTAs that do the work a stamp closes (the harness reduces min / median / max
-    over them)."""
-    seam = list(range(SEAM0, SEAM0 + SEAM_TASKS))
diff -- vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py
@@ -5,7 +5,6 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
