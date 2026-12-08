# TokenSpeed Nemotron Super 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/recipes/nemotron-3-super.md` | 未匹配到收录的 PR |
| `python/tokenspeed/runtime/configs/nemotron_h_config.py` | [#1918](https://github.com/lightseekorg/tokenspeed/pull/1918) |
| `python/tokenspeed/runtime/configs/nemotron_omni_config.py` | [#2228](https://github.com/lightseekorg/tokenspeed/pull/2228), [#2234](https://github.com/lightseekorg/tokenspeed/pull/2234), [#2488](https://github.com/lightseekorg/tokenspeed/pull/2488) |
| `python/tokenspeed/runtime/models/nemotron_h.py` | [#1918](https://github.com/lightseekorg/tokenspeed/pull/1918), [#1965](https://github.com/lightseekorg/tokenspeed/pull/1965), [#2177](https://github.com/lightseekorg/tokenspeed/pull/2177) |
| `python/tokenspeed/runtime/models/nemotron_h_nextn.py` | [#1918](https://github.com/lightseekorg/tokenspeed/pull/1918), [#1965](https://github.com/lightseekorg/tokenspeed/pull/1965), [#2452](https://github.com/lightseekorg/tokenspeed/pull/2452) |
| `python/tokenspeed/runtime/models/nemotron_omni.py` | [#2228](https://github.com/lightseekorg/tokenspeed/pull/2228), [#2234](https://github.com/lightseekorg/tokenspeed/pull/2234), [#2488](https://github.com/lightseekorg/tokenspeed/pull/2488) |
| `test/runtime/models/test_nemotron_omni.py` | [#2228](https://github.com/lightseekorg/tokenspeed/pull/2228), [#2234](https://github.com/lightseekorg/tokenspeed/pull/2234), [#2488](https://github.com/lightseekorg/tokenspeed/pull/2488) |
| `test/runtime/test_nemotron_h.py` | [#1918](https://github.com/lightseekorg/tokenspeed/pull/1918), [#1965](https://github.com/lightseekorg/tokenspeed/pull/1965), [#1968](https://github.com/lightseekorg/tokenspeed/pull/1968), [#2177](https://github.com/lightseekorg/tokenspeed/pull/2177), [#2452](https://github.com/lightseekorg/tokenspeed/pull/2452) |

## PR 覆盖总览

- Git 时间线核对至 [8573652c428e](https://github.com/lightseekorg/tokenspeed/commit/8573652c428e41d8c5c735fe502534092c20108c)（2026-12-08）
- git 追溯 PR 数: 8
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 8
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-02 | [#1918](https://github.com/lightseekorg/tokenspeed/pull/1918) | merged | feat(model): support nemotron-3-super nvfp4 | `python/tokenspeed/runtime/models/nemotron_h.py`, `python/tokenspeed/runtime/models/nemotron_h_nextn.py`, `python/tokenspeed/runtime/configs/nemotron_h_config.py` |
| 2026-10-04 | [#1965](https://github.com/lightseekorg/tokenspeed/pull/1965) | merged | perf(nemotron): trim launches and host time from Nemotron-3 Super serving | `python/tokenspeed/runtime/models/nemotron_h.py`, `python/tokenspeed/runtime/models/nemotron_h_nextn.py`, `test/runtime/test_nemotron_h.py` |
| 2026-10-05 | [#1968](https://github.com/lightseekorg/tokenspeed/pull/1968) | merged | feat(spec): draft trees on Nemotron-H Mamba2 targets | `test/runtime/test_nemotron_h.py`, `python/tokenspeed/runtime/layers/attention/backends/paged/router.py`, `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` |
| 2026-10-11 | [#2177](https://github.com/lightseekorg/tokenspeed/pull/2177) | merged | feat(nemotron-h): serve Nemotron-3 Nano's plain MoE | `python/tokenspeed/runtime/models/nemotron_h.py`, `test/runtime/test_nemotron_h.py` |
| 2026-10-12 | [#2228](https://github.com/lightseekorg/tokenspeed/pull/2228) | merged | feat(models): Nemotron-H Omni with C-RADIO vision and Parakeet audio | `test/runtime/models/test_nemotron_omni.py`, `python/tokenspeed/runtime/models/nemotron_omni.py`, `python/tokenspeed/runtime/configs/nemotron_omni_config.py` |
| 2026-10-12 | [#2234](https://github.com/lightseekorg/tokenspeed/pull/2234) | merged | fix(models): Nemotron-H Omni encoders follow their checkpoint layer settings | `test/runtime/models/test_nemotron_omni.py`, `python/tokenspeed/runtime/configs/nemotron_omni_config.py`, `python/tokenspeed/runtime/models/nemotron_omni.py` |
| 2026-10-17 | [#2452](https://github.com/lightseekorg/tokenspeed/pull/2452) | merged | feat(nemotron_h): the MTP head follows the checkpoint's quantization | `python/tokenspeed/runtime/models/nemotron_h_nextn.py`, `test/runtime/test_nemotron_h.py` |
| 2026-10-18 | [#2488](https://github.com/lightseekorg/tokenspeed/pull/2488) | merged | feat(models): Nemotron 3.5 Super VL, with its MTP head as the draft | `test/runtime/models/test_nemotron_omni.py`, `python/tokenspeed/runtime/configs/nemotron_omni_config.py`, `python/tokenspeed/runtime/models/nemotron_omni.py` |

## 逐 PR diff 审计卡

### PR #1918 - feat(model): support nemotron-3-super nvfp4

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1918
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/nemotron_h_config.py`, `python/tokenspeed/runtime/models/nemotron_h.py`, `python/tokenspeed/runtime/models/nemotron_h_nextn.py`, `test/runtime/test_nemotron_h.py`；关联提交 `52f9151305b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 52 个文件，+6883/-148，可读 patch 8044 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/nemotron_h.py` added +815/-0 (815 lines); hunks: -0,0 +1,815; symbols: _static_fp8_scale, _fc2_reduce_group, require_single_tp_group, expert_checkpoint_loader，涉及 `_static_fp8_scale, _fc2_reduce_group, require_single_tp_group`；`python/tokenspeed/runtime/models/nemotron_h_nextn.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: _mtp_param_name, NemotronHForCausalLMNextN, __init__, get_hot_token_id，涉及 `_mtp_param_name, NemotronHForCausalLMNextN, __init__`；`python/tokenspeed/runtime/configs/nemotron_h_config.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: NemotronHConfig, cache_layer_ids, cache_layer_types, linear_layer_ids，涉及 `NemotronHConfig, cache_layer_ids, cache_layer_types`；`test/runtime/test_nemotron_h.py` added +1064/-0 (1064 lines); hunks: -0,0 +1,1064; symbols: _config, test_cache_layers_are_the_mamba_and_attention_blocks_in_order, test_mamba2_component_maps_ssd_geometry_onto_the_linear_fields, test_non_gated_expert_plan_loads_up_proj_as_all_of_w13，涉及 `_config, test_cache_layers_are_the_mamba_and_attention_blocks_in_order, test_mamba2_component_maps_ssd_geometry_onto_the_linear_fields`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/nemotron_h.py` added +815/-0 (815 lines); hunks: -0,0 +1,815; symbols: _static_fp8_scale, _fc2_reduce_group, require_single_tp_group, expert_checkpoint_loader
  - `python/tokenspeed/runtime/models/nemotron_h_nextn.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: _mtp_param_name, NemotronHForCausalLMNextN, __init__, get_hot_token_id
  - `python/tokenspeed/runtime/configs/nemotron_h_config.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: NemotronHConfig, cache_layer_ids, cache_layer_types, linear_layer_ids
  - `test/runtime/test_nemotron_h.py` added +1064/-0 (1064 lines); hunks: -0,0 +1,1064; symbols: _config, test_cache_layers_are_the_mamba_and_attention_blocks_in_order, test_mamba2_component_maps_ssd_geometry_onto_the_linear_fields, test_non_gated_expert_plan_loads_up_proj_as_all_of_w13
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/nemotron_h.py
@@ -0,0 +1,815 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/nemotron_h_nextn.py
@@ -0,0 +1,229 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/configs/nemotron_h_config.py
@@ -0,0 +1,85 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/nemotron_h.py` added +815/-0; `python/tokenspeed/runtime/models/nemotron_h_nextn.py` added +229/-0; `python/tokenspeed/runtime/configs/nemotron_h_config.py` added +85/-0
  - tests: `test/runtime/test_nemotron_h.py` added +1064/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_cudagraph_probe_arena.py`, `test/runtime/test_gdn_state_paging.py`, `test/runtime/test_kimi_k3_kda.py`, `test/runtime/test_moe_ispp_padding.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1965 - perf(nemotron): trim launches and host time from Nemotron-3 Super serving

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1965
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/nemotron_h.py`, `python/tokenspeed/runtime/models/nemotron_h_nextn.py`, `test/runtime/test_nemotron_h.py`；关联提交 `45db70ffef47`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+932/-110，可读 patch 1589 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/nemotron_h.py` modified +34/-8 (42 lines); hunks: -44,6 +44,10; -76,6 +80,7; symbols: __init__, input_fp8_scale, forward, _routed，涉及 `__init__, input_fp8_scale, forward`；`python/tokenspeed/runtime/models/nemotron_h_nextn.py` modified +2/-0 (2 lines); hunks: -123,6 +123,7 @@ def __init__(; -132,6 +133,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/test_nemotron_h.py` modified +34/-0 (34 lines); hunks: -709,6 +709,40 @@ def test_quantized_fc2_sees_the_reduced_latent_and_counts_o...; symbols: test_quantized_fc2_sees_the_reduced_latent_and_counts_once, test_router_and_shared_expert_run_beside_fc1_only_in_decode_graphs, record，涉及 `test_quantized_fc2_sees_the_reduced_latent_and_counts_once, test_router_and_shared_expert_run_beside_fc1_only_in_decode_graphs, record`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/nemotron_h.py` modified +34/-8 (42 lines); hunks: -44,6 +44,10; -76,6 +80,7; symbols: __init__, input_fp8_scale, forward, _routed
  - `python/tokenspeed/runtime/models/nemotron_h_nextn.py` modified +2/-0 (2 lines); hunks: -123,6 +123,7 @@ def __init__(; -132,6 +133,7 @@ def __init__(; symbols: __init__
  - `test/runtime/test_nemotron_h.py` modified +34/-0 (34 lines); hunks: -709,6 +709,40 @@ def test_quantized_fc2_sees_the_reduced_latent_and_counts_o...; symbols: test_quantized_fc2_sees_the_reduced_latent_and_counts_once, test_router_and_shared_expert_run_beside_fc1_only_in_decode_graphs, record
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/nemotron_h.py
@@ -44,6 +44,10 @@
+from tokenspeed.runtime.execution.forward_step import (
+    get_is_capture_mode,
+    get_is_cuda_graph_phase,
+)
@@ -76,6 +80,7 @@
+from tokenspeed.runtime.utils.cuda_stream import StreamFork
diff -- python/tokenspeed/runtime/models/nemotron_h_nextn.py
@@ -123,6 +123,7 @@ def __init__(
+        alt_stream = torch.cuda.Stream()
@@ -132,6 +133,7 @@ def __init__(
+                alt_stream,
diff -- test/runtime/test_nemotron_h.py
@@ -709,6 +709,40 @@ def test_quantized_fc2_sees_the_reduced_latent_and_counts_once(
+@pytest.mark.parametrize("graph_phase,capture", [(False, False), (True, True)])
+def test_router_and_shared_expert_run_beside_fc1_only_in_decode_graphs(
+    monkeypatch: pytest.MonkeyPatch, graph_phase: bool, capture: bool
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/nemotron_h.py` modified +34/-8; `python/tokenspeed/runtime/models/nemotron_h_nextn.py` modified +2/-0
  - tests: `test/runtime/test_nemotron_h.py` modified +34/-0
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_gdn_qkv_split_fused.py`, `test/runtime/test_gdn_state_paging.py`, `test/runtime/test_nemotron_h.py`, `tokenspeed-kernel/test/nvidia/ops/gemm/test_fp8_skinny_m1.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1968 - feat(spec): draft trees on Nemotron-H Mamba2 targets

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1968
- 状态/时间: merged / 2026-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_nemotron_h.py`；关联提交 `7389f2adc772`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+450/-78，可读 patch 995 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_nemotron_h.py` modified +43/-5 (48 lines); hunks: -238,6 +238,7 @@ def _backend(; -259,6 +260,7 @@ def _backend(; symbols: _backend, _super_attn_config, _super_cache_recipe，涉及 `_backend, _super_attn_config, _super_cache_recipe`；`python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +42/-27 (69 lines); hunks: -160,8 +160,7 @@ def __init__(; -433,10 +432,13 @@ def decode_window_locations(self) -> torch.Tensor:; symbols: __init__, decode_window_locations, _decode_window_of, extend_span_locations，涉及 `__init__, decode_window_locations, _decode_window_of`；`python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +7/-3 (10 lines); hunks: -462,6 +462,9 @@ def __init__(self, config: AttnConfig, spec: SoftmaxAttnConf...; -762,12 +765,13 @@ def _ensure_verify_scratch(self, bs: int, draft_token_num:...; symbols: __init__, _ensure_verify_scratch, bind_tree_verify，涉及 `__init__, _ensure_verify_scratch, bind_tree_verify`；`python/tokenspeed/runtime/layers/attention/backends/state/mamba2.py` modified +1/-5 (6 lines); hunks: -38,7 +38,6; -226,15 +225,12 @@ def _verify_scan(; symbols: _verify_scan, tree_support, _replay_commit，涉及 `_verify_scan, tree_support, _replay_commit`。
- 代码 diff 细节:
  - `test/runtime/test_nemotron_h.py` modified +43/-5 (48 lines); hunks: -238,6 +238,7 @@ def _backend(; -259,6 +260,7 @@ def _backend(; symbols: _backend, _super_attn_config, _super_cache_recipe
  - `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +42/-27 (69 lines); hunks: -160,8 +160,7 @@ def __init__(; -433,10 +432,13 @@ def decode_window_locations(self) -> torch.Tensor:; symbols: __init__, decode_window_locations, _decode_window_of, extend_span_locations
  - `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +7/-3 (10 lines); hunks: -462,6 +462,9 @@ def __init__(self, config: AttnConfig, spec: SoftmaxAttnConf...; -762,12 +765,13 @@ def _ensure_verify_scratch(self, bs: int, draft_token_num:...; symbols: __init__, _ensure_verify_scratch, bind_tree_verify
  - `python/tokenspeed/runtime/layers/attention/backends/state/mamba2.py` modified +1/-5 (6 lines); hunks: -38,7 +38,6; -226,15 +225,12 @@ def _verify_scan(; symbols: _verify_scan, tree_support, _replay_commit
  - `python/tokenspeed/runtime/layers/attention/configs/linear_attn.py` modified +4/-0 (4 lines); hunks: -30,6 +30,7; -66,6 +67,8 @@ class LinearAttnConfig(AttnComponentSpec):; symbols: LinearAttnConfig, __post_init__, Mamba2Config, generate
- 关键代码摘录:

```diff
diff -- test/runtime/test_nemotron_h.py
@@ -238,6 +238,7 @@ def _backend(
+    draft_tree: bool = False,
@@ -259,6 +260,7 @@ def _backend(
+        draft_tree=draft_tree,
@@ -458,7 +460,9 @@ def _super_attn_config(tp: int, kv_dtype: torch.dtype, *, is_draft: bool, device
-def _super_cache_recipe(tp: int, kv_dtype: torch.dtype, *, draft_tokens: int):
+def _super_cache_recipe(
diff -- python/tokenspeed/runtime/layers/attention/backends/paged/router.py
@@ -160,8 +160,7 @@ def __init__(
-        self._tree_window_addresses: torch.Tensor | None = None
-        self._tree_window_row_bytes: int | None = None
+        self._tree_window_rows: dict[str, tuple[torch.Tensor, int]] = {}
@@ -433,10 +432,13 @@ def decode_window_locations(self) -> torch.Tensor:
+        return self._decode_window_of(self.group_ids[self._draft_history_index()])
+    def _decode_window_of(self, gid: str) -> torch.Tensor:
diff -- python/tokenspeed/runtime/layers/attention/backends/state/mamba.py
@@ -462,6 +462,9 @@ def __init__(self, config: AttnConfig, spec: SoftmaxAttnConfig):
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_nemotron_h.py` modified +43/-5
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +42/-27; `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +7/-3; `python/tokenspeed/runtime/layers/attention/backends/state/mamba2.py` modified +1/-5; `python/tokenspeed/runtime/layers/attention/configs/linear_attn.py` modified +4/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen35.py` modified +2/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mamba2/triton.py` modified +48/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_nemotron_h.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2177 - feat(nemotron-h): serve Nemotron-3 Nano's plain MoE

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2177
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/nemotron_h.py`, `test/runtime/test_nemotron_h.py`；关联提交 `f7c93e0c5c4a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+140/-43，可读 patch 369 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/nemotron_h.py` modified +40/-30 (70 lines); hunks: -18,7 +18,7; -556,14 +556,15 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward, NemotronHMoE, __init__，涉及 `forward, NemotronHMoE, __init__`；`test/runtime/test_nemotron_h.py` modified +42/-0 (42 lines); hunks: -108,6 +108,18 @@ def test_mamba2_component_maps_ssd_geometry_onto_the_linear...; -723,6 +735,36 @@ def test_quantized_fc2_sees_the_reduced_latent_and_counts_o...; symbols: test_mamba2_component_maps_ssd_geometry_onto_the_linear_fields, test_mamba2_component_reads_a_1e30_dt_bound_as_unbounded, test_non_gated_expert_plan_loads_up_proj_as_all_of_w13, test_quantized_fc2_sees_the_reduced_latent_and_counts_once，涉及 `test_mamba2_component_maps_ssd_geometry_onto_the_linear_fields, test_mamba2_component_reads_a_1e30_dt_bound_as_unbounded, test_non_gated_expert_plan_loads_up_proj_as_all_of_w13`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/nemotron_h.py` modified +40/-30 (70 lines); hunks: -18,7 +18,7; -556,14 +556,15 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward, NemotronHMoE, __init__
  - `test/runtime/test_nemotron_h.py` modified +42/-0 (42 lines); hunks: -108,6 +108,18 @@ def test_mamba2_component_maps_ssd_geometry_onto_the_linear...; -723,6 +735,36 @@ def test_quantized_fc2_sees_the_reduced_latent_and_counts_o...; symbols: test_mamba2_component_maps_ssd_geometry_onto_the_linear_fields, test_mamba2_component_reads_a_1e30_dt_bound_as_unbounded, test_non_gated_expert_plan_loads_up_proj_as_all_of_w13, test_quantized_fc2_sees_the_reduced_latent_and_counts_once
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/nemotron_h.py
@@ -18,7 +18,7 @@
-"""Inference-only Nemotron-H: Mamba2, NoPE attention and latent MoE blocks.
+"""Inference-only Nemotron-H: Mamba2, NoPE attention and MoE blocks.
@@ -556,14 +556,15 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-    """Latent MoE: routed experts run in a narrower latent space.
-    ``fc1_latent_proj`` maps the input to the latent width, the squared-ReLU
-    experts run there, ``fc2_latent_proj`` maps back, and the shared expert
diff -- test/runtime/test_nemotron_h.py
@@ -108,6 +108,18 @@ def test_mamba2_component_maps_ssd_geometry_onto_the_linear_fields():
+def test_mamba2_component_reads_a_1e30_dt_bound_as_unbounded():
+    config = _config(time_step_limit=(0.0, 1e30))
+    model_config = SimpleNamespace(hf_text_config=config)
+    server_args = SimpleNamespace(
+        mapping=SimpleNamespace(linear_attn=SimpleNamespace(tp_size=1))
+    )
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/nemotron_h.py` modified +40/-30
  - tests: `test/runtime/test_nemotron_h.py` modified +42/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_nemotron_h.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2228 - feat(models): Nemotron-H Omni with C-RADIO vision and Parakeet audio

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2228
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/nemotron_omni_config.py`, `python/tokenspeed/runtime/models/nemotron_omni.py`, `test/runtime/models/test_nemotron_omni.py`；关联提交 `15d26bb7d719`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1518/-0，可读 patch 1572 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_nemotron_omni.py` added +467/-0 (467 lines); hunks: -0,0 +1,467; symbols: _radio_config, _radio, _reference_vit, _reference_position，涉及 `_radio_config, _radio, _reference_vit`；`python/tokenspeed/runtime/models/nemotron_omni.py` added +337/-0 (337 lines); hunks: -0,0 +1,337; symbols: NemotronOmniProjector, __init__, forward, load_weight，涉及 `NemotronOmniProjector, __init__, forward`；`python/tokenspeed/runtime/configs/nemotron_omni_config.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: RadioVisionConfig, __init__, vit_dims, hidden_size，涉及 `RadioVisionConfig, __init__, vit_dims`。
- 代码 diff 细节:
  - `test/runtime/models/test_nemotron_omni.py` added +467/-0 (467 lines); hunks: -0,0 +1,467; symbols: _radio_config, _radio, _reference_vit, _reference_position
  - `python/tokenspeed/runtime/models/nemotron_omni.py` added +337/-0 (337 lines); hunks: -0,0 +1,337; symbols: NemotronOmniProjector, __init__, forward, load_weight
  - `python/tokenspeed/runtime/configs/nemotron_omni_config.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: RadioVisionConfig, __init__, vit_dims, hidden_size
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_nemotron_omni.py
@@ -0,0 +1,467 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/nemotron_omni.py
@@ -0,0 +1,337 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/configs/nemotron_omni_config.py
@@ -0,0 +1,249 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_nemotron_omni.py` added +467/-0
  - runtime: `python/tokenspeed/runtime/models/nemotron_omni.py` added +337/-0; `python/tokenspeed/runtime/configs/nemotron_omni_config.py` added +249/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_nemotron_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2234 - fix(models): Nemotron-H Omni encoders follow their checkpoint layer settings

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2234
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/nemotron_omni_config.py`, `python/tokenspeed/runtime/models/nemotron_omni.py`, `test/runtime/models/test_nemotron_omni.py`；关联提交 `67e449e053a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+146/-11，可读 patch 289 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_nemotron_omni.py` modified +76/-2 (78 lines); hunks: -51,6 +51,9; -59,7 +62,10; symbols: test_radio_video_runs_tubelets_in_bounded_passes_bit_for_bit, test_config_round_trips_through_its_dict, test_config_refuses_a_sound_config_without_the_encoder_shape, test_encoders_honor_or_refuse_settings_they_do_not_implement，涉及 `test_radio_video_runs_tubelets_in_bounded_passes_bit_for_bit, test_config_round_trips_through_its_dict, test_config_refuses_a_sound_config_without_the_encoder_shape`；`python/tokenspeed/runtime/configs/nemotron_omni_config.py` modified +54/-5 (59 lines); hunks: -42,6 +42,14; -58,6 +66,12 @@ def __init__(; symbols: RadioVisionConfig, __init__, image_patch_budget, final_norm，涉及 `RadioVisionConfig, __init__, image_patch_budget`；`python/tokenspeed/runtime/models/nemotron_omni.py` modified +5/-1 (6 lines); hunks: -72,6 +72,8; -313,7 +315,9 @@ def _route_encoder_weights(; symbols: _route_encoder_weights，涉及 `_route_encoder_weights`。
- 代码 diff 细节:
  - `test/runtime/models/test_nemotron_omni.py` modified +76/-2 (78 lines); hunks: -51,6 +51,9; -59,7 +62,10; symbols: test_radio_video_runs_tubelets_in_bounded_passes_bit_for_bit, test_config_round_trips_through_its_dict, test_config_refuses_a_sound_config_without_the_encoder_shape, test_encoders_honor_or_refuse_settings_they_do_not_implement
  - `python/tokenspeed/runtime/configs/nemotron_omni_config.py` modified +54/-5 (59 lines); hunks: -42,6 +42,14; -58,6 +66,12 @@ def __init__(; symbols: RadioVisionConfig, __init__, image_patch_budget, final_norm
  - `python/tokenspeed/runtime/models/nemotron_omni.py` modified +5/-1 (6 lines); hunks: -72,6 +72,8; -313,7 +315,9 @@ def _route_encoder_weights(; symbols: _route_encoder_weights
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_nemotron_omni.py
@@ -51,6 +51,9 @@
+from transformers.models.parakeet.modeling_parakeet import (  # noqa: E402
+    ParakeetEncoderRelPositionalEncoding,
+)
@@ -59,7 +62,10 @@
-from tokenspeed.runtime.models.parakeet import ParakeetEncoder  # noqa: E402
+from tokenspeed.runtime.models.parakeet import (  # noqa: E402
diff -- python/tokenspeed/runtime/configs/nemotron_omni_config.py
@@ -42,6 +42,14 @@
+# RADIO ``args`` layer settings the encoder implements; a checkpoint may only repeat these values.
+_RADIO_FIXED_ARGS = {
+    "hidden_act": "gelu",
+    "qkv_bias": True,
+    "qk_normalization": False,
+    "norm_type": "layer_norm",
diff -- python/tokenspeed/runtime/models/nemotron_omni.py
@@ -72,6 +72,8 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_nemotron_omni.py` modified +76/-2
  - runtime: `python/tokenspeed/runtime/configs/nemotron_omni_config.py` modified +54/-5; `python/tokenspeed/runtime/models/nemotron_omni.py` modified +5/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_nemotron_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2452 - feat(nemotron_h): the MTP head follows the checkpoint's quantization

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2452
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/nemotron_h_nextn.py`, `test/runtime/test_nemotron_h.py`；关联提交 `ccb949abe5e6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+83/-10，可读 patch 172 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/nemotron_h_nextn.py` modified +18/-8 (26 lines); hunks: -23,8 +23,9; -92,7 +93,7 @@ def __init__(; symbols: __init__, get_hot_token_id，涉及 `__init__, get_hot_token_id`；`test/runtime/test_nemotron_h.py` modified +48/-0 (48 lines); hunks: -811,6 +811,54 @@ def test_mtp_head_refuses_patterns_its_narrowing_cannot_ser...; symbols: test_mtp_head_refuses_patterns_its_narrowing_cannot_serve, test_mtp_head_follows_the_checkpoint_quantization, test_mtp_head_shares_the_target_head_module, test_static_fp8_scale_names_only_per_tensor_static_linears，涉及 `test_mtp_head_refuses_patterns_its_narrowing_cannot_serve, test_mtp_head_follows_the_checkpoint_quantization, test_mtp_head_shares_the_target_head_module`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/nemotron_h_nextn.py` modified +18/-8 (26 lines); hunks: -23,8 +23,9; -92,7 +93,7 @@ def __init__(; symbols: __init__, get_hot_token_id
  - `test/runtime/test_nemotron_h.py` modified +48/-0 (48 lines); hunks: -811,6 +811,54 @@ def test_mtp_head_refuses_patterns_its_narrowing_cannot_ser...; symbols: test_mtp_head_refuses_patterns_its_narrowing_cannot_serve, test_mtp_head_follows_the_checkpoint_quantization, test_mtp_head_shares_the_target_head_module, test_static_fp8_scale_names_only_per_tensor_static_linears
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/nemotron_h_nextn.py
@@ -23,8 +23,9 @@
-``final_layernorm``. Embedding and LM head are the target's. The checkpoint
-keeps the whole MTP subtree in BF16, so it is built without quantization.
+``final_layernorm``. Embedding and LM head are the target's. The head follows
+the checkpoint's quantization, and stays in BF16 when nothing under ``mtp.`` is
+quantized.
@@ -92,7 +93,7 @@ def __init__(
diff -- test/runtime/test_nemotron_h.py
@@ -811,6 +811,54 @@ def test_mtp_head_refuses_patterns_its_narrowing_cannot_serve(blocks: list[str])
+@pytest.mark.parametrize("mtp_quantized", [False, True])
+def test_mtp_head_follows_the_checkpoint_quantization(mtp_quantized: bool):
+    """Nemotron 3 Super's export names no MTP module and left the head in BF16;
+    a later export quantizes its experts."""
+    from tokenspeed.runtime.distributed.mapping import Mapping
+    from tokenspeed.runtime.layers.quantization.modelopt_mixed import (
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/nemotron_h_nextn.py` modified +18/-8
  - tests: `test/runtime/test_nemotron_h.py` modified +48/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_nemotron_h.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2488 - feat(models): Nemotron 3.5 Super VL, with its MTP head as the draft

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2488
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/nemotron_omni_config.py`, `python/tokenspeed/runtime/models/nemotron_omni.py`, `test/runtime/models/test_nemotron_omni.py`；关联提交 `cf7127c20a54`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+306/-18，可读 patch 530 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_nemotron_omni.py` modified +142/-2 (144 lines); hunks: -267,6 +267,46 @@ def test_config_round_trips_through_its_dict():; -343,7 +383,7 @@ def test_projector_is_norm_linear_squared_relu_linear():; symbols: test_config_round_trips_through_its_dict, test_config_reads_a_transformers_format_radio_config, test_config_refuses_a_sound_config_without_the_encoder_shape, test_projector_is_norm_linear_squared_relu_linear，涉及 `test_config_round_trips_through_its_dict, test_config_reads_a_transformers_format_radio_config, test_config_refuses_a_sound_config_without_the_encoder_shape`；`python/tokenspeed/runtime/configs/nemotron_omni_config.py` modified +79/-11 (90 lines); hunks: -21,10 +21,10; -50,6 +50,20; symbols: RadioVisionConfig, __init__, shape_from_args, vit_dims，涉及 `RadioVisionConfig, __init__, shape_from_args`；`python/tokenspeed/runtime/models/nemotron_omni.py` modified +78/-5 (83 lines); hunks: -51,6 +51,7; -66,18 +67,31; symbols: _language_model_names, NemotronOmniProjector, __init__, pad_input_ids，涉及 `_language_model_names, NemotronOmniProjector, __init__`。
- 代码 diff 细节:
  - `test/runtime/models/test_nemotron_omni.py` modified +142/-2 (144 lines); hunks: -267,6 +267,46 @@ def test_config_round_trips_through_its_dict():; -343,7 +383,7 @@ def test_projector_is_norm_linear_squared_relu_linear():; symbols: test_config_round_trips_through_its_dict, test_config_reads_a_transformers_format_radio_config, test_config_refuses_a_sound_config_without_the_encoder_shape, test_projector_is_norm_linear_squared_relu_linear
  - `python/tokenspeed/runtime/configs/nemotron_omni_config.py` modified +79/-11 (90 lines); hunks: -21,10 +21,10; -50,6 +50,20; symbols: RadioVisionConfig, __init__, shape_from_args, vit_dims
  - `python/tokenspeed/runtime/models/nemotron_omni.py` modified +78/-5 (83 lines); hunks: -51,6 +51,7; -66,18 +67,31; symbols: _language_model_names, NemotronOmniProjector, __init__, pad_input_ids
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_nemotron_omni.py
@@ -267,6 +267,46 @@ def test_config_round_trips_through_its_dict():
+def test_config_reads_a_transformers_format_radio_config():
+    # The ViT shape stated beside args, no args.model_norm, and an MTP language model.
+    vision = {
+        "args": {
+            "model": "vit_huge_patch16_224",
+            "cls_token_per_teacher": True,
diff -- python/tokenspeed/runtime/configs/nemotron_omni_config.py
@@ -21,10 +21,10 @@
-The checkpoint ``config.json`` (``model_type: NemotronH_Nano_Omni_Reasoning_V3``)
-loads unmodified: ``llm_config`` becomes TokenSpeed's ``NemotronHConfig`` as
-``text_config``, and the text-model attributes generic engine code reads are
-forwarded to it.
+The checkpoint ``config.json`` (``model_type`` ``NemotronH_Nano_Omni_Reasoning_V3``
+or ``nemotron_h_omni``) loads unmodified: ``llm_config`` becomes TokenSpeed's
diff -- python/tokenspeed/runtime/models/nemotron_omni.py
@@ -51,6 +51,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_nemotron_omni.py` modified +142/-2
  - runtime: `python/tokenspeed/runtime/configs/nemotron_omni_config.py` modified +79/-11; `python/tokenspeed/runtime/models/nemotron_omni.py` modified +78/-5
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_nemotron_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
