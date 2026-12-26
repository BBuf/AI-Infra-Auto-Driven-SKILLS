# TensorRT-LLM Cosmos 3 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `examples/models/core/cosmos3/README.md` | [#17746](https://github.com/NVIDIA/TensorRT-LLM/pull/17746) |
| `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml` | [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476), [#20007](https://github.com/NVIDIA/TensorRT-LLM/pull/20007) |
| `examples/visual_gen/configs/cosmos3-nano-1gpu.yaml` | [#14824](https://github.com/NVIDIA/TensorRT-LLM/pull/14824), [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827) |
| `examples/visual_gen/configs/cosmos3-nano-sim-1gpu.yaml` | [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `examples/visual_gen/configs/cosmos3-super-4gpu-hopper.yaml` | [#17746](https://github.com/NVIDIA/TensorRT-LLM/pull/17746) |
| `examples/visual_gen/configs/cosmos3-super-4gpu.yaml` | [#14824](https://github.com/NVIDIA/TensorRT-LLM/pull/14824), [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#17746](https://github.com/NVIDIA/TensorRT-LLM/pull/17746) |
| `examples/visual_gen/configs/cosmos3-t2i-1gpu.yaml` | [#16563](https://github.com/NVIDIA/TensorRT-LLM/pull/16563) |
| `examples/visual_gen/configs/cosmos3_t2v_bf16_gb200_nvl72.yaml` | [#15420](https://github.com/NVIDIA/TensorRT-LLM/pull/15420) |
| `examples/visual_gen/models/cosmos3/README.md` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155), [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394), [#16563](https://github.com/NVIDIA/TensorRT-LLM/pull/16563), [#16690](https://github.com/NVIDIA/TensorRT-LLM/pull/16690), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476), [#17746](https://github.com/NVIDIA/TensorRT-LLM/pull/17746), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#19504](https://github.com/NVIDIA/TensorRT-LLM/pull/19504), [#20007](https://github.com/NVIDIA/TensorRT-LLM/pull/20007), ... (17 total) |
| `examples/visual_gen/models/cosmos3/cosmos3.py` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155), [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394), [#16690](https://github.com/NVIDIA/TensorRT-LLM/pull/16690), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476), [#17493](https://github.com/NVIDIA/TensorRT-LLM/pull/17493), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#17523](https://github.com/NVIDIA/TensorRT-LLM/pull/17523) |
| `examples/visual_gen/models/cosmos3/generate_bouncing_ball_control.py` | [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394) |
| `examples/visual_gen/models/cosmos3/prompts/action_edge_policy_droid.json` | [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463) |
| `examples/visual_gen/models/cosmos3/prompts/action_forward_dynamics.json` | [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463) |
| `examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json` | [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#18632](https://github.com/NVIDIA/TensorRT-LLM/pull/18632) |
| `examples/visual_gen/models/cosmos3/prompts/action_policy.json` | [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463) |
| `examples/visual_gen/models/cosmos3/prompts/i2v.json` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827) |
| `examples/visual_gen/models/cosmos3/prompts/t2av.json` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827) |
| `examples/visual_gen/models/cosmos3/prompts/t2i.json` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827) |
| `examples/visual_gen/models/cosmos3/prompts/t2v.json` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827) |
| `examples/visual_gen/models/cosmos3/prompts/v2v.json` | [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155) |
| `tensorrt_llm/_torch/configs/cosmos3.py` | [#15117](https://github.com/NVIDIA/TensorRT-LLM/pull/15117), [#20307](https://github.com/NVIDIA/TensorRT-LLM/pull/20307) |
| `tensorrt_llm/_torch/configs/cosmos3_edge.py` | [#20307](https://github.com/NVIDIA/TensorRT-LLM/pull/20307) |
| `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_edge_weight_mapper.py` | [#20307](https://github.com/NVIDIA/TensorRT-LLM/pull/20307) |
| `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` | [#15117](https://github.com/NVIDIA/TensorRT-LLM/pull/15117), [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703) |
| `tensorrt_llm/_torch/models/modeling_cosmos3.py` | [#15117](https://github.com/NVIDIA/TensorRT-LLM/pull/15117), [#18464](https://github.com/NVIDIA/TensorRT-LLM/pull/18464), [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802), [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334), [#22831](https://github.com/NVIDIA/TensorRT-LLM/pull/22831) |
| `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` | [#20307](https://github.com/NVIDIA/TensorRT-LLM/pull/20307), [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802), [#20932](https://github.com/NVIDIA/TensorRT-LLM/pull/20932), [#21052](https://github.com/NVIDIA/TensorRT-LLM/pull/21052), [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333), [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334), [#22635](https://github.com/NVIDIA/TensorRT-LLM/pull/22635), [#22831](https://github.com/NVIDIA/TensorRT-LLM/pull/22831), [#24431](https://github.com/NVIDIA/TensorRT-LLM/pull/24431) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/__init__.py` | [#14012](https://github.com/NVIDIA/TensorRT-LLM/pull/14012), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` | [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/checkpoint_keys.py` | [#21572](https://github.com/NVIDIA/TensorRT-LLM/pull/21572) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` | [#14012](https://github.com/NVIDIA/TensorRT-LLM/pull/14012), [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155), [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394), [#16563](https://github.com/NVIDIA/TensorRT-LLM/pull/16563), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#17493](https://github.com/NVIDIA/TensorRT-LLM/pull/17493), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907), ... (13 total) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/frame_packing.py` | [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py` | [#14012](https://github.com/NVIDIA/TensorRT-LLM/pull/14012), [#19504](https://github.com/NVIDIA/TensorRT-LLM/pull/19504) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/modules.py` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` | [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17523](https://github.com/NVIDIA/TensorRT-LLM/pull/17523) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/overrides.py` | [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py` | [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` | [#14012](https://github.com/NVIDIA/TensorRT-LLM/pull/14012), [#14095](https://github.com/NVIDIA/TensorRT-LLM/pull/14095), [#14687](https://github.com/NVIDIA/TensorRT-LLM/pull/14687), [#14733](https://github.com/NVIDIA/TensorRT-LLM/pull/14733), [#14824](https://github.com/NVIDIA/TensorRT-LLM/pull/14824), [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#14956](https://github.com/NVIDIA/TensorRT-LLM/pull/14956), [#15093](https://github.com/NVIDIA/TensorRT-LLM/pull/15093), [#15417](https://github.com/NVIDIA/TensorRT-LLM/pull/15417), [#15545](https://github.com/NVIDIA/TensorRT-LLM/pull/15545), [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155), [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394), ... (32 total) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py` | [#20707](https://github.com/NVIDIA/TensorRT-LLM/pull/20707), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907), [#24176](https://github.com/NVIDIA/TensorRT-LLM/pull/24176) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` | [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155), [#16563](https://github.com/NVIDIA/TensorRT-LLM/pull/16563), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907), [#24431](https://github.com/NVIDIA/TensorRT-LLM/pull/24431) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/sound_tokenizer.py` | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/step_precision.py` | [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` | [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368) |
| `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` | [#13944](https://github.com/NVIDIA/TensorRT-LLM/pull/13944), [#14012](https://github.com/NVIDIA/TensorRT-LLM/pull/14012), [#14095](https://github.com/NVIDIA/TensorRT-LLM/pull/14095), [#14687](https://github.com/NVIDIA/TensorRT-LLM/pull/14687), [#14824](https://github.com/NVIDIA/TensorRT-LLM/pull/14824), [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#14956](https://github.com/NVIDIA/TensorRT-LLM/pull/14956), [#14961](https://github.com/NVIDIA/TensorRT-LLM/pull/14961), [#15417](https://github.com/NVIDIA/TensorRT-LLM/pull/15417), [#15545](https://github.com/NVIDIA/TensorRT-LLM/pull/15545), [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394), [#16563](https://github.com/NVIDIA/TensorRT-LLM/pull/16563), ... (32 total) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json` | [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17780](https://github.com/NVIDIA/TensorRT-LLM/pull/17780), [#18550](https://github.com/NVIDIA/TensorRT-LLM/pull/18550) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json` | [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17780](https://github.com/NVIDIA/TensorRT-LLM/pull/17780), [#18550](https://github.com/NVIDIA/TensorRT-LLM/pull/18550) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json` | [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17780](https://github.com/NVIDIA/TensorRT-LLM/pull/17780), [#18550](https://github.com/NVIDIA/TensorRT-LLM/pull/18550) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_i2v_4step_lpips_golden_video.json` | [#16690](https://github.com/NVIDIA/TensorRT-LLM/pull/16690) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` | [#16683](https://github.com/NVIDIA/TensorRT-LLM/pull/16683), [#19237](https://github.com/NVIDIA/TensorRT-LLM/pull/19237), [#22526](https://github.com/NVIDIA/TensorRT-LLM/pull/22526), [#23680](https://github.com/NVIDIA/TensorRT-LLM/pull/23680) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json` | [#15564](https://github.com/NVIDIA/TensorRT-LLM/pull/15564), [#17780](https://github.com/NVIDIA/TensorRT-LLM/pull/17780), [#18550](https://github.com/NVIDIA/TensorRT-LLM/pull/18550) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json` | [#15564](https://github.com/NVIDIA/TensorRT-LLM/pull/15564), [#17780](https://github.com/NVIDIA/TensorRT-LLM/pull/17780), [#18550](https://github.com/NVIDIA/TensorRT-LLM/pull/18550) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json` | [#17780](https://github.com/NVIDIA/TensorRT-LLM/pull/17780), [#18550](https://github.com/NVIDIA/TensorRT-LLM/pull/18550) |
| `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` | [#19237](https://github.com/NVIDIA/TensorRT-LLM/pull/19237), [#22526](https://github.com/NVIDIA/TensorRT-LLM/pull/22526), [#23680](https://github.com/NVIDIA/TensorRT-LLM/pull/23680) |
| `tests/integration/defs/examples/visual_gen/test_data/cosmos3_v2v_lpips_reference.mp4` | [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155) |
| `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` | [#16683](https://github.com/NVIDIA/TensorRT-LLM/pull/16683), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476), [#17780](https://github.com/NVIDIA/TensorRT-LLM/pull/17780), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#18550](https://github.com/NVIDIA/TensorRT-LLM/pull/18550), [#18745](https://github.com/NVIDIA/TensorRT-LLM/pull/18745), [#19054](https://github.com/NVIDIA/TensorRT-LLM/pull/19054), [#19259](https://github.com/NVIDIA/TensorRT-LLM/pull/19259), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#21572](https://github.com/NVIDIA/TensorRT-LLM/pull/21572), [#22120](https://github.com/NVIDIA/TensorRT-LLM/pull/22120), ... (14 total) |
| `tests/unittest/_torch/modeling/_cosmos3_test_utils.py` | [#23666](https://github.com/NVIDIA/TensorRT-LLM/pull/23666) |
| `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` | [#15117](https://github.com/NVIDIA/TensorRT-LLM/pull/15117), [#18464](https://github.com/NVIDIA/TensorRT-LLM/pull/18464), [#22026](https://github.com/NVIDIA/TensorRT-LLM/pull/22026), [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630), [#23666](https://github.com/NVIDIA/TensorRT-LLM/pull/23666) |
| `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` | [#19694](https://github.com/NVIDIA/TensorRT-LLM/pull/19694), [#20307](https://github.com/NVIDIA/TensorRT-LLM/pull/20307), [#20391](https://github.com/NVIDIA/TensorRT-LLM/pull/20391), [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333), [#22831](https://github.com/NVIDIA/TensorRT-LLM/pull/22831), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630), [#23666](https://github.com/NVIDIA/TensorRT-LLM/pull/23666) |
| `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py` | [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#19097](https://github.com/NVIDIA/TensorRT-LLM/pull/19097), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) |
| `tests/unittest/_torch/visual_gen/cosmos3_fixtures.py` | [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_sim_ulysses.py` | [#20707](https://github.com/NVIDIA/TensorRT-LLM/pull/20707), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` | [#14824](https://github.com/NVIDIA/TensorRT-LLM/pull/14824), [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#14961](https://github.com/NVIDIA/TensorRT-LLM/pull/14961), [#15417](https://github.com/NVIDIA/TensorRT-LLM/pull/15417), [#15786](https://github.com/NVIDIA/TensorRT-LLM/pull/15786), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#17884](https://github.com/NVIDIA/TensorRT-LLM/pull/17884), [#18705](https://github.com/NVIDIA/TensorRT-LLM/pull/18705), [#19054](https://github.com/NVIDIA/TensorRT-LLM/pull/19054), [#20007](https://github.com/NVIDIA/TensorRT-LLM/pull/20007), [#20203](https://github.com/NVIDIA/TensorRT-LLM/pull/20203), ... (19 total) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_action.py` | [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` | [#14095](https://github.com/NVIDIA/TensorRT-LLM/pull/14095), [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155), [#16563](https://github.com/NVIDIA/TensorRT-LLM/pull/16563), [#16690](https://github.com/NVIDIA/TensorRT-LLM/pull/16690), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17212](https://github.com/NVIDIA/TensorRT-LLM/pull/17212), [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907), ... (14 total) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` | [#14095](https://github.com/NVIDIA/TensorRT-LLM/pull/14095), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#18733](https://github.com/NVIDIA/TensorRT-LLM/pull/18733), [#19054](https://github.com/NVIDIA/TensorRT-LLM/pull/19054), [#19097](https://github.com/NVIDIA/TensorRT-LLM/pull/19097), [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#21572](https://github.com/NVIDIA/TensorRT-LLM/pull/21572), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_edge_fp8_manifest.py` | [#21572](https://github.com/NVIDIA/TensorRT-LLM/pull/21572) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_example_prompts.py` | [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#21702](https://github.com/NVIDIA/TensorRT-LLM/pull/21702), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py` | [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476), [#20007](https://github.com/NVIDIA/TensorRT-LLM/pull/20007), [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630), [#23849](https://github.com/NVIDIA/TensorRT-LLM/pull/23849) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_frame_packing.py` | [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_guardrails.py` | [#19504](https://github.com/NVIDIA/TensorRT-LLM/pull/19504) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_parameter_resolver.py` | [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` | [#14095](https://github.com/NVIDIA/TensorRT-LLM/pull/14095), [#14824](https://github.com/NVIDIA/TensorRT-LLM/pull/14824), [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827), [#15170](https://github.com/NVIDIA/TensorRT-LLM/pull/15170), [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155), [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394), [#16563](https://github.com/NVIDIA/TensorRT-LLM/pull/16563), [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773), [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325), [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476), [#17493](https://github.com/NVIDIA/TensorRT-LLM/pull/17493), [#17510](https://github.com/NVIDIA/TensorRT-LLM/pull/17510), ... (20 total) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_seacache.py` | [#21288](https://github.com/NVIDIA/TensorRT-LLM/pull/21288) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_sigma_grid.py` | [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py` | [#20707](https://github.com/NVIDIA/TensorRT-LLM/pull/20707), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907), [#24176](https://github.com/NVIDIA/TensorRT-LLM/pull/24176), [#24552](https://github.com/NVIDIA/TensorRT-LLM/pull/24552) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_sim_transformer.py` | [#20707](https://github.com/NVIDIA/TensorRT-LLM/pull/20707), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_step_precision.py` | [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_step_precision_component.py` | [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` | [#14095](https://github.com/NVIDIA/TensorRT-LLM/pull/14095), [#19054](https://github.com/NVIDIA/TensorRT-LLM/pull/19054) |
| `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` | [#14095](https://github.com/NVIDIA/TensorRT-LLM/pull/14095), [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394), [#17493](https://github.com/NVIDIA/TensorRT-LLM/pull/17493), [#18705](https://github.com/NVIDIA/TensorRT-LLM/pull/18705), [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984), [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368), [#22120](https://github.com/NVIDIA/TensorRT-LLM/pull/22120), [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) |
| ... | 6 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f) on 2026-12-26
- Git-traced PRs: 90
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 90
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-05-28 | [#14012](https://github.com/NVIDIA/TensorRT-LLM/pull/14012) | merged | [TRTLLM-11410][feat] MoT World Model Support | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py` |
| 2026-06-03 | [#13944](https://github.com/NVIDIA/TensorRT-LLM/pull/13944) | merged | [None][feat] VisualGen: Attention2D + Ulysses & Multi-GPU LPIPS Evals | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` |
| 2026-06-05 | [#14824](https://github.com/NVIDIA/TensorRT-LLM/pull/14824) | merged | [TRTLLM-11410][feat] Cosmos3 Support | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `examples/visual_gen/configs/cosmos3-nano-1gpu.yaml`, `examples/visual_gen/configs/cosmos3-super-4gpu.yaml` |
| 2026-06-09 | [#14956](https://github.com/NVIDIA/TensorRT-LLM/pull/14956) | merged | [None][refactor] split VisualGen pipeline and model configs | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` |
| 2026-06-09 | [#15093](https://github.com/NVIDIA/TensorRT-LLM/pull/15093) | merged | [TRTLLM-13302][feat] Register NVIDIA Wan2.2-T2V quantized checkpoints | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` |
| 2026-06-10 | [#14733](https://github.com/NVIDIA/TensorRT-LLM/pull/14733) | merged | [TRTLLM-12491][feat] Align VisualGen serve request schema with VisualGenParams | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` |
| 2026-06-11 | [#14961](https://github.com/NVIDIA/TensorRT-LLM/pull/14961) | merged | [None][feat] enable GQA and cross-attention for attn2d | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-06-17 | [#14687](https://github.com/NVIDIA/TensorRT-LLM/pull/14687) | merged | [None][refactor] Refactor Skip Softmax Attention Interface | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` |
| 2026-06-17 | [#15259](https://github.com/NVIDIA/TensorRT-LLM/pull/15259) | merged | [None][ci] tighten VisualGen CBTS routing | `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`, `tensorrt_llm/bench/benchmark/visual_gen.py`, `tensorrt_llm/commands/utils.py` |
| 2026-06-24 | [#15170](https://github.com/NVIDIA/TensorRT-LLM/pull/15170) | merged | [None][test] fix Cosmos3 tests after VisualGen config split | `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` |
| 2026-06-24 | [#15545](https://github.com/NVIDIA/TensorRT-LLM/pull/15545) | merged | [None][fix] Fix passing scaled timestep to time_embedder in Cosmos3 | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` |
| 2026-06-29 | [#15564](https://github.com/NVIDIA/TensorRT-LLM/pull/15564) | merged | [None][test] Enable single-GPU LPIPS CI protection for VisualGen models | `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json` |
| 2026-06-30 | [#15117](https://github.com/NVIDIA/TensorRT-LLM/pull/15117) | merged | [None][feat] Cosmos3 reasoner only support | `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tensorrt_llm/_torch/configs/cosmos3.py`, `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` |
| 2026-07-01 | [#15786](https://github.com/NVIDIA/TensorRT-LLM/pull/15786) | merged | [TRTLLM-12955][fix] use get_free_port_in_ci to avoid binding to a port in use | `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-07-01 | [#15420](https://github.com/NVIDIA/TensorRT-LLM/pull/15420) | merged | [None][doc] add VisualGen MGMN NVL72 tech blog | `examples/visual_gen/configs/cosmos3_t2v_bf16_gb200_nvl72.yaml` |
| 2026-07-02 | [#14827](https://github.com/NVIDIA/TensorRT-LLM/pull/14827) | merged | [TRTLLM-13120][feat] Cosmos3 Audio Output Support | `tensorrt_llm/_torch/visual_gen/models/cosmos3/sound_tokenizer.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/modules.py` |
| 2026-07-07 | [#15417](https://github.com/NVIDIA/TensorRT-LLM/pull/15417) | merged | [None][refactor] Refine Skip Softmax follow-ups | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` |
| 2026-07-30 | [#16563](https://github.com/NVIDIA/TensorRT-LLM/pull/16563) | merged | [None][feat] Support the DMD2-distilled Cosmos3-Super-Text2Image-4Step checkpoint | `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `examples/visual_gen/configs/cosmos3-t2i-1gpu.yaml` |
| 2026-07-31 | [#16690](https://github.com/NVIDIA/TensorRT-LLM/pull/16690) | merged | [None][feat] Support the DMD2-distilled Cosmos3 4-step image-to-video checkpoint | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `examples/visual_gen/models/cosmos3/README.md` |
| 2026-08-03 | [#17212](https://github.com/NVIDIA/TensorRT-LLM/pull/17212) | merged | [https://nvbugs/6550708][fix] initialize profiler in Cosmos3 test fixture | `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` |
| 2026-08-03 | [#16155](https://github.com/NVIDIA/TensorRT-LLM/pull/16155) | merged | [None][feat] Cosmos3 video-to-video (V2V) generation | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` |
| 2026-08-05 | [#16683](https://github.com/NVIDIA/TensorRT-LLM/pull/16683) | merged | [TRTLLM-14557][test] Add single-device visual-gen feature accuracy regression tests | `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` |
| 2026-08-11 | [#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773) | merged | [None][feat] Add Cosmos3-Edge (Nemotron-dense) support | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` |
| 2026-08-19 | [#17510](https://github.com/NVIDIA/TensorRT-LLM/pull/17510) | merged | [None][fix] Fix Cosmos3 CUDA event crash when text guardrail blocks prompt | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` |
| 2026-08-19 | [#17698](https://github.com/NVIDIA/TensorRT-LLM/pull/17698) | merged | [TRTLLM-15403][fix] VisualGen: warn when a requested attention backend silently falls back to VANILLA | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` |
| 2026-08-19 | [#17523](https://github.com/NVIDIA/TensorRT-LLM/pull/17523) | merged | [None][fix] Reword Cosmos3 negative prompt terms that trip the guardrail blocklist | `examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` |
| 2026-08-21 | [#17780](https://github.com/NVIDIA/TensorRT-LLM/pull/17780) | merged | [https://nvbugs/6418815][test] Pin fp32-matmul precision in VisualGen LPIPS tests and re-baseline Cosmos3 goldens | `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json` |
| 2026-08-22 | [#16394](https://github.com/NVIDIA/TensorRT-LLM/pull/16394) | merged | [TRTLLM-14268][feat] Cosmos3 Transfer (control-video conditioning) | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` |
| 2026-08-26 | [#17555](https://github.com/NVIDIA/TensorRT-LLM/pull/17555) | merged | [None][perf] use native Wan VAE for Cosmos3 | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` |
| 2026-08-28 | [#17325](https://github.com/NVIDIA/TensorRT-LLM/pull/17325) | merged | [None][feat] Cosmos3 action generation | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` |
| 2026-08-31 | [#14095](https://github.com/NVIDIA/TensorRT-LLM/pull/14095) | merged | [TRTLLM-11412][feat] Add offloading support for visual_gen | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` |
| 2026-09-01 | [#18464](https://github.com/NVIDIA/TensorRT-LLM/pull/18464) | merged | [https://nvbugs/6699646][fix] Preserve prepared Cosmos3 video frames | `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` |
| 2026-09-03 | [#17493](https://github.com/NVIDIA/TensorRT-LLM/pull/17493) | merged | [TRTLLM-15277][feat] BREAKING: Redesign VisualGen reference inputs and server-to-worker IPC | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `examples/visual_gen/models/cosmos3/cosmos3.py` |
| 2026-09-03 | [#16847](https://github.com/NVIDIA/TensorRT-LLM/pull/16847) | merged | [TRTLLM-14616][feat] add VisualGen fp8 row-wise quant + autotuner | `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`, `tensorrt_llm/_torch/visual_gen/models/ltx2/pipeline_ltx2_two_stages.py`, `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_vectorization_utils.cuh` |
| 2026-09-03 | [#18550](https://github.com/NVIDIA/TensorRT-LLM/pull/18550) | merged | [https://nvbugs/6655359][test] Shrink the Cosmos3-Nano T2V LPIPS gate to 9 frames, relax T2V/V2V thresholds, and unwaive | `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json` |
| 2026-09-04 | [#17884](https://github.com/NVIDIA/TensorRT-LLM/pull/17884) | merged | [None][test] Declarative extra import path for test sources | `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tensorrt_llm/_torch/auto_deploy/custom_ops/fused_moe/benchmark_routing.py` |
| 2026-09-05 | [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968) | merged | [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` |
| 2026-09-05 | [#18463](https://github.com/NVIDIA/TensorRT-LLM/pull/18463) | merged | [None][feat] Add Cosmos3 Edge Policy DROID support | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` |
| 2026-09-08 | [#18745](https://github.com/NVIDIA/TensorRT-LLM/pull/18745) | merged | [https://nvbugs/6721560][fix] Read the conditioning image in the three stale callers… | `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` |
| 2026-09-09 | [#18477](https://github.com/NVIDIA/TensorRT-LLM/pull/18477) | merged | [TRTLLM-14645][fix] VisualGen: cross-hardware CPU RNG for pipeline noise | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` |
| 2026-09-12 | [#18733](https://github.com/NVIDIA/TensorRT-LLM/pull/18733) | merged | [TRTLLM-16194][feat] Add MiniMax H3 support | `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`, `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py`, `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` |
| 2026-09-13 | [#18632](https://github.com/NVIDIA/TensorRT-LLM/pull/18632) | merged | [TRTLLM-16122][feat] Refine VisualGen serve benching | `examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json`, `tensorrt_llm/serve/scripts/benchmark_visual_gen.py`, `tensorrt_llm/serve/scripts/BENCHMARKING_VISUAL_GEN.md` |
| 2026-09-15 | [#19054](https://github.com/NVIDIA/TensorRT-LLM/pull/19054) | merged | [TRTLLM-16326][test] Fail VisualGen tests on missing checkpoints/deps | `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` |
| 2026-09-15 | [#18909](https://github.com/NVIDIA/TensorRT-LLM/pull/18909) | merged | [None][fix] Preserve caller-supplied Cosmos3 prompt metadata | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` |
| 2026-09-18 | [#19259](https://github.com/NVIDIA/TensorRT-LLM/pull/19259) | merged | [None][test] Enable Wan2.2 Rubin QA coverage and add Cosmos3 Super example | `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` |
| 2026-09-18 | [#19097](https://github.com/NVIDIA/TensorRT-LLM/pull/19097) | merged | [NVBUG-6762388][fix] enable Cosmos3 Edge Diffusers parity | `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`, `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py` |
| 2026-09-24 | [#19532](https://github.com/NVIDIA/TensorRT-LLM/pull/19532) | merged | [None][fix] Compute the Cosmos3 rotary table with a broadcast multiply, not a K=1 matmul | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` |
| 2026-10-01 | [#19504](https://github.com/NVIDIA/TensorRT-LLM/pull/19504) | merged | [None][fix] Cosmos3: pin cosmos_guardrail 0.3.2, fetch only the guardrail files it loads, fix the install hint | `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `examples/visual_gen/models/cosmos3/README.md` |
| 2026-10-02 | [#18705](https://github.com/NVIDIA/TensorRT-LLM/pull/18705) | merged | [https://nvbugs/6720547][fix] Exclude padded Cosmos3 text from sequence-parallel attention | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-10-03 | [#17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476) | merged | [None][feat] Load static FP8 Cosmos3 Nano/Super checkpoints without re-quantizing them | `tensorrt_llm/_torch/visual_gen/models/cosmos3/step_precision.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` |
| 2026-10-09 | [#19237](https://github.com/NVIDIA/TensorRT-LLM/pull/19237) | merged | [None][feat] Split VisualGen LPIPS golden media by model family and refresh goldens | `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` |
| 2026-10-13 | [#20203](https://github.com/NVIDIA/TensorRT-LLM/pull/20203) | merged | [https://nvbugs/6908030][test] Use IPv4 loopback for VisualGen test rendezvous | `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-10-14 | [#20214](https://github.com/NVIDIA/TensorRT-LLM/pull/20214) | merged | [TRTLLM-15864][chore] Consolidate the VisualGen attention domain under _torch/visual_gen/attention/ | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-10-15 | [#20239](https://github.com/NVIDIA/TensorRT-LLM/pull/20239) | merged | [None][infra] Reuse rank processes across visual_gen multi-GPU tests | `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-10-22 | [#20007](https://github.com/NVIDIA/TensorRT-LLM/pull/20007) | merged | [None][feat] Run static FP8 Cosmos3 with TP/Ulysses/CFG and support the FP8 4-step distilled checkpoints | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml` |
| 2026-10-23 | [#20307](https://github.com/NVIDIA/TensorRT-LLM/pull/20307) | merged | [None][feat] Add Cosmos3-Edge Reasoner support | `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tensorrt_llm/_torch/configs/cosmos3_edge.py`, `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_edge_weight_mapper.py` |
| 2026-10-26 | [#20391](https://github.com/NVIDIA/TensorRT-LLM/pull/20391) | merged | [TRTLLM-14477][refactor] unify multimodal request data and item metadata | `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`, `tensorrt_llm/inputs/multimodal.py`, `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` |
| 2026-10-27 | [#20932](https://github.com/NVIDIA/TensorRT-LLM/pull/20932) | merged | [None][perf] Qwen: one-launch vision RoPE and batched mRoPE prep | `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` |
| 2026-10-28 | [#21171](https://github.com/NVIDIA/TensorRT-LLM/pull/21171) | merged | [https://nvbugs/7004398][doc] Fix VisualGen example commands and feature matrix | `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/serve/README.md`, `examples/visual_gen/README.md` |
| 2026-11-06 | [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703) | merged | [TRTLLM-16725][refactor] BREAKING: Use a string enum for checkpoint formats and simplify checkpoint I/O helpers | `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` |
| 2026-11-09 | [#20984](https://github.com/NVIDIA/TensorRT-LLM/pull/20984) | merged | [None][feat] Add Cosmos3 per-request sigma grid selection | `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `examples/visual_gen/models/cosmos3/README.md` |
| 2026-11-13 | [#21288](https://github.com/NVIDIA/TensorRT-LLM/pull/21288) | merged | [None][feat] Add SeaCache step caching for Cosmos3 | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_seacache.py` |
| 2026-11-13 | [#21572](https://github.com/NVIDIA/TensorRT-LLM/pull/21572) | merged | [None][feat] Load nvidia/Cosmos3-Edge-FP8 with its W8A8/W8A16 step policy | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/checkpoint_keys.py`, `examples/visual_gen/models/cosmos3/README.md` |
| 2026-11-16 | [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802) | merged | [None][feat] Let users choose the attention backend for each multimodal encoder | `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tensorrt_llm/_torch/models/modeling_cosmos3.py` |
| 2026-11-16 | [#21702](https://github.com/NVIDIA/TensorRT-LLM/pull/21702) | merged | [TRTLLM-15161][test] Mark speculative, modeling and visual_gen unit tests cpu_only (batches #5, #7, #10, #15, #16, #17, #18) | `tests/unittest/_torch/visual_gen/test_cosmos3_example_prompts.py` |
| 2026-11-20 | [#21368](https://github.com/NVIDIA/TensorRT-LLM/pull/21368) | merged | [None][refactor] Cosmos3: resolve checkpoint and request settings through one parameter resolver | `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` |
| 2026-11-25 | [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334) | merged | [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs | `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` |
| 2026-11-27 | [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333) | merged | [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests | `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` |
| 2026-11-29 | [#22026](https://github.com/NVIDIA/TensorRT-LLM/pull/22026) | merged | [None][test] Drop L0 entries that skip or never run and move the rest onto live stages. | `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` |
| 2026-11-30 | [#22120](https://github.com/NVIDIA/TensorRT-LLM/pull/22120) | merged | [None][feat] Add VisualGen layer and step quantization exclusions | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` |
| 2026-11-30 | [#17746](https://github.com/NVIDIA/TensorRT-LLM/pull/17746) | merged | [None][doc] Document Cosmos3 generator and Reasoner serving | `examples/models/core/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/configs/cosmos3-super-4gpu-hopper.yaml` |
| 2026-12-01 | [#21052](https://github.com/NVIDIA/TensorRT-LLM/pull/21052) | merged | [TRTLLM-13419][perf] Batch multimodal encoder inputs across requests | `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` |
| 2026-12-04 | [#19694](https://github.com/NVIDIA/TensorRT-LLM/pull/19694) | merged | [None][perf] Skip MoE padding in breakable prefill graphs | `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`, `tensorrt_llm/_torch/moe/fused_moe/moe_scheduler.py`, `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` |
| 2026-12-04 | [#22526](https://github.com/NVIDIA/TensorRT-LLM/pull/22526) | merged | [None][test] Refresh NVFP4 goldens and unwaive tests | `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` |
| 2026-12-09 | [#22635](https://github.com/NVIDIA/TensorRT-LLM/pull/22635) | merged | [TRTLLM-18000][feat] Accept precomputed prompt_embeds on the PyTorch backend | `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` |
| 2026-12-12 | [#23666](https://github.com/NVIDIA/TensorRT-LLM/pull/23666) | merged | [None][test] Remove outdated and orphaned PyTorch modeling unit tests | `tests/unittest/_torch/modeling/_cosmos3_test_utils.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` |
| 2026-12-13 | [#22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907) | merged | [None][feat] Add Cosmos3 Nano Sim Bimanual: chunked causal video generation driven by an action trajectory | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` |
| 2026-12-13 | [#23750](https://github.com/NVIDIA/TensorRT-LLM/pull/23750) | merged | [None][feat] separate Q/KV length, grouped K/V heads, and cross-attention routing for DeCo-Attention | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-12-14 | [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) | merged | [None][test] Enable Pyrefly missing-attribute checks in tests | `tests/unittest/_torch/visual_gen/test_cosmos3_sigma_grid.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_sim_transformer.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` |
| 2026-12-16 | [#20707](https://github.com/NVIDIA/TensorRT-LLM/pull/20707) | merged | [None][chore] VisualGen: windowed paged K/V cache for causal video rollouts | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_sim_transformer.py` |
| 2026-12-17 | [#23680](https://github.com/NVIDIA/TensorRT-LLM/pull/23680) | merged | [None][fix] Adjust VisualGen LPIPS thresholds and prune dynamic quant tests | `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` |
| 2026-12-17 | [#22831](https://github.com/NVIDIA/TensorRT-LLM/pull/22831) | merged | [#20141][fix] Share one video frame plan between the loader and the model processor | `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` |
| 2026-12-17 | [#23849](https://github.com/NVIDIA/TensorRT-LLM/pull/23849) | merged | [None][feat] MoT shared attention enablement for DeCo-Attention via key ordering | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py` |
| 2026-12-18 | [#24176](https://github.com/NVIDIA/TensorRT-LLM/pull/24176) | merged | [None][feat] VisualGen: per-request MP4 encoder settings and JSON work-log lines | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py` |
| 2026-12-18 | [#24023](https://github.com/NVIDIA/TensorRT-LLM/pull/24023) | merged | [None][feat] Cross-attention in DeCo-Attention with valid key and query lengths and key token tags | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-12-19 | [#22788](https://github.com/NVIDIA/TensorRT-LLM/pull/22788) | merged | [None][perf] VisualGen: Overlap Ulysses exchanges with head-group attention | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |
| 2026-12-21 | [#24120](https://github.com/NVIDIA/TensorRT-LLM/pull/24120) | merged | [None][test] Reduce VisualGen pre-merge setup and focus parallel video checks | `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` |
| 2026-12-22 | [#24552](https://github.com/NVIDIA/TensorRT-LLM/pull/24552) | merged | [https://nvbugs/6859087][fix] Validate parallel VAE resolutions on every rank | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py` |
| 2026-12-23 | [#24431](https://github.com/NVIDIA/TensorRT-LLM/pull/24431) | merged | [None][fix] Resolve Pyrefly diagnostics in production Python code | `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` |
| 2026-12-24 | [#24180](https://github.com/NVIDIA/TensorRT-LLM/pull/24180) | merged | [None][feat] Require per-modality sampling tags for DeCo-Attention | `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` |

## Per-PR Diff Audit Cards

### PR #14012 - [TRTLLM-11410][feat] MoT World Model Support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14012
- Status/date: merged / 2026-05-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/__init__.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; associated commits `5c896cd13b3c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1946/-2, 2008 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` added +1159/-0 (1159 lines); hunks: -0,0 +1,1159; symbols: Qwen3VLTextRMSNorm, __init__, post_load_weights, forward, touching `Qwen3VLTextRMSNorm, __init__, post_load_weights`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` added +625/-0 (625 lines); hunks: -0,0 +1,625; symbols: Cosmos3OmniMoTPipeline, __init__, _init_transformer, load_weights, touching `Cosmos3OmniMoTPipeline, __init__, _init_transformer`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: download_guardrail_checkpoint, check_video_safety, touching `download_guardrail_checkpoint, check_video_safety`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` added +59/-0 (59 lines); hunks: -0,0 +1,59.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` added +1159/-0 (1159 lines); hunks: -0,0 +1,1159; symbols: Qwen3VLTextRMSNorm, __init__, post_load_weights, forward
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` added +625/-0 (625 lines); hunks: -0,0 +1,625; symbols: Cosmos3OmniMoTPipeline, __init__, _init_transformer, load_weights
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: download_guardrail_checkpoint, check_video_safety
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` added +59/-0 (59 lines); hunks: -0,0 +1,59
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/__init__.py` added +18/-0 (18 lines); hunks: -0,0 +1,18
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -0,0 +1,1159 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -0,0 +1,625 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py
@@ -0,0 +1,67 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` added +1159/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` added +625/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py` added +67/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` added +59/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/__init__.py` added +18/-0; `tensorrt_llm/_torch/visual_gen/models/__init__.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13944 - [None][feat] VisualGen: Attention2D + Ulysses & Multi-GPU LPIPS Evals

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13944
- Status/date: merged / 2026-06-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; associated commits `b2bb0ad11372`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +1445/-831, 2787 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +2/-2 (4 lines); hunks: -226,7 +226,7 @@ def __init__(; -305,7 +305,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +2/-2 (4 lines); hunks: -226,7 +226,7 @@ def __init__(; -305,7 +305,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -226,7 +226,7 @@ def __init__(
-            enable_ulysses=False,
+            enable_sequence_parallel=False,
@@ -305,7 +305,7 @@ def __init__(
-            enable_ulysses=True,
+            enable_sequence_parallel=True,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14824 - [TRTLLM-11410][feat] Cosmos3 Support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14824
- Status/date: merged / 2026-06-05
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/cosmos3-nano-1gpu.yaml`, `examples/visual_gen/configs/cosmos3-super-4gpu.yaml`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` and 7 files; associated commits `73c824cc51a0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1384/-97, 1628 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +40/-84 (124 lines); hunks: -17,7 +17,6; -29,6 +28,7; symbols: __init__, forward_with_kv, forward, touching `__init__, forward_with_kv, forward`; `examples/visual_gen/configs/cosmos3-nano-1gpu.yaml` added +32/-0 (32 lines); hunks: -0,0 +1,32; `examples/visual_gen/configs/cosmos3-super-4gpu.yaml` added +31/-0 (31 lines); hunks: -0,0 +1,31; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +14/-2 (16 lines); hunks: -52,8 +52,16; -107,6 +115,10 @@ def load_standard_components(; symbols: Cosmos3OmniMoTPipeline, __init__, load_standard_components, touching `Cosmos3OmniMoTPipeline, __init__, load_standard_components`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +40/-84 (124 lines); hunks: -17,7 +17,6; -29,6 +28,7; symbols: __init__, forward_with_kv, forward
  - `examples/visual_gen/configs/cosmos3-nano-1gpu.yaml` added +32/-0 (32 lines); hunks: -0,0 +1,32
  - `examples/visual_gen/configs/cosmos3-super-4gpu.yaml` added +31/-0 (31 lines); hunks: -0,0 +1,31
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +14/-2 (16 lines); hunks: -52,8 +52,16; -107,6 +115,10 @@ def load_standard_components(; symbols: Cosmos3OmniMoTPipeline, __init__, load_standard_components
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` added +519/-0 (519 lines); hunks: -0,0 +1,519; symbols: _cleanup_mpi_env, init_distributed_worker, cleanup_distributed, _distributed_worker
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -17,7 +17,6 @@
-import torch.distributed as dist
@@ -29,6 +28,7 @@
+from tensorrt_llm._torch.visual_gen.utils import SequenceSharder
@@ -221,7 +221,7 @@ def __init__(
-            qk_norm=True,
+            qk_norm=False,
diff -- examples/visual_gen/configs/cosmos3-nano-1gpu.yaml
@@ -0,0 +1,32 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- examples/visual_gen/configs/cosmos3-super-4gpu.yaml
@@ -0,0 +1,31 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +40/-84; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +14/-2
  - docs: `examples/visual_gen/configs/cosmos3-nano-1gpu.yaml` added +32/-0; `examples/visual_gen/configs/cosmos3-super-4gpu.yaml` added +31/-0
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` added +519/-0; `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` added +317/-0; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` added +278/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14956 - [None][refactor] split VisualGen pipeline and model configs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14956
- Status/date: merged / 2026-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; associated commits `bfb45378de05`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +366/-190, 1561 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +3/-3 (6 lines); hunks: -63,12 +63,12; symbols: Cosmos3OmniMoTPipeline, __init__, _init_transformer, load_weights, touching `Cosmos3OmniMoTPipeline, __init__, _init_transformer`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +3/-3 (6 lines); hunks: -26,6 +26,7; -641,10 +642,9 @@ def forward(; symbols: forward, Cosmos3VFMTransformer, __init__, touching `forward, Cosmos3VFMTransformer, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +3/-3 (6 lines); hunks: -63,12 +63,12; symbols: Cosmos3OmniMoTPipeline, __init__, _init_transformer, load_weights
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +3/-3 (6 lines); hunks: -26,6 +26,7; -641,10 +642,9 @@ def forward(; symbols: forward, Cosmos3VFMTransformer, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -63,12 +63,12 @@
-    def __init__(self, model_config):
-        super().__init__(model_config)
+    def __init__(self, pipeline_config):
+        super().__init__(pipeline_config)
-        self.transformer = Cosmos3VFMTransformer(self.model_config)
+        self.transformer = Cosmos3VFMTransformer(self.pipeline_config.model_configs["transformer"])
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -26,6 +26,7 @@
+from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
@@ -641,10 +642,9 @@ def forward(
-class Cosmos3VFMTransformer(nn.Module):
+class Cosmos3VFMTransformer(BaseDiffusionModel):
-        super().__init__()
-        self.model_config = model_config
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +3/-3; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15093 - [TRTLLM-13302][feat] Register NVIDIA Wan2.2-T2V quantized checkpoints

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15093
- Status/date: merged / 2026-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; associated commits `d62085198c05`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +13/-5, 41 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-1 (2 lines); hunks: -57,8 +57,8.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-1 (2 lines); hunks: -57,8 +57,8
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -57,8 +57,8 @@
-        "nvidia/Cosmos3-Super-Text2Image",
+        "nvidia/Cosmos3-Super-Text2Image",
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14733 - [TRTLLM-12491][feat] Align VisualGen serve request schema with VisualGenParams

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14733
- Status/date: merged / 2026-06-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; associated commits `6db3233db8f7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +4010/-1173, 6486 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-1 (2 lines); hunks: -443,14 +443,14 @@ def _decode_latents(self, latents):; symbols: _decode_latents, forward, touching `_decode_latents, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-1 (2 lines); hunks: -443,14 +443,14 @@ def _decode_latents(self, latents):; symbols: _decode_latents, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -443,14 +443,14 @@ def _decode_latents(self, latents):
+        seed: int,
-        seed: int = 42,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14961 - [None][feat] enable GQA and cross-attention for attn2d

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14961
- Status/date: merged / 2026-06-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `54dec4f707c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +310/-49, 560 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +6/-5 (11 lines); hunks: -679,7 +679,7 @@ def __init__(self, model_config: DiffusionModelConfig):; -692,10 +692,11 @@ def __init__(self, model_config: DiffusionModelConfig):; symbols: __init__, touching `__init__`; `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +124/-3 (127 lines); hunks: -40,6 +40,22; -65,6 +81,17; symbols: _make_model_config, _build_ref_and_parallel, _logic_cosmos3_cfg_ulysses_vs_single_gpu, touching `_make_model_config, _build_ref_and_parallel, _logic_cosmos3_cfg_ulysses_vs_single_gpu`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +6/-5 (11 lines); hunks: -679,7 +679,7 @@ def __init__(self, model_config: DiffusionModelConfig):; -692,10 +692,11 @@ def __init__(self, model_config: DiffusionModelConfig):; symbols: __init__
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +124/-3 (127 lines); hunks: -40,6 +40,22; -65,6 +81,17; symbols: _make_model_config, _build_ref_and_parallel, _logic_cosmos3_cfg_ulysses_vs_single_gpu
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -679,7 +679,7 @@ def __init__(self, model_config: DiffusionModelConfig):
-        cp_size = vgm.cp_size if vgm else 1
+        ring_size = vgm.ring_size if vgm else 1
@@ -692,10 +692,11 @@ def __init__(self, model_config: DiffusionModelConfig):
-        if cp_size > 1:
-            # Context parallelism is not compatible with Cosmos3 cross-attention: its forward()
-            # TODO: Re-enable once Ring/Attn2D PRs with cross-attention support have landed.
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -40,6 +40,22 @@
+# Attention2D (attn2d) wraps the compute backend in Attention2DAttention, which
+# requires (a) an LSE-capable inner backend — only FA4, VANILLA does not support
+# LSE — and (b) the ``flash_attn_combine`` JIT kernel.  Detect both up front so the
+# attn2d tests skip cleanly when the kernels are not built (e.g. non-Blackwell CI).
+try:
+    from tensorrt_llm._torch.visual_gen.attention_backend.flash_attn4 import (
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +6/-5
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +124/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14687 - [None][refactor] Refactor Skip Softmax Attention Interface

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14687
- Status/date: merged / 2026-06-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; associated commits `9a081b8d6ba6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +3332/-2078, 7945 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +41/-10 (51 lines); hunks: -14,7 +14,7; -215,6 +215,7 @@ def __init__(; symbols: __init__, forward_with_kv, touching `__init__, forward_with_kv`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +7/-2 (9 lines); hunks: -572,7 +572,12 @@ def forward(; -581,7 +586,7 @@ def forward_fn(; symbols: forward, forward_fn, touching `forward, forward_fn`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +41/-10 (51 lines); hunks: -14,7 +14,7; -215,6 +215,7 @@ def __init__(; symbols: __init__, forward_with_kv
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +7/-2 (9 lines); hunks: -572,7 +572,12 @@ def forward(; -581,7 +586,7 @@ def forward_fn(; symbols: forward, forward_fn
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -14,7 +14,7 @@
-from typing import Tuple
+from typing import Optional, Tuple
@@ -215,6 +215,7 @@ def __init__(
+        module_name: Optional[str] = None,
@@ -227,6 +228,7 @@ def __init__(
+            module_name=module_name,
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -572,7 +572,12 @@ def forward(
-            latent_input, extra_stream_latents, timestep, encoder_hidden_states, extra_tensors
+            latent_input,
+            extra_stream_latents,
+            step_index,
+            timestep,
+            encoder_hidden_states,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +41/-10; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +7/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15259 - [None][ci] tighten VisualGen CBTS routing

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15259
- Status/date: merged / 2026-06-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; associated commits `d202244df2ff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +93/-106, 381 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +2/-2 (4 lines); hunks: -28,10 +28,10; `tensorrt_llm/bench/benchmark/visual_gen.py` modified +1/-1 (2 lines); hunks: -197,8 +197,8 @@ def visual_gen_command(; symbols: visual_gen_command, touching `visual_gen_command`; `tensorrt_llm/commands/utils.py` modified +1/-1 (2 lines); hunks: -7,8 +7,8.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +2/-2 (4 lines); hunks: -28,10 +28,10
  - `tensorrt_llm/bench/benchmark/visual_gen.py` modified +1/-1 (2 lines); hunks: -197,8 +197,8 @@ def visual_gen_command(; symbols: visual_gen_command
  - `tensorrt_llm/commands/utils.py` modified +1/-1 (2 lines); hunks: -7,8 +7,8
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py
@@ -28,10 +28,10 @@
-from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, VisualGenArgs
+from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
-from tensorrt_llm.visual_gen.args import TorchCompileConfig
+from tensorrt_llm.visual_gen.args import TorchCompileConfig, VisualGenArgs
diff -- tensorrt_llm/bench/benchmark/visual_gen.py
@@ -197,8 +197,8 @@ def visual_gen_command(
-    from tensorrt_llm._torch.visual_gen.config import VisualGenArgs
+    from tensorrt_llm.visual_gen.args import VisualGenArgs
diff -- tensorrt_llm/commands/utils.py
@@ -7,8 +7,8 @@
-from tensorrt_llm._torch.visual_gen.config import ParallelConfig
+from tensorrt_llm.visual_gen.args import ParallelConfig
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +2/-2
  - runtime: `tensorrt_llm/bench/benchmark/visual_gen.py` modified +1/-1; `tensorrt_llm/commands/utils.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15170 - [None][test] fix Cosmos3 tests after VisualGen config split

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15170
- Status/date: merged / 2026-06-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; associated commits `aeb169a6374d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +4/-12, 51 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +3/-3 (6 lines); hunks: -28,7 +28,7; -106,7 +106,7 @@ def _load_model_config(checkpoint_dir: str) -> DiffusionMode...; symbols: _load_model_config, _init_all_weights, test_load_fp8_quantization, touching `_load_model_config, _init_all_weights, test_load_fp8_quantization`; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +1/-1 (2 lines); hunks: -268,7 +268,7 @@ def test_fp8_load_and_t2v(self):; symbols: test_fp8_load_and_t2v, touching `test_fp8_load_and_t2v`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +3/-3 (6 lines); hunks: -28,7 +28,7; -106,7 +106,7 @@ def _load_model_config(checkpoint_dir: str) -> DiffusionMode...; symbols: _load_model_config, _init_all_weights, test_load_fp8_quantization
  - `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +1/-1 (2 lines); hunks: -268,7 +268,7 @@ def test_fp8_load_and_t2v(self):; symbols: test_fp8_load_and_t2v
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py
@@ -28,7 +28,7 @@
-from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
+from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
@@ -106,7 +106,7 @@ def _load_model_config(checkpoint_dir: str) -> DiffusionModelConfig:
-    return DiffusionModelConfig.from_pretrained(checkpoint_dir, args=args)
+    return DiffusionPipelineConfig.from_pretrained(checkpoint_dir, args=args).primary_model_config
@@ -295,7 +295,7 @@ def test_load_fp8_quantization(self, quant_algo: str):
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py
@@ -268,7 +268,7 @@ def test_fp8_load_and_t2v(self):
-            assert pipeline.model_config.quant_config.quant_algo is not None
+            assert pipeline.transformer.model_config.quant_config.quant_algo is not None
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +3/-3; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15545 - [None][fix] Fix passing scaled timestep to time_embedder in Cosmos3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15545
- Status/date: merged / 2026-06-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; associated commits `9e9137f31418`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +8/-4, 47 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +6/-3 (9 lines); hunks: -866,6 +866,7 @@ def forward(; -878,7 +879,9 @@ def forward(; symbols: forward, touching `forward`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-1 (3 lines); hunks: -586,7 +586,8 @@ def forward_fn(; symbols: forward_fn, touching `forward_fn`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +6/-3 (9 lines); hunks: -866,6 +866,7 @@ def forward(; -878,7 +879,9 @@ def forward(; symbols: forward
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-1 (3 lines); hunks: -586,7 +586,8 @@ def forward_fn(; symbols: forward_fn
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -866,6 +866,7 @@ def forward(
+        attention_timestep: Optional[torch.Tensor] = None,
@@ -878,7 +879,9 @@ def forward(
-            timestep: Normalized diffusion timestep in [0, 1], shape [B]
+            timestep: Raw scheduler diffusion timestep, shape [B]
+            attention_timestep: Normalized diffusion timestep in [0, 1], shape [B],
+                for attention backends that use timestep-dependent behavior.
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -586,7 +586,8 @@ def forward_fn(
-                timestep=timestep / self.scheduler.config.num_train_timesteps,
+                timestep=timestep,
+                attention_timestep=timestep / self.scheduler.config.num_train_timesteps,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +6/-3; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15564 - [None][test] Enable single-GPU LPIPS CI protection for VisualGen models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15564
- Status/date: merged / 2026-06-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json`; associated commits `863bc4ede938`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +303/-14, 423 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json` added +22/-0 (22 lines); hunks: -0,0 +1,22; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json` added +21/-0 (21 lines); hunks: -0,0 +1,21.
- Code diff details:
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json` added +22/-0 (22 lines); hunks: -0,0 +1,22
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json` added +21/-0 (21 lines); hunks: -0,0 +1,21
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json
@@ -0,0 +1,22 @@
+{
+  "video": "cosmos3_nano_t2v_lpips_golden_video.mp4",
+  "model": "Cosmos3-Nano",
+  "source": "TensorRT-LLM VisualGen",
+  "prompt": "A serene mountain landscape with snow-capped peaks and a flowing river",
+  "height": 720,
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json
@@ -0,0 +1,21 @@
+{
+  "image": "cosmos3_nano_t2i_lpips_golden.png",
+  "model": "Cosmos3-Nano",
+  "source": "TensorRT-LLM VisualGen",
+  "prompt": "A serene mountain landscape with snow-capped peaks and a flowing river",
+  "height": 720,
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json` added +22/-0; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json` added +21/-0
- Risk and verification: The selected diff files include tests in `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15117 - [None][feat] Cosmos3 reasoner only support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15117
- Status/date: merged / 2026-06-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/cosmos3.py`, `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`; associated commits `287465ac8800`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +640/-37, 885 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: _get_cosmos3_model_paths, Cosmos3Model, __init__, llm_checkpoint_dir, touching `_get_cosmos3_model_paths, Cosmos3Model, __init__`; `tensorrt_llm/_torch/configs/cosmos3.py` added +82/-0 (82 lines); hunks: -0,0 +1,82; symbols: Cosmos3Config, __post_init__, from_dict, from_pretrained, touching `Cosmos3Config, __post_init__, from_dict`; `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: Cosmos3HfWeightMapper, __init__, should_drop_checkpoint_key, preprocess_weights, touching `Cosmos3HfWeightMapper, __init__, should_drop_checkpoint_key`; `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: TestCosmos3, setUp, _load_trtllm_checkpoint_weights, setup_scenario, touching `TestCosmos3, setUp, _load_trtllm_checkpoint_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: _get_cosmos3_model_paths, Cosmos3Model, __init__, llm_checkpoint_dir
  - `tensorrt_llm/_torch/configs/cosmos3.py` added +82/-0 (82 lines); hunks: -0,0 +1,82; symbols: Cosmos3Config, __post_init__, from_dict, from_pretrained
  - `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: Cosmos3HfWeightMapper, __init__, should_drop_checkpoint_key, preprocess_weights
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: TestCosmos3, setUp, _load_trtllm_checkpoint_weights, setup_scenario
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3.py
@@ -0,0 +1,105 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+import os
+from typing import Dict, Tuple
+import safetensors.torch
+import torch
diff -- tensorrt_llm/_torch/configs/cosmos3.py
@@ -0,0 +1,82 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py
@@ -0,0 +1,67 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3.py` added +105/-0; `tensorrt_llm/_torch/configs/cosmos3.py` added +82/-0; `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` added +67/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` added +123/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15786 - [TRTLLM-12955][fix] use get_free_port_in_ci to avoid binding to a port in use

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15786
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `fb03f97e0efc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +407/-110, 918 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +16/-4 (20 lines); hunks: -24,6 +24,9; -33,7 +36,12; symbols: run_test_in_distributed, touching `run_test_in_distributed`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +16/-4 (20 lines); hunks: -24,6 +24,9; -33,7 +36,12; symbols: run_test_in_distributed
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -24,6 +24,9 @@
+    import sys
+    from pathlib import Path
@@ -33,7 +36,12 @@
-    from tensorrt_llm._utils import get_free_port
+    # Spawn distributed workers via a helper that retries with a fresh master
+    # port when the c10d rendezvous TCPStore loses the bind race (EADDRINUSE).
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +16/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15420 - [None][doc] add VisualGen MGMN NVL72 tech blog

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15420
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/cosmos3_t2v_bf16_gb200_nvl72.yaml`; associated commits `b8219bf37065`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +538/-0, 541 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/visual_gen/configs/cosmos3_t2v_bf16_gb200_nvl72.yaml` added +29/-0 (29 lines); hunks: -0,0 +1,29.
- Code diff details:
  - `examples/visual_gen/configs/cosmos3_t2v_bf16_gb200_nvl72.yaml` added +29/-0 (29 lines); hunks: -0,0 +1,29
- Key code excerpts:

```diff
diff -- examples/visual_gen/configs/cosmos3_t2v_bf16_gb200_nvl72.yaml
@@ -0,0 +1,29 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - docs: `examples/visual_gen/configs/cosmos3_t2v_bf16_gb200_nvl72.yaml` added +29/-0
- Risk and verification: The matched documentation or recipe is in `examples/visual_gen/configs/cosmos3_t2v_bf16_gb200_nvl72.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #14827 - [TRTLLM-13120][feat] Cosmos3 Audio Output Support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14827
- Status/date: merged / 2026-07-02
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/cosmos3-nano-1gpu.yaml`, `examples/visual_gen/configs/cosmos3-super-4gpu.yaml`, `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json` and 17 files; associated commits `f50ca53daedc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +2333/-274, 3261 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/sound_tokenizer.py` added +593/-0 (593 lines); hunks: -0,0 +1,593; symbols: _resolve_activation_name, _resolve_decoder_out_channels, _extract_decoder_state_dict, get_activation, touching `_resolve_activation_name, _resolve_decoder_out_channels, _extract_decoder_state_dict`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +323/-51 (374 lines); hunks: -13,6 +13,7; -30,25 +31,25; symbols: Cosmos3OmniMoTPipeline, __init__, _init_transformer, load_weights, touching `Cosmos3OmniMoTPipeline, __init__, _init_transformer`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/modules.py` added +242/-0 (242 lines); hunks: -0,0 +1,242; symbols: SnakeBeta, __init__, forward, WNConv1d, touching `SnakeBeta, __init__, forward`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +206/-29 (235 lines); hunks: -14,6 +14,7; -58,6 +59,23 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, TransformerOutput, compute_mrope_position_ids_text, touching `forward, TransformerOutput, compute_mrope_position_ids_text`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/sound_tokenizer.py` added +593/-0 (593 lines); hunks: -0,0 +1,593; symbols: _resolve_activation_name, _resolve_decoder_out_channels, _extract_decoder_state_dict, get_activation
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +323/-51 (374 lines); hunks: -13,6 +13,7; -30,25 +31,25; symbols: Cosmos3OmniMoTPipeline, __init__, _init_transformer, load_weights
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/modules.py` added +242/-0 (242 lines); hunks: -0,0 +1,242; symbols: SnakeBeta, __init__, forward, WNConv1d
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +206/-29 (235 lines); hunks: -14,6 +14,7; -58,6 +59,23 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, TransformerOutput, compute_mrope_position_ids_text
  - `examples/visual_gen/models/cosmos3/cosmos3.py` added +207/-0 (207 lines); hunks: -0,0 +1,207; symbols: _resolve_path, load_prompt_file, resolve_prompt_and_options, main
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/sound_tokenizer.py
@@ -0,0 +1,593 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -13,6 +13,7 @@
+import json
@@ -30,25 +31,25 @@
+from tensorrt_llm.inputs.utils import load_image
-from .defaults import COSMOS3_720P_PARAMS, COSMOS3_EXTRA_SPECS
+from .defaults import COSMOS3_720P_PARAMS, COSMOS3_EXTRA_SPECS, COSMOS3_T2I_PARAMS
+from .sound_tokenizer import LatentAutoEncoderV2
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/modules.py
@@ -0,0 +1,242 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/sound_tokenizer.py` added +593/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +323/-51; `tensorrt_llm/_torch/visual_gen/models/cosmos3/modules.py` added +242/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +206/-29; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +24/-1
  - docs: `examples/visual_gen/models/cosmos3/cosmos3.py` added +207/-0; `examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json` added +108/-0; `examples/visual_gen/models/cosmos3/README.md` added +77/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/sound_tokenizer.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/modules.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15417 - [None][refactor] Refine Skip Softmax follow-ups

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15417
- Status/date: merged / 2026-07-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; associated commits `9fc59fb0e139`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +188/-168, 952 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +12/-8 (20 lines); hunks: -972,7 +972,7 @@ def forward(; -986,9 +986,9 @@ def forward(; symbols: forward, touching `forward`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-2 (4 lines); hunks: -818,8 +818,8 @@ def forward_fn(; symbols: forward_fn, touching `forward_fn`; `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +19/-9 (28 lines); hunks: -73,6 +73,7 @@ def _checkpoint(env_var: str, default_name: str) -> str:; -216,7 +217,8 @@ def test_sanity_forward(self, cosmos3_model_config):; symbols: _checkpoint, test_sanity_forward, test_reset_cache, test_sanity_forward_i2v_mask, touching `_checkpoint, test_sanity_forward, test_reset_cache`; `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +5/-2 (7 lines); hunks: -108,6 +108,7; -387,7 +388,8 @@ def _forward(model: Cosmos3VFMTransformer, device: torch.dev...; symbols: _forward, _forward_with_audio, touching `_forward, _forward_with_audio`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +12/-8 (20 lines); hunks: -972,7 +972,7 @@ def forward(; -986,9 +986,9 @@ def forward(; symbols: forward
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-2 (4 lines); hunks: -818,8 +818,8 @@ def forward_fn(; symbols: forward_fn
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +19/-9 (28 lines); hunks: -73,6 +73,7 @@ def _checkpoint(env_var: str, default_name: str) -> str:; -216,7 +217,8 @@ def test_sanity_forward(self, cosmos3_model_config):; symbols: _checkpoint, test_sanity_forward, test_reset_cache, test_sanity_forward_i2v_mask
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +5/-2 (7 lines); hunks: -108,6 +108,7; -387,7 +388,8 @@ def _forward(model: Cosmos3VFMTransformer, device: torch.dev...; symbols: _forward, _forward_with_audio
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -972,7 +972,7 @@ def forward(
-        attention_timestep: Optional[torch.Tensor] = None,
+        raw_timestep: Optional[torch.Tensor] = None,
@@ -986,9 +986,9 @@ def forward(
-            timestep: Raw scheduler diffusion timestep, shape [B]
-            attention_timestep: Normalized diffusion timestep in [0, 1], shape [B],
-                for attention backends that use timestep-dependent behavior.
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -818,8 +818,8 @@ def forward_fn(
-                timestep=timestep,
-                attention_timestep=timestep / self.scheduler.config.num_train_timesteps,
+                timestep=timestep / self.scheduler.config.num_train_timesteps,
+                raw_timestep=timestep,
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py
@@ -73,6 +73,7 @@ def _checkpoint(env_var: str, default_name: str) -> str:
+_NUM_TRAIN_TIMESTEPS = 1000.0
@@ -216,7 +217,8 @@ def test_sanity_forward(self, cosmos3_model_config):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +12/-8; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-2
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +19/-9; `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +5/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16563 - [None][feat] Support the DMD2-distilled Cosmos3-Super-Text2Image-4Step checkpoint

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16563
- Status/date: merged / 2026-07-30
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/cosmos3-t2i-1gpu.yaml`, `examples/visual_gen/models/cosmos3/README.md`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` and 9 files; associated commits `78ab4e71cef5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +1147/-94, 1541 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` added +248/-0 (248 lines); hunks: -0,0 +1,248; symbols: _config_get, _resolve_distilled_sigmas, load_scheduler, the, touching `_config_get, _resolve_distilled_sigmas, load_scheduler`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +78/-74 (152 lines); hunks: -21,7 +21,7; -34,8 +34,14; symbols: __init__, load_standard_components, comes, _set_flow_shift, touching `__init__, load_standard_components, comes`; `examples/visual_gen/configs/cosmos3-t2i-1gpu.yaml` added +30/-0 (30 lines); hunks: -0,0 +1,30; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +23/-2 (25 lines); hunks: -15,7 +15,7; -34,6 +34,27; symbols: apply_pretrained_config_compat_defaults, Qwen3VLTextRMSNorm, __init__, forward, touching `apply_pretrained_config_compat_defaults, Qwen3VLTextRMSNorm, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` added +248/-0 (248 lines); hunks: -0,0 +1,248; symbols: _config_get, _resolve_distilled_sigmas, load_scheduler, the
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +78/-74 (152 lines); hunks: -21,7 +21,7; -34,8 +34,14; symbols: __init__, load_standard_components, comes, _set_flow_shift
  - `examples/visual_gen/configs/cosmos3-t2i-1gpu.yaml` added +30/-0 (30 lines); hunks: -0,0 +1,30
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +23/-2 (25 lines); hunks: -15,7 +15,7; -34,6 +34,27; symbols: apply_pretrained_config_compat_defaults, Qwen3VLTextRMSNorm, __init__, forward
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +13/-4 (17 lines); hunks: -35,10 +35,7; -48,6 +45,18
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py
@@ -0,0 +1,248 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -21,7 +21,7 @@
-from diffusers import AutoencoderKLWan, UniPCMultistepScheduler
+from diffusers import AutoencoderKLWan
@@ -34,8 +34,14 @@
-from .defaults import COSMOS3_720P_PARAMS, COSMOS3_EXTRA_SPECS, COSMOS3_T2I_PARAMS
+from .defaults import (
+    COSMOS3_720P_PARAMS,
diff -- examples/visual_gen/configs/cosmos3-t2i-1gpu.yaml
@@ -0,0 +1,30 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` added +248/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +78/-74; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +23/-2; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +13/-4
  - docs: `examples/visual_gen/configs/cosmos3-t2i-1gpu.yaml` added +30/-0; `examples/visual_gen/models/cosmos3/README.md` modified +10/-0
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` added +601/-0; `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +40/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16690 - [None][feat] Support the DMD2-distilled Cosmos3 4-step image-to-video checkpoint

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16690
- Status/date: merged / 2026-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_i2v_4step_lpips_golden_video.json`, `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` and 6 files; associated commits `066bab170a4d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +715/-30, 947 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +66/-12 (78 lines); hunks: -65,6 +65,7; -78,6 +79,7 @@ def __init__(self, pipeline_config):; symbols: __init__, load_standard_components, default_generation_params, extra_param_specs, touching `__init__, load_standard_components, default_generation_params`; `examples/visual_gen/models/cosmos3/cosmos3.py` modified +9/-2 (11 lines); hunks: -136,7 +136,13 @@ def main():; -181,7 +187,8 @@ def main():; symbols: main, touching `main`; `examples/visual_gen/models/cosmos3/README.md` modified +9/-0 (9 lines); hunks: -14,6 +14,7 @@ Pass the Hub ID or local path via `--model`:; -80,6 +81,14 @@ python cosmos3.py --model nvidia/Cosmos3-Super-Text2Image-4St...; `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +357/-14 (371 lines); hunks: -83,6 +83,7 @@ def _bare_pipeline(**attrs) -> Cosmos3OmniMoTPipeline:; -464,27 +465,34 @@ def test_forward_rejects_explicit_mismatch(self, bad_kwargs):; symbols: _bare_pipeline, test_forward_rejects_explicit_mismatch, test_distilled_rejects_image_conditioning, test_image_conditioning_passes_validation, touching `_bare_pipeline, test_forward_rejects_explicit_mismatch, test_distilled_rejects_image_conditioning`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +66/-12 (78 lines); hunks: -65,6 +65,7; -78,6 +79,7 @@ def __init__(self, pipeline_config):; symbols: __init__, load_standard_components, default_generation_params, extra_param_specs
  - `examples/visual_gen/models/cosmos3/cosmos3.py` modified +9/-2 (11 lines); hunks: -136,7 +136,13 @@ def main():; -181,7 +187,8 @@ def main():; symbols: main
  - `examples/visual_gen/models/cosmos3/README.md` modified +9/-0 (9 lines); hunks: -14,6 +14,7 @@ Pass the Hub ID or local path via `--model`:; -80,6 +81,14 @@ python cosmos3.py --model nvidia/Cosmos3-Super-Text2Image-4St...
  - `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +357/-14 (371 lines); hunks: -83,6 +83,7 @@ def _bare_pipeline(**attrs) -> Cosmos3OmniMoTPipeline:; -464,27 +465,34 @@ def test_forward_rejects_explicit_mismatch(self, bad_kwargs):; symbols: _bare_pipeline, test_forward_rejects_explicit_mismatch, test_distilled_rejects_image_conditioning, test_image_conditioning_passes_validation
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +57/-0 (57 lines); hunks: -505,3 +505,60 @@ def test_idempotent(self):; symbols: test_idempotent, TestI2V4StepConfigShape, _reduced_i2v_config, test_constructs_without_audio_or_action_towers
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -65,6 +65,7 @@
+        "nvidia/Cosmos3-Super-Image2Video-4Step",
@@ -78,6 +79,7 @@ def __init__(self, pipeline_config):
+        self.default_use_system_prompt = COSMOS3_EXTRA_SPECS["use_system_prompt"].default
@@ -108,6 +110,18 @@ def load_standard_components(
+        # Prompting defaults are checkpoint-declared: distilled conversions
+        # carry ``default_use_system_prompt`` in model_index.json (diffusers'
diff -- examples/visual_gen/models/cosmos3/cosmos3.py
@@ -136,7 +136,13 @@ def main():
-        "--use_system_prompt", action="store_true", help="Use system prompt in prompt"
+        "--use_system_prompt",
+        action=argparse.BooleanOptionalAction,
+        default=None,
+        help=(
+            "Prepend the Cosmos3 system prompt (--no-use_system_prompt to disable). "
diff -- examples/visual_gen/models/cosmos3/README.md
@@ -14,6 +14,7 @@ Pass the Hub ID or local path via `--model`:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +66/-12
  - docs: `examples/visual_gen/models/cosmos3/cosmos3.py` modified +9/-2; `examples/visual_gen/models/cosmos3/README.md` modified +9/-0
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +357/-14; `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +57/-0; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_i2v_4step_lpips_golden_video.json` added +27/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_i2v_4step_lpips_golden_video.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17212 - [https://nvbugs/6550708][fix] initialize profiler in Cosmos3 test fixture

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17212
- Status/date: merged / 2026-08-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`; associated commits `ac534c6d598f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-3, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +2/-3 (5 lines); hunks: -24,6 +24,7; -527,10 +528,8 @@ def _denoise_ready_pipeline() -> Cosmos3OmniMoTPipeline:; symbols: _denoise_ready_pipeline, touching `_denoise_ready_pipeline`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +2/-3 (5 lines); hunks: -24,6 +24,7; -527,10 +528,8 @@ def _denoise_ready_pipeline() -> Cosmos3OmniMoTPipeline:; symbols: _denoise_ready_pipeline
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py
@@ -24,6 +24,7 @@
+from tensorrt_llm._torch.visual_gen.profiler import VisualGenProfiler
@@ -527,10 +528,8 @@ def _denoise_ready_pipeline() -> Cosmos3OmniMoTPipeline:
-        _predenoise_pending=False,
-        _postdenoise_pending=False,
-        _profile_range=None,
+        _profiler=VisualGenProfiler(),
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +2/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16155 - [None][feat] Cosmos3 video-to-video (V2V) generation

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16155
- Status/date: merged / 2026-08-03
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `examples/visual_gen/models/cosmos3/prompts/v2v.json`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` and 11 files; associated commits `992b738dda86`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +2701/-140, 3578 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +393/-78 (471 lines); hunks: -17,7 +17,7; -29,28 +29,36; symbols: _condition_pixel_frame_count, _load_reference_image, __init__, default_warmup_steps, touching `_condition_pixel_frame_count, _load_reference_image, __init__`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +109/-4 (113 lines); hunks: -17,9 +17,10; -35,6 +36,71; symbols: _normalize_condition_video_latent_indexes, _normalize_condition_video_keep, _validate_output_type, _validate_video_reference, touching `_normalize_condition_video_latent_indexes, _normalize_condition_video_keep, _validate_output_type`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +30/-10 (40 lines); hunks: -232,17 +232,37 @@ def checkpoint_flow_shift(self) -> float:; symbols: checkpoint_flow_shift, set_flow_shift, touching `checkpoint_flow_shift, set_flow_shift`; `examples/visual_gen/models/cosmos3/cosmos3.py` modified +19/-1 (20 lines); hunks: -13,6 +13,13; -141,10 +148,17 @@ def main():; symbols: main, touching `main`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +393/-78 (471 lines); hunks: -17,7 +17,7; -29,28 +29,36; symbols: _condition_pixel_frame_count, _load_reference_image, __init__, default_warmup_steps
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +109/-4 (113 lines); hunks: -17,9 +17,10; -35,6 +36,71; symbols: _normalize_condition_video_latent_indexes, _normalize_condition_video_keep, _validate_output_type, _validate_video_reference
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +30/-10 (40 lines); hunks: -232,17 +232,37 @@ def checkpoint_flow_shift(self) -> float:; symbols: checkpoint_flow_shift, set_flow_shift
  - `examples/visual_gen/models/cosmos3/cosmos3.py` modified +19/-1 (20 lines); hunks: -13,6 +13,13; -141,10 +148,17 @@ def main():; symbols: main
  - `examples/visual_gen/models/cosmos3/README.md` modified +16/-1 (17 lines); hunks: -1,10 +1,11; -32,6 +33,11 @@ To run without guardrails (you are responsible for safe deplo...
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -17,7 +17,7 @@
-from typing import List, Optional, Union
+from typing import Iterable, List, Optional, Union
@@ -29,28 +29,36 @@
-from tensorrt_llm._torch.visual_gen.utils import postprocess_video_tensor
+from tensorrt_llm._torch.visual_gen.utils import (
+    classify_worker_error,
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py
@@ -17,9 +17,10 @@
-from typing import Dict
+from typing import Dict, Iterable
+from tensorrt_llm.inputs.media_io import sniff_media_kind
@@ -35,6 +36,71 @@
+COSMOS3_DEFAULT_CONDITION_VIDEO_LATENT_INDEXES = (0, 1)
+COSMOS3_DEFAULT_CONDITION_VIDEO_KEEP = "first"
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py
@@ -232,17 +232,37 @@ def checkpoint_flow_shift(self) -> float:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +393/-78; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +109/-4; `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +30/-10
  - docs: `examples/visual_gen/models/cosmos3/cosmos3.py` modified +19/-1; `examples/visual_gen/models/cosmos3/README.md` modified +16/-1; `examples/visual_gen/models/cosmos3/prompts/v2v.json` added +4/-0
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +452/-2; `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +135/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16683 - [TRTLLM-14557][test] Add single-device visual-gen feature accuracy regression tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16683
- Status/date: merged / 2026-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`; associated commits `220149c1c081`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 37 files, +4447/-2516, 7083 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` added +638/-0 (638 lines); hunks: -0,0 +1,638; symbols: Cosmos3AccuracyCase, _build_cosmos3_accuracy_cases, _run_cosmos3_lpips_pipeline, _generate_cosmos3_lpips_video, touching `Cosmos3AccuracyCase, _build_cosmos3_accuracy_cases, _run_cosmos3_lpips_pipeline`; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json` added +27/-0 (27 lines); hunks: -0,0 +1,27; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` added +27/-0 (27 lines); hunks: -0,0 +1,27.
- Code diff details:
  - `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` added +638/-0 (638 lines); hunks: -0,0 +1,638; symbols: Cosmos3AccuracyCase, _build_cosmos3_accuracy_cases, _run_cosmos3_lpips_pipeline, _generate_cosmos3_lpips_video
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json` added +27/-0 (27 lines); hunks: -0,0 +1,27
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` added +27/-0 (27 lines); hunks: -0,0 +1,27
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py
@@ -0,0 +1,638 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json
@@ -0,0 +1,27 @@
+{
+  "image": "cosmos3_nano_fp8_blockwise_lpips_golden.png",
+  "model": "Cosmos3-Nano",
+  "source": "TensorRT-LLM VisualGen",
+  "prompt": "A serene mountain landscape with snow-capped peaks and a flowing river",
+  "height": 720,
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json
@@ -0,0 +1,27 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` added +638/-0; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json` added +27/-0; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` added +27/-0
- Risk and verification: The selected diff files include tests in `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16773 - [None][feat] Add Cosmos3-Edge (Nemotron-dense) support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16773
- Status/date: merged / 2026-08-11
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` and 18 files; associated commits `346dbaeed5f5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +3753/-253, 4936 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +404/-99 (503 lines); hunks: -13,18 +13,19; -40,32 +41,135; symbols: default_video_negative_prompt, default_negative_prompt, _aspect_ratio_bucket, _validate_sampling_recipe, touching `default_video_negative_prompt, default_negative_prompt, _aspect_ratio_bucket`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +335/-71 (406 lines); hunks: -25,7 +25,9; -39,6 +41,7; symbols: apply_pretrained_config_compat_defaults, resolve_rope_axes_dim, Cosmos3ArchRecipe, resolve_arch_recipe, touching `apply_pretrained_config_compat_defaults, resolve_rope_axes_dim, Cosmos3ArchRecipe`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` added +136/-0 (136 lines); hunks: -0,0 +1,136; `examples/visual_gen/models/cosmos3/cosmos3.py` modified +96/-28 (124 lines); hunks: -31,6 +31,9; -42,18 +45,76 @@ def _resolve_path(path: str) -> str:; symbols: _resolve_path, load_prompt_file, _is_prompt_file, _read_prompt_payload, touching `_resolve_path, load_prompt_file, _is_prompt_file`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +404/-99 (503 lines); hunks: -13,18 +13,19; -40,32 +41,135; symbols: default_video_negative_prompt, default_negative_prompt, _aspect_ratio_bucket, _validate_sampling_recipe
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +335/-71 (406 lines); hunks: -25,7 +25,9; -39,6 +41,7; symbols: apply_pretrained_config_compat_defaults, resolve_rope_axes_dim, Cosmos3ArchRecipe, resolve_arch_recipe
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` added +136/-0 (136 lines); hunks: -0,0 +1,136
  - `examples/visual_gen/models/cosmos3/cosmos3.py` modified +96/-28 (124 lines); hunks: -31,6 +31,9; -42,18 +45,76 @@ def _resolve_path(path: str) -> str:; symbols: _resolve_path, load_prompt_file, _is_prompt_file, _read_prompt_payload
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +61/-9 (70 lines); hunks: -111,15 +111,67 @@ def _validate_video_reference(video) -> None:; symbols: _validate_video_reference
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -13,18 +13,19 @@
+import functools
-from typing import Iterable, List, Optional, Union
+from typing import Any, Iterable, List, Optional, Union
-from transformers import Qwen2Tokenizer
+from transformers import AutoTokenizer
@@ -40,32 +41,135 @@
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -25,7 +25,9 @@
-from tensorrt_llm._torch.modules.linear import Linear
+from tensorrt_llm._torch.modules.linear import Linear, WeightMode
+from tensorrt_llm._torch.modules.mlp import MLP
+from tensorrt_llm._torch.utils import relu2
@@ -39,6 +41,7 @@
+    "temporal_compression_factor": 4,
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py
@@ -0,0 +1,136 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +404/-99; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +335/-71; `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` added +136/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +61/-9; `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +31/-7
  - docs: `examples/visual_gen/models/cosmos3/cosmos3.py` modified +96/-28; `examples/visual_gen/models/cosmos3/README.md` modified +32/-2
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` added +1478/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17510 - [None][fix] Fix Cosmos3 CUDA event crash when text guardrail blocks prompt

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17510
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; associated commits `83aa5769258c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +45/-2, 75 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-2 (3 lines); hunks: -1263,8 +1263,7 @@ def forward(; symbols: forward, touching `forward`; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +44/-0 (44 lines); hunks: -36,6 +36,7; -53,6 +54,7; symbols: test_batch_prompt_raises, TestCosmos3TextGuardrailBlocked, _blocked_pipeline, test_blocked_prompt_returns_empty_output, touching `test_batch_prompt_raises, TestCosmos3TextGuardrailBlocked, _blocked_pipeline`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-2 (3 lines); hunks: -1263,8 +1263,7 @@ def forward(; symbols: forward
  - `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +44/-0 (44 lines); hunks: -36,6 +36,7; -53,6 +54,7; symbols: test_batch_prompt_raises, TestCosmos3TextGuardrailBlocked, _blocked_pipeline, test_blocked_prompt_returns_empty_output
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -1263,8 +1263,7 @@ def forward(
-            timer.mark_end()
-            return timer.fill(PipelineOutput())
+            return PipelineOutput()
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py
@@ -36,6 +36,7 @@
+import tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 as pipe_mod
@@ -53,6 +54,7 @@
+from tensorrt_llm._torch.visual_gen.models.cosmos3.sampling import Cosmos3SamplingPolicy
@@ -1094,6 +1096,48 @@ def test_batch_prompt_raises(self, cosmos3_pipeline):
+class TestCosmos3TextGuardrailBlocked:
+    """A blocked prompt must return an empty output, not raise.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-2
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +44/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17698 - [TRTLLM-15403][fix] VisualGen: warn when a requested attention backend silently falls back to VANILLA

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17698
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; associated commits `8fc097f0dbb7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +16/-0, 37 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +7/-0 (7 lines); hunks: -513,6 +513,13 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +7/-0 (7 lines); hunks: -513,6 +513,13 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -513,6 +513,13 @@ def __init__(
+            # Warn once per (module class, requested, resolved) triple so the
+            # fallback is visible without per-module-instance log spam.
+            logger.warning_once(
+                f"{type(self).__name__}: requested attention backend {original_backend} is not "
+                f"supported for Cosmos3 cross-attention; falling back to VANILLA.",
+                key=(type(self).__name__, original_backend, "VANILLA"),
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +7/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17523 - [None][fix] Reword Cosmos3 negative prompt terms that trip the guardrail blocklist

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17523
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py`; associated commits `9c895034b4b2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +8/-8, 72 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json` modified +4/-4 (8 lines); hunks: -2,7 +2,7; -22,7 +22,7; `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` modified +4/-4 (8 lines); hunks: -30,7 +30,7; -50,7 +50,7.
- Code diff details:
  - `examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json` modified +4/-4 (8 lines); hunks: -2,7 +2,7; -22,7 +22,7
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` modified +4/-4 (8 lines); hunks: -30,7 +30,7; -50,7 +50,7
- Key code excerpts:

```diff
diff -- examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json
@@ -2,7 +2,7 @@
-        "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color bleeding between elements, and unnatural skin tones or
+        "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color smearing between elements, and unnatural skin tones or
@@ -22,7 +22,7 @@
-        "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color bleeding between elements, and unnatural skin tones or
+        "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color smearing between elements, and unnatural skin tones or
@@ -42,7 +42,7 @@
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py
@@ -30,7 +30,7 @@
-            "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color bleeding between elements, and unnatural skin tones
+            "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color smearing between elements, and unnatural skin tones
@@ -50,7 +50,7 @@
-            "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color bleeding between elements, and unnatural skin tones
+            "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color smearing between elements, and unnatural skin tones
@@ -70,7 +70,7 @@
```

- Extracted files (not manually reviewed):
  - docs: `examples/visual_gen/models/cosmos3/cosmos3_negative_prompt.json` modified +4/-4
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/negative_prompt.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17780 - [https://nvbugs/6418815][test] Pin fp32-matmul precision in VisualGen LPIPS tests and re-baseline Cosmos3 goldens

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17780
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json` and 8 files; associated commits `bc12697eaf4d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +208/-71, 439 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json` modified +20/-16 (36 lines); hunks: -1,27 +1,31; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json` modified +20/-14 (34 lines); hunks: -1,24 +1,30; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json` modified +19/-14 (33 lines); hunks: -1,25 +1,30; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json` added +32/-0 (32 lines); hunks: -0,0 +1,32.
- Code diff details:
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json` modified +20/-16 (36 lines); hunks: -1,27 +1,31
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json` modified +20/-14 (34 lines); hunks: -1,24 +1,30
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json` modified +19/-14 (33 lines); hunks: -1,25 +1,30
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json` added +32/-0 (32 lines); hunks: -0,0 +1,32
  - `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +28/-3 (31 lines); hunks: -15,6 +15,7; -35,6 +36,7; symbols: _run_cosmos3_lpips_pipeline, _generate_cosmos3_feature_image, _run_cosmos3_i2v_4step_lpips_pipeline, _run_cosmos3_edge_lpips_pipeline
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json
@@ -1,27 +1,31 @@
-  "source": "diffusers Cosmos3OmniPipeline on diffusers main (reference implementation, not a TRT-LLM self-golden)",
-  "diffusers_reference": "huggingface/diffusers#14181 'Cosmos3 edge support' + #14246 'Fix Cosmos3 Edge generator K normalization'",
-  "diffusers_version": "0.40.0.dev0",
-  "diffusers_commit": "2919c50968389232c527bdab1a3af69cef01ed07",
-  "scheduler_override": "UniPCMultistepScheduler.from_config(checkpoint config, use_karras_sigmas=False, flow_shift=3.0). With the checkpoint's use_native_flow_schedule=true this
-  "prompt_text_matching": "The golden run passed pre-formatted cond AND uncond texts with add_duration_template=False and add_resolution_template=False. Both texts were produced b
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json
@@ -1,24 +1,30 @@
-  "source": "diffusers Cosmos3OmniPipeline on diffusers main (reference implementation, not a TRT-LLM self-golden)",
-  "diffusers_reference": "huggingface/diffusers#14181 'Cosmos3 edge support' + #14246 'Fix Cosmos3 Edge generator K normalization'",
-  "diffusers_version": "0.40.0.dev0",
-  "diffusers_commit": "2919c50968389232c527bdab1a3af69cef01ed07",
-  "scheduler_override": "UniPCMultistepScheduler.from_config(checkpoint config, use_karras_sigmas=False, flow_shift=3.0). With the checkpoint's use_native_flow_schedule=true this
-  "prompt_text_matching": "The golden run passed pre-formatted cond AND uncond texts with add_duration_template=False and add_resolution_template=False. Both texts were produced b
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json
@@ -1,25 +1,30 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json` modified +20/-16; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json` modified +20/-14; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json` modified +19/-14; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json` added +32/-0; `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +28/-3; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json` modified +19/-7
- Risk and verification: The selected diff files include tests in `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16394 - [TRTLLM-14268][feat] Cosmos3 Transfer (control-video conditioning)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16394
- Status/date: merged / 2026-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `examples/visual_gen/models/cosmos3/generate_bouncing_ball_control.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` and 9 files; associated commits `cbc3784a2773`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +4906/-47, 5386 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +766/-19 (785 lines); hunks: -27,6 +27,14; -38,19 +46,31; symbols: tqdm, default_negative_prompt, _cacheable_flow_shifts, infer, touching `tqdm, default_negative_prompt, _cacheable_flow_shifts`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` added +558/-0 (558 lines); hunks: -0,0 +1,558; symbols: find_closest_target_size, Cosmos3TransferHint, Cosmos3TransferConfig, ordered_hints, touching `find_closest_target_size, Cosmos3TransferHint, Cosmos3TransferConfig`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +249/-3 (252 lines); hunks: -17,7 +17,8; -26,9 +27,45; symbols: _validate_video_reference, _transfer_hint_payload, _validate_edge_hint, _validate_blur_hint, touching `_validate_video_reference, _transfer_hint_payload, _validate_edge_hint`; `examples/visual_gen/models/cosmos3/generate_bouncing_ball_control.py` added +124/-0 (124 lines); hunks: -0,0 +1,124; symbols: parse_args, draw_frame, main, touching `parse_args, draw_frame, main`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +766/-19 (785 lines); hunks: -27,6 +27,14; -38,19 +46,31; symbols: tqdm, default_negative_prompt, _cacheable_flow_shifts, infer
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` added +558/-0 (558 lines); hunks: -0,0 +1,558; symbols: find_closest_target_size, Cosmos3TransferHint, Cosmos3TransferConfig, ordered_hints
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +249/-3 (252 lines); hunks: -17,7 +17,8; -26,9 +27,45; symbols: _validate_video_reference, _transfer_hint_payload, _validate_edge_hint, _validate_blur_hint
  - `examples/visual_gen/models/cosmos3/generate_bouncing_ball_control.py` added +124/-0 (124 lines); hunks: -0,0 +1,124; symbols: parse_args, draw_frame, main
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +84/-11 (95 lines); hunks: -1109,6 +1109,8 @@ def _compute_rope_freqs(; -1121,16 +1123,39 @@ def _compute_rope_freqs(; symbols: _compute_rope_freqs, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -27,6 +27,14 @@
+try:
+    from tqdm.auto import tqdm
+except ImportError:  # pragma: no cover - tqdm is optional at runtime.
+    def tqdm(iterable, **kwargs):
+        return iterable
@@ -38,19 +46,31 @@
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py
@@ -0,0 +1,558 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Cosmos3 transfer inference helpers."""
+from __future__ import annotations
+from collections.abc import Mapping
+from dataclasses import dataclass, field
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py
@@ -17,7 +17,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +766/-19; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` added +558/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +249/-3; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +84/-11
  - docs: `examples/visual_gen/models/cosmos3/generate_bouncing_ball_control.py` added +124/-0; `examples/visual_gen/models/cosmos3/cosmos3.py` modified +71/-9; `examples/visual_gen/models/cosmos3/README.md` modified +34/-3
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` added +1243/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17555 - [None][perf] use native Wan VAE for Cosmos3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17555
- Status/date: merged / 2026-08-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; associated commits `f4fbe29b8bdb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +53/-17, 154 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +6/-6 (12 lines); hunks: -22,7 +22,6; -35,6 +34,7 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, load_standard_components, _decode_latents_raw, touching `tqdm, load_standard_components, _decode_latents_raw`; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +21/-7 (28 lines); hunks: -27,6 +27,7; -56,6 +57,8; symbols: test_resolution_is_keyed_on_output_kind, cosmos3_pipeline, TestCosmos3T2V, test_native_wan_vae_is_default, touching `test_resolution_is_keyed_on_output_kind, cosmos3_pipeline, TestCosmos3T2V`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +6/-6 (12 lines); hunks: -22,7 +22,6; -35,6 +34,7 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, load_standard_components, _decode_latents_raw
  - `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +21/-7 (28 lines); hunks: -27,6 +27,7; -56,6 +57,8; symbols: test_resolution_is_keyed_on_output_kind, cosmos3_pipeline, TestCosmos3T2V, test_native_wan_vae_is_default
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -22,7 +22,6 @@
-from diffusers import AutoencoderKLWan
@@ -35,6 +34,7 @@ def tqdm(iterable, **kwargs):
+from tensorrt_llm._torch.visual_gen.models.wan.vae_loader import load_wan_vae
@@ -392,11 +392,11 @@ def load_standard_components(
-            self.vae = AutoencoderKLWan.from_pretrained(
+            self.vae = load_wan_vae(
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py
@@ -27,6 +27,7 @@
+from collections.abc import Generator
@@ -56,6 +57,8 @@
+from tensorrt_llm._torch.visual_gen.models.wan.vae_loader import TRTLLM_USE_DIFFUSER_VAE_ENV
+from tensorrt_llm._torch.visual_gen.models.wan.wan_vae import WanVAE
@@ -655,19 +658,30 @@ def test_resolution_is_keyed_on_output_kind(self, output_type, expects_video_def
-def cosmos3_pipeline():
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +6/-6
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +21/-7
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17325 - [None][feat] Cosmos3 action generation

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17325
- Status/date: merged / 2026-08-28
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `examples/visual_gen/models/cosmos3/prompts/action_forward_dynamics.json`, `examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json`, `examples/visual_gen/models/cosmos3/prompts/action_policy.json` and 15 files; associated commits `2938adaf3c46`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +4266/-222, 5507 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +599/-127 (726 lines); hunks: -48,6 +48,21 @@ def tqdm(iterable, **kwargs):; -56,6 +71,7 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, __init__, load_standard_components, _scheduler_for, touching `tqdm, __init__, load_standard_components`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` added +584/-0 (584 lines); hunks: -0,0 +1,584; symbols: resolve_raw_action_dim, action_aspect_ratio_label, build_action_json_prompt, normalize_action_resolution, touching `resolve_raw_action_dim, action_aspect_ratio_label, build_action_json_prompt`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +349/-32 (381 lines); hunks: -271,6 +271,8 @@ def compute_mrope_position_ids_vision(; -282,23 +284,33 @@ def compute_mrope_position_ids_vision(; symbols: compute_mrope_position_ids_vision, compute_mrope_position_ids_action, DomainAwareLinear, touching `compute_mrope_position_ids_vision, compute_mrope_position_ids_action, DomainAwareLinear`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +344/-2 (346 lines); hunks: -18,8 +18,15; -310,11 +317,275 @@ def _validate_non_negative_frames(value: Any) -> None:; symbols: _validate_non_negative_frames, Cosmos3DomainPreset, canonical_domain_preset_key, get_domain_preset, touching `_validate_non_negative_frames, Cosmos3DomainPreset, canonical_domain_preset_key`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +599/-127 (726 lines); hunks: -48,6 +48,21 @@ def tqdm(iterable, **kwargs):; -56,6 +71,7 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, __init__, load_standard_components, _scheduler_for
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` added +584/-0 (584 lines); hunks: -0,0 +1,584; symbols: resolve_raw_action_dim, action_aspect_ratio_label, build_action_json_prompt, normalize_action_resolution
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +349/-32 (381 lines); hunks: -271,6 +271,8 @@ def compute_mrope_position_ids_vision(; -282,23 +284,33 @@ def compute_mrope_position_ids_vision(; symbols: compute_mrope_position_ids_vision, compute_mrope_position_ids_action, DomainAwareLinear
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +344/-2 (346 lines); hunks: -18,8 +18,15; -310,11 +317,275 @@ def _validate_non_negative_frames(value: Any) -> None:; symbols: _validate_non_negative_frames, Cosmos3DomainPreset, canonical_domain_preset_key, get_domain_preset
  - `examples/visual_gen/models/cosmos3/cosmos3.py` modified +190/-3 (193 lines); hunks: -31,6 +31,8; -199,6 +201,95 @@ def resolve_prompt_and_options(; symbols: resolve_prompt_and_options, _validate_action_args, _resolved_output_path, _default_action_output_path
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -48,6 +48,21 @@ def tqdm(iterable, **kwargs):
+from .action import (
+    ACTION_MODE_INVERSE_DYNAMICS,
+    DEFAULT_ACTION_VIEW_POINT,
+    action_reference_frame_step,
+    action_reference_size,
+    action_start_frame_offset,
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py
@@ -0,0 +1,584 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Action-token helpers for Cosmos3 UVA/action generation."""
+from __future__ import annotations
+import json
+import math
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -271,6 +271,8 @@ def compute_mrope_position_ids_vision(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +599/-127; `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` added +584/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +349/-32; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +344/-2
  - docs: `examples/visual_gen/models/cosmos3/cosmos3.py` modified +190/-3; `examples/visual_gen/models/cosmos3/README.md` modified +33/-0; `examples/visual_gen/models/cosmos3/prompts/action_forward_dynamics.json` added +5/-0; `examples/visual_gen/models/cosmos3/prompts/action_policy.json` added +5/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14095 - [TRTLLM-11412][feat] Add offloading support for visual_gen

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14095
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` and 8 files; associated commits `33d1a3cf9d95`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +2413/-124, 3303 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +103/-11 (114 lines); hunks: -22,6 +22,7; -136,6 +137,22 @@ def default_negative_prompt(output_type: str) -> str:; symbols: default_negative_prompt, _init_transformer, default_offload_stages, offload_pipeline_components, touching `default_negative_prompt, _init_transformer, default_offload_stages`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +43/-28 (71 lines); hunks: -14,8 +14,9; -59,6 +60,11 @@ def apply_pretrained_config_compat_defaults(; symbols: apply_pretrained_config_compat_defaults, _noop_offload_context, forward, touching `apply_pretrained_config_compat_defaults, _noop_offload_context, forward`; `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: _cleanup_mpi_env, _cleanup_gpu, _llm_models_root, _checkpoint, touching `_cleanup_mpi_env, _cleanup_gpu, _llm_models_root`; `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +37/-2 (39 lines); hunks: -13,6 +13,7; -49,6 +50,7; symbols: forward, _started_timer, _make_pipeline, test_applies_control_and_text_cfg, touching `forward, _started_timer, _make_pipeline`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +103/-11 (114 lines); hunks: -22,6 +22,7; -136,6 +137,22 @@ def default_negative_prompt(output_type: str) -> str:; symbols: default_negative_prompt, _init_transformer, default_offload_stages, offload_pipeline_components
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +43/-28 (71 lines); hunks: -14,8 +14,9; -59,6 +60,11 @@ def apply_pretrained_config_compat_defaults(; symbols: apply_pretrained_config_compat_defaults, _noop_offload_context, forward
  - `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: _cleanup_mpi_env, _cleanup_gpu, _llm_models_root, _checkpoint
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +37/-2 (39 lines); hunks: -13,6 +13,7; -49,6 +50,7; symbols: forward, _started_timer, _make_pipeline, test_applies_control_and_text_cfg
  - `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +19/-6 (25 lines); hunks: -60,6 +60,7; -291,7 +292,9 @@ def _make_test_image() -> PIL.Image.Image:; symbols: _make_test_image, cosmos3_format_pipeline, _format_prompt_with_metadata, test_v2v_keep_last_smoke
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -22,6 +22,7 @@
+import torch.nn as nn
@@ -136,6 +137,22 @@ def default_negative_prompt(output_type: str) -> str:
+# Public offload component names for the two transformer towers. The "reasoner"
+# (understanding) pathway is the causal language model that processes text; the
+# "generator" (generation) pathway is the stack of cross-attention layers that
+# produces video tokens. Only the heavy decoder-layer ModuleLists are offloaded;
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -14,8 +14,9 @@
+from contextlib import nullcontext
-from typing import Optional, Tuple, TypeVar
+from typing import Callable, ContextManager, Optional, Tuple, TypeVar
@@ -59,6 +60,11 @@ def apply_pretrained_config_compat_defaults(
+def _noop_offload_context(_tower_name: str) -> ContextManager:
+    """Default offload context: no staging, used when callers don't offload."""
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py
@@ -0,0 +1,216 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +103/-11; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +43/-28
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` added +216/-0; `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +37/-2; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +19/-6; `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +2/-2; `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +3/-0; `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18464 - [https://nvbugs/6699646][fix] Preserve prepared Cosmos3 video frames

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18464
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`; associated commits `5fb68830c919`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +104/-4, 150 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +12/-3 (15 lines); hunks: -2,7 +2,7; -56,15 +56,24 @@ def _get_cosmos3_model_paths(config: PretrainedConfig) -> Tu...; symbols: _get_cosmos3_model_paths, Cosmos3InputProcessor, get_preferred_media_io_kwargs, Cosmos3Model, touching `_get_cosmos3_model_paths, Cosmos3InputProcessor, get_preferred_media_io_kwargs`; `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +92/-1 (93 lines); hunks: -4,6 +4,7; -15,7 +16,8; symbols: _FakeVideoCapture, __init__, isOpened, get, touching `_FakeVideoCapture, __init__, isOpened`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +12/-3 (15 lines); hunks: -2,7 +2,7; -56,15 +56,24 @@ def _get_cosmos3_model_paths(config: PretrainedConfig) -> Tu...; symbols: _get_cosmos3_model_paths, Cosmos3InputProcessor, get_preferred_media_io_kwargs, Cosmos3Model
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +92/-1 (93 lines); hunks: -4,6 +4,7; -15,7 +16,8; symbols: _FakeVideoCapture, __init__, isOpened, get
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3.py
@@ -2,7 +2,7 @@
-from typing import Dict, Tuple
+from typing import Any, Dict, Tuple
@@ -56,15 +56,24 @@ def _get_cosmos3_model_paths(config: PretrainedConfig) -> Tuple[str, str, str]:
+class Cosmos3InputProcessor(Qwen3VLInputProcessorBase):
+    def get_preferred_media_io_kwargs(self) -> Dict[str, Dict[str, Any]]:
+        # Cosmos3 benchmark requests contain already-sampled videos. Preserve their
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3.py
@@ -4,6 +4,7 @@
+import numpy as np
@@ -15,7 +16,8 @@
-from tensorrt_llm._torch.models.modeling_cosmos3 import Cosmos3Model
+from tensorrt_llm._torch.models.modeling_cosmos3 import Cosmos3InputProcessor, Cosmos3Model
+from tensorrt_llm.inputs import media_io
@@ -31,6 +33,95 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +12/-3
  - tests: `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +92/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17493 - [TRTLLM-15277][feat] BREAKING: Redesign VisualGen reference inputs and server-to-worker IPC

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17493
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`; associated commits `68b2b97b79d9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +2189/-717, 4669 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +35/-10 (45 lines); hunks: -18,6 +18,7; -37,15 +38,15 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, _condition_pixel_frame_count, _load_reference_image, touching `tqdm, _condition_pixel_frame_count, _load_reference_image`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +0/-23 (23 lines); hunks: -134,17 +134,6 @@ def _validate_output_type(output_type: str) -> None:; -646,18 +635,6 @@ def _resolve_field(; symbols: _validate_output_type, _validate_video_reference, _resolve_field, touching `_validate_output_type, _validate_video_reference, _resolve_field`; `examples/visual_gen/models/cosmos3/cosmos3.py` modified +4/-3 (7 lines); hunks: -29,6 +29,7; -336,7 +337,7 @@ def main():; symbols: main, touching `main`; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +9/-16 (25 lines); hunks: -25,6 +25,7; -794,31 +795,23 @@ class TestReferenceImageLoad:; symbols: TestReferenceImageLoad, test_truncated_image_is_a_client_error, test_unidentifiable_content_is_a_client_error, test_missing_file_is_a_client_error, touching `TestReferenceImageLoad, test_truncated_image_is_a_client_error, test_unidentifiable_content_is_a_client_error`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +35/-10 (45 lines); hunks: -18,6 +18,7; -37,15 +38,15 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, _condition_pixel_frame_count, _load_reference_image
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +0/-23 (23 lines); hunks: -134,17 +134,6 @@ def _validate_output_type(output_type: str) -> None:; -646,18 +635,6 @@ def _resolve_field(; symbols: _validate_output_type, _validate_video_reference, _resolve_field
  - `examples/visual_gen/models/cosmos3/cosmos3.py` modified +4/-3 (7 lines); hunks: -29,6 +29,7; -336,7 +337,7 @@ def main():; symbols: main
  - `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +9/-16 (25 lines); hunks: -25,6 +25,7; -794,31 +795,23 @@ class TestReferenceImageLoad:; symbols: TestReferenceImageLoad, test_truncated_image_is_a_client_error, test_unidentifiable_content_is_a_client_error, test_missing_file_is_a_client_error
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +6/-2 (8 lines); hunks: -53,7 +53,7; -428,7 +428,7 @@ class TestSourceDerivedDefaults:; symbols: TestSourceDerivedDefaults, _infer_req, _captured
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -18,6 +18,7 @@
+from io import BytesIO
@@ -37,15 +38,15 @@ def tqdm(iterable, **kwargs):
-from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
+from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, RefSlotSpec, RoleSpec
-from tensorrt_llm.inputs.utils import load_image
+from tensorrt_llm.inputs.media_io import convert_image_mode
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py
@@ -134,17 +134,6 @@ def _validate_output_type(output_type: str) -> None:
-def _validate_video_reference(video) -> None:
-    """Preflight for the ``video`` extra param: encoded MP4/AVI bytes."""
-    if not video:
-        raise ValueError("Cosmos3 video reference bytes are empty.")
-    if sniff_media_kind(video) != "video":
-        raise ValueError(
diff -- examples/visual_gen/models/cosmos3/cosmos3.py
@@ -29,6 +29,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +35/-10; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +0/-23
  - docs: `examples/visual_gen/models/cosmos3/cosmos3.py` modified +4/-3
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +9/-16; `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +6/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16847 - [TRTLLM-14616][feat] add VisualGen fp8 row-wise quant + autotuner

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16847
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; associated commits `999acb64e426`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +1149/-19, 1496 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +1/-1 (2 lines); hunks: -722,7 +722,7 @@ def test_load_weights_and_forward(self, cosmos3_transformer):; symbols: test_load_weights_and_forward, test_load_fp8_quantization, touching `test_load_weights_and_forward, test_load_fp8_quantization`; `tensorrt_llm/_torch/visual_gen/models/ltx2/pipeline_ltx2_two_stages.py` modified +23/-4 (27 lines); hunks: -17,7 +17,11; -414,14 +418,19 @@ def _dequantize_fp8_weight(; symbols: _dequantize_fp8_weight, _requantize_fp8_weight, _apply_lora_deltas, touching `_dequantize_fp8_weight, _requantize_fp8_weight, _apply_lora_deltas`; `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_vectorization_utils.cuh` added +203/-0 (203 lines); hunks: -0,0 +1,203; `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_fp8_quant_compat.cuh` added +108/-0 (108 lines); hunks: -0,0 +1,108.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +1/-1 (2 lines); hunks: -722,7 +722,7 @@ def test_load_weights_and_forward(self, cosmos3_transformer):; symbols: test_load_weights_and_forward, test_load_fp8_quantization
  - `tensorrt_llm/_torch/visual_gen/models/ltx2/pipeline_ltx2_two_stages.py` modified +23/-4 (27 lines); hunks: -17,7 +17,11; -414,14 +418,19 @@ def _dequantize_fp8_weight(; symbols: _dequantize_fp8_weight, _requantize_fp8_weight, _apply_lora_deltas
  - `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_vectorization_utils.cuh` added +203/-0 (203 lines); hunks: -0,0 +1,203
  - `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_fp8_quant_compat.cuh` added +108/-0 (108 lines); hunks: -0,0 +1,108
  - `tensorrt_llm/_torch/custom_ops/torch_custom_ops.py` modified +80/-0 (80 lines); hunks: -2915,3 +2915,83 @@ def _(; symbols: _, Fp8PerTokenQuantTactic, Fp8PerTokenQuantRunner, unique_id
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py
@@ -722,7 +722,7 @@ def test_load_weights_and_forward(self, cosmos3_transformer):
-    @pytest.mark.parametrize("quant_algo", ["FP8"])
+    @pytest.mark.parametrize("quant_algo", ["FP8", "FP8_PER_CHANNEL_PER_TOKEN"])
diff -- tensorrt_llm/_torch/visual_gen/models/ltx2/pipeline_ltx2_two_stages.py
@@ -17,7 +17,11 @@
-from tensorrt_llm._torch.visual_gen.quantization.ops import quantize_fp8_blockwise, quantize_nvfp4
+from tensorrt_llm._torch.visual_gen.quantization.ops import (
+    quantize_fp8_blockwise,
+    quantize_fp8_rowwise,
+    quantize_nvfp4,
+)
diff -- cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_vectorization_utils.cuh
@@ -0,0 +1,203 @@
+/*
+ * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +1/-1
  - runtime: `tensorrt_llm/_torch/visual_gen/models/ltx2/pipeline_ltx2_two_stages.py` modified +23/-4; `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_vectorization_utils.cuh` added +203/-0; `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_fp8_quant_compat.cuh` added +108/-0; `tensorrt_llm/_torch/custom_ops/torch_custom_ops.py` modified +80/-0; `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorized_fp8_per_token_quant_kernel.cuh` added +73/-0; `cpp/tensorrt_llm/kernels/fp8PerTokenQuant/vectorization.cuh` added +52/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18550 - [https://nvbugs/6655359][test] Shrink the Cosmos3-Nano T2V LPIPS gate to 9 frames, relax T2V/V2V thresholds, and unwaive

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18550
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2i_lpips_golden.json` and 8 files; associated commits `4f5cc659b4ec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +60/-37, 252 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +32/-9 (41 lines); hunks: -53,7 +53,13; -63,7 +69,23; symbols: test_cosmos3_nano_t2v_lpips_against_golden, test_cosmos3_nano_v2v_lpips_against_golden, test_cosmos3_nano_t2i_lpips_against_golden, test_cosmos3_example, touching `test_cosmos3_nano_t2v_lpips_against_golden, test_cosmos3_nano_v2v_lpips_against_golden, test_cosmos3_nano_t2i_lpips_against_golden`; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json` modified +7/-7 (14 lines); hunks: -6,24 +6,24; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json` modified +2/-3 (5 lines); hunks: -20,13 +20,12; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json` modified +1/-2 (3 lines); hunks: -19,13 +19,12.
- Code diff details:
  - `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +32/-9 (41 lines); hunks: -53,7 +53,13; -63,7 +69,23; symbols: test_cosmos3_nano_t2v_lpips_against_golden, test_cosmos3_nano_v2v_lpips_against_golden, test_cosmos3_nano_t2i_lpips_against_golden, test_cosmos3_example
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json` modified +7/-7 (14 lines); hunks: -6,24 +6,24
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json` modified +2/-3 (5 lines); hunks: -20,13 +20,12
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json` modified +1/-2 (3 lines); hunks: -19,13 +19,12
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json` modified +1/-2 (3 lines); hunks: -18,13 +18,12
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py
@@ -53,7 +53,13 @@
-COSMOS3_LPIPS_T2V_NUM_FRAMES = 189
+# 9 frames = 3 latent frames (temporal VAE: floor((F-1)/4)+1), 2,760 video
+# tokens -- the smallest T2V shape that still exercises multi-latent-frame
+# temporal attention. The 720P default of 189 frames (44,160 tokens) costs ~7
+# minutes of generation per CI run and adds no gate value: a golden catches
+# severe regressions, and cross-stepping drift only grows with trajectory
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json
@@ -6,24 +6,24 @@
-  "num_frames": 189,
+  "num_frames": 9,
+  "note": "KPI config shrunk from the 189-frame 720P default (nvbugs/6655359): 9 frames = 3 latent frames = 2,760 video tokens, the smallest T2V shape exercising multi-latent-fram
-  "lpips_threshold": 0.05,
-  "threshold_rationale": "self-regeneration distance on the cutting host; threshold kept at the pre-existing gate for this test",
+  "threshold_rationale": "relaxed KPI-backstop band (nvbugs/6655359): media is cut on the gating lane's own GPU and re-measured there after the cut at LPIPS 0.000000, and the bar
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json
@@ -20,13 +20,12 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +32/-9; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json` modified +7/-7; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json` modified +2/-3; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json` modified +1/-2; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2i_lpips_golden.json` modified +1/-2; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_t2v_lpips_golden_video.json` modified +1/-2
- Risk and verification: The selected diff files include tests in `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_t2v_lpips_golden_video.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_v2v_lpips_golden_frame.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_edge_i2v_lpips_golden_video.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17884 - [None][test] Declarative extra import path for test sources

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17884
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `cf45d3ce8bcb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 133 files, +2326/-593, 4632 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +4/-9 (13 lines); hunks: -24,9 +24,6; -37,12 +34,6; symbols: run_test_in_distributed, touching `run_test_in_distributed`; `tensorrt_llm/_torch/auto_deploy/custom_ops/fused_moe/benchmark_routing.py` modified +17/-7 (24 lines); hunks: -31,13 +31,23.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +4/-9 (13 lines); hunks: -24,9 +24,6; -37,12 +34,6; symbols: run_test_in_distributed
  - `tensorrt_llm/_torch/auto_deploy/custom_ops/fused_moe/benchmark_routing.py` modified +17/-7 (24 lines); hunks: -31,13 +31,23
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -24,9 +24,6 @@
-    import sys
-    from pathlib import Path
@@ -37,12 +34,6 @@
-    # Spawn distributed workers via a helper that retries with a fresh master
-    # port when the c10d rendezvous TCPStore loses the bind race (EADDRINUSE).
-    sys.path.insert(0, str(Path(__file__).resolve().parent))
diff -- tensorrt_llm/_torch/auto_deploy/custom_ops/fused_moe/benchmark_routing.py
@@ -31,13 +31,23 @@
-# Allow running as a standalone script without triggering the full
-# tensorrt_llm import chain.  We import only the triton_routing module.
-_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
-if _THIS_DIR not in sys.path:
-    sys.path.insert(0, _THIS_DIR)
-from triton_routing import triton_fused_topk_softmax_fn  # noqa: E402
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +4/-9
  - runtime: `tensorrt_llm/_torch/auto_deploy/custom_ops/fused_moe/benchmark_routing.py` modified +17/-7
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17968 - [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17968
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; associated commits `a56ec2039670`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 336 files, +1079/-925, 5855 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -23,7 +23,7 @@
-from tensorrt_llm._torch.attention_backend.interface import PredefinedAttentionMask
+from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18463 - [None][feat] Add Cosmos3 Edge Policy DROID support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18463
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `examples/visual_gen/models/cosmos3/prompts/action_edge_policy_droid.json`, `examples/visual_gen/models/cosmos3/prompts/action_forward_dynamics.json`, `examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json` and 17 files; associated commits `515b984dc921`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +2565/-825, 4599 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +825/-540 (1365 lines); hunks: -18,6 +18,7; -52,16 +53,17 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, default_negative_prompt, _resolve_use_system_prompt, _validate_request_compatibility, touching `tqdm, default_negative_prompt, _resolve_use_system_prompt`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` modified +121/-83 (204 lines); hunks: -5,8 +5,6; -15,8 +13,6; symbols: resolve_raw_action_dim, action_aspect_ratio_label, build_action_json_prompt, load_action_tensor, touching `resolve_raw_action_dim, action_aspect_ratio_label, build_action_json_prompt`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +165/-13 (178 lines); hunks: -22,7 +22,6; -324,10 +323,98 @@ def _validate_non_negative_frames(value: Any) -> None:; symbols: _validate_non_negative_frames, Cosmos3PolicyDomainPreset, resolve_checkpoint_policy_defaults, Cosmos3DomainPreset, touching `_validate_non_negative_frames, Cosmos3PolicyDomainPreset, resolve_checkpoint_policy_defaults`; `examples/visual_gen/models/cosmos3/cosmos3.py` modified +42/-17 (59 lines); hunks: -132,6 +132,13 @@ def load_prompt_file(path: str) -> Dict[str, Any]:; -245,8 +252,8 @@ def _validate_action_args(; symbols: load_prompt_file, _validate_action_args, _resolved_output_path, _default_action_output_path, touching `load_prompt_file, _validate_action_args, _resolved_output_path`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +825/-540 (1365 lines); hunks: -18,6 +18,7; -52,16 +53,17 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, default_negative_prompt, _resolve_use_system_prompt, _validate_request_compatibility
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` modified +121/-83 (204 lines); hunks: -5,8 +5,6; -15,8 +13,6; symbols: resolve_raw_action_dim, action_aspect_ratio_label, build_action_json_prompt, load_action_tensor
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +165/-13 (178 lines); hunks: -22,7 +22,6; -324,10 +323,98 @@ def _validate_non_negative_frames(value: Any) -> None:; symbols: _validate_non_negative_frames, Cosmos3PolicyDomainPreset, resolve_checkpoint_policy_defaults, Cosmos3DomainPreset
  - `examples/visual_gen/models/cosmos3/cosmos3.py` modified +42/-17 (59 lines); hunks: -132,6 +132,13 @@ def load_prompt_file(path: str) -> Dict[str, Any]:; -245,8 +252,8 @@ def _validate_action_args(; symbols: load_prompt_file, _validate_action_args, _resolved_output_path, _default_action_output_path
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +25/-1 (26 lines); hunks: -16,6 +16,7; -130,9 +131,32 @@ class Cosmos3ArchRecipe:; symbols: Cosmos3ArchRecipe, resolve_arch_recipe, backbone_type_heuristic
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -18,6 +18,7 @@
+from dataclasses import dataclass
@@ -52,16 +53,17 @@ def tqdm(iterable, **kwargs):
-    DEFAULT_ACTION_VIEW_POINT,
+    ACTION_MODE_POLICY,
-    build_action_json_prompt,
+    crop_action_latent,
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py
@@ -5,8 +5,6 @@
-import json
-import math
@@ -15,8 +13,6 @@
-from tensorrt_llm.logger import logger
@@ -99,79 +95,10 @@ def resolve_raw_action_dim(
-# Camera perspective -> framing sentence. The action model was trained on these
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py
@@ -22,7 +22,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +825/-540; `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` modified +121/-83; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +165/-13; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +25/-1
  - docs: `examples/visual_gen/models/cosmos3/cosmos3.py` modified +42/-17; `examples/visual_gen/models/cosmos3/README.md` modified +21/-2; `examples/visual_gen/models/cosmos3/prompts/action_edge_policy_droid.json` added +21/-0; `examples/visual_gen/models/cosmos3/prompts/action_forward_dynamics.json` modified +18/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18745 - [https://nvbugs/6721560][fix] Read the conditioning image in the three stale callers…

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18745
- Status/date: merged / 2026-09-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`; associated commits `d01b961de250`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +14/-6, 57 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +10/-4 (14 lines); hunks: -624,7 +624,10 @@ def _run_cosmos3_i2v_4step_lpips_pipeline(image_path):; -664,7 +667,7 @@ def test_cosmos3_i2v_4step_lpips_against_golden(_visual_gen_...; symbols: _run_cosmos3_i2v_4step_lpips_pipeline, test_cosmos3_i2v_4step_lpips_against_golden, test_cosmos3_edge_i2v_lpips_against_golden, touching `_run_cosmos3_i2v_4step_lpips_pipeline, test_cosmos3_i2v_4step_lpips_against_golden, test_cosmos3_edge_i2v_lpips_against_golden`.
- Code diff details:
  - `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +10/-4 (14 lines); hunks: -624,7 +624,10 @@ def _run_cosmos3_i2v_4step_lpips_pipeline(image_path):; -664,7 +667,7 @@ def test_cosmos3_i2v_4step_lpips_against_golden(_visual_gen_...; symbols: _run_cosmos3_i2v_4step_lpips_pipeline, test_cosmos3_i2v_4step_lpips_against_golden, test_cosmos3_edge_i2v_lpips_against_golden
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py
@@ -624,7 +624,10 @@ def _run_cosmos3_i2v_4step_lpips_pipeline(image_path):
-                    image=image_path,
+                    # forward() takes an encoded reference, not a path: the serve
+                    # path resolves MediaRef to bytes on the coordinator, so
+                    # direct callers read the file themselves.
+                    image=image_path.read_bytes(),
@@ -664,7 +667,7 @@ def test_cosmos3_i2v_4step_lpips_against_golden(_visual_gen_deps, request, tmp_p
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +10/-4
- Risk and verification: The selected diff files include tests in `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18477 - [TRTLLM-14645][fix] VisualGen: cross-hardware CPU RNG for pipeline noise

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18477
- Status/date: merged / 2026-09-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; associated commits `adfc41e28ac0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +80/-32, 411 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +3/-2 (5 lines); hunks: -43,6 +43,7 @@ def tqdm(iterable, **kwargs):; -2580,7 +2581,7 @@ def forward(; symbols: tqdm, forward, _forward_transfer, touching `tqdm, forward, _forward_transfer`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +3/-2 (5 lines); hunks: -43,6 +43,7 @@ def tqdm(iterable, **kwargs):; -2580,7 +2581,7 @@ def forward(; symbols: tqdm, forward, _forward_transfer
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -43,6 +43,7 @@ def tqdm(iterable, **kwargs):
+    make_noise_generator,
@@ -2580,7 +2581,7 @@ def forward(
-        generator = torch.Generator(device=self.device).manual_seed(seed)
+        generator = make_noise_generator(seed, self.device)
@@ -2976,7 +2977,7 @@ def _forward_transfer(
-        generator = torch.Generator(device=self.device).manual_seed(seed)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18733 - [TRTLLM-16194][feat] Add MiniMax H3 support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18733
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`; associated commits `61154e9f3f8d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +5367/-76, 5899 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +2/-1 (3 lines); hunks: -1519,6 +1519,7 @@ def _policy_reference_forward(transformer, inputs: dict[st...; -1619,7 +1620,7 @@ def test_policy_droid_joint_transformer_parity(self):; symbols: _policy_reference_forward, test_policy_droid_joint_transformer_parity, touching `_policy_reference_forward, test_policy_droid_joint_transformer_parity`; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` added +877/-0 (877 lines); hunks: -0,0 +1,877; symbols: MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length, apply_minimax_h3_rotary_emb, touching `MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length`; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` added +824/-0 (824 lines); hunks: -0,0 +1,824; symbols: _component_skipped, _load_keyframe_image, _check_denoise_step, MiniMaxH3Pipeline, touching `_component_skipped, _load_keyframe_image, _check_denoise_step`; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py` added +418/-0 (418 lines); hunks: -0,0 +1,418; symbols: MiniMaxH3PackedSequence, resolve_canvas_size, align_num_frames, video_latent_num_frames, touching `MiniMaxH3PackedSequence, resolve_canvas_size, align_num_frames`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +2/-1 (3 lines); hunks: -1519,6 +1519,7 @@ def _policy_reference_forward(transformer, inputs: dict[st...; -1619,7 +1620,7 @@ def test_policy_droid_joint_transformer_parity(self):; symbols: _policy_reference_forward, test_policy_droid_joint_transformer_parity
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` added +877/-0 (877 lines); hunks: -0,0 +1,877; symbols: MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length, apply_minimax_h3_rotary_emb
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` added +824/-0 (824 lines); hunks: -0,0 +1,824; symbols: _component_skipped, _load_keyframe_image, _check_denoise_step, MiniMaxH3Pipeline
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py` added +418/-0 (418 lines); hunks: -0,0 +1,418; symbols: MiniMaxH3PackedSequence, resolve_canvas_size, align_num_frames, video_latent_num_frames
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/__init__.py` added +22/-0 (22 lines); hunks: -0,0 +1,22
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_edge.py
@@ -1519,6 +1519,7 @@ def _policy_reference_forward(transformer, inputs: dict[str, object]):
+            return_dict=False,
@@ -1619,7 +1620,7 @@ def test_policy_droid_joint_transformer_parity(self):
-        is pinned Diffusers 0.39.0 with identical synthetic weights and packed
+        is pinned Diffusers 0.40.0 with identical synthetic weights and packed
diff -- tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py
@@ -0,0 +1,877 @@
+# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py
@@ -0,0 +1,824 @@
+# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +2/-1
  - runtime: `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` added +877/-0; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` added +824/-0; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py` added +418/-0; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/__init__.py` added +22/-0; `tensorrt_llm/_torch/visual_gen/models/glm_image/pipeline_glm_image.py` modified +9/-0; `tensorrt_llm/_torch/visual_gen/models/__init__.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18632 - [TRTLLM-16122][feat] Refine VisualGen serve benching

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18632
- Status/date: merged / 2026-09-13
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json`; associated commits `5dc504668e10`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +2574/-579, 3610 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json` modified +1/-1 (2 lines); hunks: -1,5 +1,5; `tensorrt_llm/serve/scripts/benchmark_visual_gen.py` modified +1625/-449 (2074 lines); hunks: -19,93 +19,801; -137,533 +845,1001 @@ def _parse_server_timing_header(headers: Any) -> dict[s...; symbols: _scalar_param_fields, _reject_request_only_key, VisualGenBenchRequest, VisualGenBenchWorkload, touching `_scalar_param_fields, _reject_request_only_key, VisualGenBenchRequest`; `tensorrt_llm/serve/scripts/BENCHMARKING_VISUAL_GEN.md` added +173/-0 (173 lines); hunks: -0,0 +1,173; `tensorrt_llm/serve/visual_gen_metrics.py` modified +14/-1 (15 lines); hunks: -10,7 +10,9; -19,16 +21,27 @@ def build_visual_gen_server_timings(; symbols: build_visual_gen_server_timings, touching `build_visual_gen_server_timings`.
- Code diff details:
  - `examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json` modified +1/-1 (2 lines); hunks: -1,5 +1,5
  - `tensorrt_llm/serve/scripts/benchmark_visual_gen.py` modified +1625/-449 (2074 lines); hunks: -19,93 +19,801; -137,533 +845,1001 @@ def _parse_server_timing_header(headers: Any) -> dict[s...; symbols: _scalar_param_fields, _reject_request_only_key, VisualGenBenchRequest, VisualGenBenchWorkload
  - `tensorrt_llm/serve/scripts/BENCHMARKING_VISUAL_GEN.md` added +173/-0 (173 lines); hunks: -0,0 +1,173
  - `tensorrt_llm/serve/visual_gen_metrics.py` modified +14/-1 (15 lines); hunks: -10,7 +10,9; -19,16 +21,27 @@ def build_visual_gen_server_timings(; symbols: build_visual_gen_server_timings
  - `tensorrt_llm/visual_gen/output.py` modified +2/-3 (5 lines); hunks: -67,9 +67,8 @@ class VisualGenMetrics:; symbols: VisualGenMetrics
- Key code excerpts:

```diff
diff -- examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json
@@ -1,5 +1,5 @@
-    "model_mode": "image2video",
+    "model_mode": "video2video",
diff -- tensorrt_llm/serve/scripts/benchmark_visual_gen.py
@@ -19,93 +19,801 @@
-        --model Wan-AI/Wan2.2-T2V-A14B-Diffusers \
-        --backend openai-videos \
-        --prompt "A cat playing in the park" \
-        --num-prompts 5 \
-        --size 480x832 \
-        --num-frames 81 \
diff -- tensorrt_llm/serve/scripts/BENCHMARKING_VISUAL_GEN.md
@@ -0,0 +1,173 @@
+# Benchmarking VisualGen
+`tensorrt_llm.serve.scripts.benchmark_visual_gen` drives a running `trtllm-serve` VisualGen
+server over its OpenAI-compatible endpoints and reports latency and throughput.
+'''bash
```

- Extracted files (not manually reviewed):
  - docs: `examples/visual_gen/models/cosmos3/prompts/action_inverse_dynamics.json` modified +1/-1
  - runtime: `tensorrt_llm/serve/scripts/benchmark_visual_gen.py` modified +1625/-449; `tensorrt_llm/serve/scripts/BENCHMARKING_VISUAL_GEN.md` added +173/-0; `tensorrt_llm/serve/visual_gen_metrics.py` modified +14/-1; `tensorrt_llm/visual_gen/output.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/serve/scripts/benchmark_visual_gen.py`, `tensorrt_llm/serve/scripts/BENCHMARKING_VISUAL_GEN.md`, `tensorrt_llm/serve/visual_gen_metrics.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19054 - [TRTLLM-16326][test] Fail VisualGen tests on missing checkpoints/deps

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19054
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` and 6 files; associated commits `0529dffce160`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 70 files, +660/-1678, 5150 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +20/-41 (61 lines); hunks: -23,30 +23,23; -55,7 +48,7; symbols: _distributed_worker, run_test_in_distributed, _logic_cosmos3_attn2d_ulysses_vs_single_gpu, TestCosmos3TransformerParallel, touching `_distributed_worker, run_test_in_distributed, _logic_cosmos3_attn2d_ulysses_vs_single_gpu`; `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` modified +7/-32 (39 lines); hunks: -5,17 +5,13; -30,11 +26,11; symbols: _cleanup_gpu, _llm_models_root, _checkpoint, _make_pipeline, touching `_cleanup_gpu, _llm_models_root, _checkpoint`; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +5/-28 (33 lines); hunks: -18,10 +18,6; -37,6 +33,7; symbols: _cleanup_gpu, _llm_models_root, _checkpoint, _require_checkpoint, touching `_cleanup_gpu, _llm_models_root, _checkpoint`; `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +5/-28 (33 lines); hunks: -11,21 +11,17; -57,24 +53,6 @@ def _cleanup_gpu():; symbols: _cleanup_gpu, _llm_models_root, _checkpoint, _transformer_config_path, touching `_cleanup_gpu, _llm_models_root, _checkpoint`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +20/-41 (61 lines); hunks: -23,30 +23,23; -55,7 +48,7; symbols: _distributed_worker, run_test_in_distributed, _logic_cosmos3_attn2d_ulysses_vs_single_gpu, TestCosmos3TransformerParallel
  - `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` modified +7/-32 (39 lines); hunks: -5,17 +5,13; -30,11 +26,11; symbols: _cleanup_gpu, _llm_models_root, _checkpoint, _make_pipeline
  - `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +5/-28 (33 lines); hunks: -18,10 +18,6; -37,6 +33,7; symbols: _cleanup_gpu, _llm_models_root, _checkpoint, _require_checkpoint
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +5/-28 (33 lines); hunks: -11,21 +11,17; -57,24 +53,6 @@ def _cleanup_gpu():; symbols: _cleanup_gpu, _llm_models_root, _checkpoint, _transformer_config_path
  - `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +11/-11 (22 lines); hunks: -39,11 +39,11; -175,7 +175,7 @@ def _run_cosmos3_lpips_pipeline(num_frames, video=None):; symbols: _run_cosmos3_lpips_pipeline, _generate_cosmos3_lpips_video, _cosmos3_v2v_lpips_reference_bytes, _generate_cosmos3_feature_image
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -23,30 +23,23 @@
-try:
-    from tensorrt_llm._torch.visual_gen.config import (
-        AttentionConfig,
-        DiffusionModelConfig,
-        TorchCompileConfig,
-    )
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py
@@ -5,17 +5,13 @@
-with offloading must raise. These skip unless the checkpoint is available.
+with offloading must raise.
-Override checkpoint path:
-    DIFFUSION_MODEL_PATH_COSMOS3=/path/to/cosmos3 \\
-        pytest tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py -v -s
@@ -30,11 +26,11 @@
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py
@@ -18,10 +18,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +20/-41; `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py` modified +7/-32; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +5/-28; `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +5/-28; `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +11/-11; `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +3/-14
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_t2v_offload.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18909 - [None][fix] Preserve caller-supplied Cosmos3 prompt metadata

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18909
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; associated commits `0f89724b8cba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +77/-24, 195 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +16/-13 (29 lines); hunks: -1109,6 +1109,9 @@ def _apply_metadata_templates(; -1137,7 +1140,7 @@ def _format_prompt_with_metadata(; symbols: _apply_metadata_templates, _format_prompt_with_metadata, _tokenize_request_prompts, touching `_apply_metadata_templates, _format_prompt_with_metadata, _tokenize_request_prompts`; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +61/-11 (72 lines); hunks: -352,7 +352,7 @@ def test_templates_disabled_returns_prompt_only(self, cosmos...; -433,6 +433,27 @@ def test_system_prompt_omitted_when_disabled(self, cosmos3_...; symbols: test_templates_disabled_returns_prompt_only, test_empty_prompt_with_templates, test_system_prompt_omitted_when_disabled, TestFormatPromptWithMetadataJson, touching `test_templates_disabled_returns_prompt_only, test_empty_prompt_with_templates, test_system_prompt_omitted_when_disabled`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +16/-13 (29 lines); hunks: -1109,6 +1109,9 @@ def _apply_metadata_templates(; -1137,7 +1140,7 @@ def _format_prompt_with_metadata(; symbols: _apply_metadata_templates, _format_prompt_with_metadata, _tokenize_request_prompts
  - `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +61/-11 (72 lines); hunks: -352,7 +352,7 @@ def test_templates_disabled_returns_prompt_only(self, cosmos...; -433,6 +433,27 @@ def test_system_prompt_omitted_when_disabled(self, cosmos3_...; symbols: test_templates_disabled_returns_prompt_only, test_empty_prompt_with_templates, test_system_prompt_omitted_when_disabled, TestFormatPromptWithMetadataJson
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -1109,6 +1109,9 @@ def _apply_metadata_templates(
+        if duration_template is None and resolution_template is None:
+            return prompt
@@ -1137,7 +1140,7 @@ def _format_prompt_with_metadata(
-        """Apply cosmos-framework-style metadata to plain text or JSON prompts."""
+        """Fill missing JSON metadata or append it to a plain-text prompt."""
@@ -1146,22 +1149,23 @@ def _format_prompt_with_metadata(
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py
@@ -352,7 +352,7 @@ def test_templates_disabled_returns_prompt_only(self, cosmos3_format_pipeline):
-        assert result == "Plain prompt."
+        assert result == "Plain prompt"
@@ -433,6 +433,27 @@ def test_system_prompt_omitted_when_disabled(self, cosmos3_format_pipeline):
+    def test_templates_disabled_preserves_structured_prompt_byte_for_byte(
+        self, cosmos3_format_pipeline
+    ):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +16/-13
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +61/-11
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19259 - [None][test] Enable Wan2.2 Rubin QA coverage and add Cosmos3 Super example

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19259
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`; associated commits `b5011b14415d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +78/-15, 261 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +25/-8 (33 lines); hunks: -22,6 +22,7; -427,17 +428,33 @@ def test_cosmos3_nano_t2i_lpips_against_golden(_visual_gen...; symbols: test_cosmos3_nano_t2i_lpips_against_golden, test_cosmos3_example, _cosmos3_example_deps, touching `test_cosmos3_nano_t2i_lpips_against_golden, test_cosmos3_example, _cosmos3_example_deps`.
- Code diff details:
  - `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +25/-8 (33 lines); hunks: -22,6 +22,7; -427,17 +428,33 @@ def test_cosmos3_nano_t2i_lpips_against_golden(_visual_gen...; symbols: test_cosmos3_nano_t2i_lpips_against_golden, test_cosmos3_example, _cosmos3_example_deps
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py
@@ -22,6 +22,7 @@
+from defs import conftest
@@ -427,17 +428,33 @@ def test_cosmos3_nano_t2i_lpips_against_golden(_visual_gen_deps, tmp_path):
-def test_cosmos3_example(_visual_gen_deps, llm_root, llm_venv):
-    """Run examples/visual_gen/models/cosmos3/cosmos3.py with FP8 config end-to-end.
+@pytest.fixture
+def _cosmos3_example_deps(request, model_subpath):
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +25/-8
- Risk and verification: The selected diff files include tests in `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19097 - [NVBUG-6762388][fix] enable Cosmos3 Edge Diffusers parity

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19097
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`; associated commits `07243d644d37`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +14/-24, 101 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +10/-16 (26 lines); hunks: -12,7 +12,6; -1569,29 +1568,25 @@ def _policy_parity_stats(actual: torch.Tensor, expected:...; symbols: _policy_parity_stats, TestDiffusersParity, test_per_step_velocity_parity, test_policy_droid_joint_transformer_parity, touching `_policy_parity_stats, TestDiffusersParity, test_per_step_velocity_parity`; `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py` modified +4/-8 (12 lines); hunks: -1,11 +1,10; -16,7 +15,6; symbols: main, touching `main`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +10/-16 (26 lines); hunks: -12,7 +12,6; -1569,29 +1568,25 @@ def _policy_parity_stats(actual: torch.Tensor, expected:...; symbols: _policy_parity_stats, TestDiffusersParity, test_per_step_velocity_parity, test_policy_droid_joint_transformer_parity
  - `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py` modified +4/-8 (12 lines); hunks: -1,11 +1,10; -16,7 +15,6; symbols: main
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_edge.py
@@ -12,7 +12,6 @@
-import os
@@ -1569,29 +1568,25 @@ def _policy_parity_stats(actual: torch.Tensor, expected: torch.Tensor) -> dict[s
-    """Per-step velocity parity against Diffusers.
+    """Per-step velocity parity against the installed Diffusers package.
-    Edge checkpoint parity uses the first Diffusers revision with the Edge
-    classes and remains an explicitly gated diagnostic. Policy action parity
diff -- tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py
@@ -1,11 +1,10 @@
-"""Per-step Edge transformer parity: TRT-LLM vs diffusers main.
+"""Per-step Edge transformer parity against installed Diffusers.
-Not a pytest module — run as a subprocess by test_cosmos3_edge.py, because
-diffusers main (>= 0.40, first with the Edge classes) cannot be imported into
-a process that already imported the pinned diffusers.
-Usage: DIFFUSERS_MAIN_PATH=/path/to/diffusers python cosmos3_edge_diffusers_parity.py <ckpt>
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +10/-16; `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py` modified +4/-8
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`, `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19532 - [None][fix] Compute the Cosmos3 rotary table with a broadcast multiply, not a K=1 matmul

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19532
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; associated commits `c76f4a856447`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +86/-3, 107 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +8/-3 (11 lines); hunks: -996,9 +996,14 @@ def forward(self, x, position_ids):; symbols: forward, touching `forward`; `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +78/-0 (78 lines); hunks: -28,6 +28,7; -854,3 +855,80 @@ def test_constructs_without_audio_or_action_towers(self):; symbols: test_constructs_without_audio_or_action_towers, TestRotaryTablePrecision, _require_tf32_capable_cuda, _rotary, touching `test_constructs_without_audio_or_action_towers, TestRotaryTablePrecision, _require_tf32_capable_cuda`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +8/-3 (11 lines); hunks: -996,9 +996,14 @@ def forward(self, x, position_ids):; symbols: forward
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +78/-0 (78 lines); hunks: -28,6 +28,7; -854,3 +855,80 @@ def test_constructs_without_audio_or_action_towers(self):; symbols: test_constructs_without_audio_or_action_towers, TestRotaryTablePrecision, _require_tf32_capable_cuda, _rotary
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -996,9 +996,14 @@ def forward(self, x, position_ids):
-        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)
-        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
+        position_ids_expanded = position_ids[:, :, None, :]  # shape (3, bs, 1, positions)
+        # The diffusers/transformers reference writes this outer product as
+        # `inv_freq @ position_ids`. That is a K=1 GEMM, and a GEMM may run in
+        # TF32, which cannot represent positions above 2048 and skews the
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py
@@ -28,6 +28,7 @@
+    Qwen3VLTextRotaryEmbedding,
@@ -854,3 +855,80 @@ def test_constructs_without_audio_or_action_towers(self):
+class TestRotaryTablePrecision:
+    """The mRoPE angle table must stay fp32-accurate when fp32 GEMMs run in TF32.
+    NGC PyTorch images set TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1. Positions above
+    2048 do not fit TF32's 10-bit mantissa, so a table built as a K=1 matmul is
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +8/-3
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py` modified +78/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19504 - [None][fix] Cosmos3: pin cosmos_guardrail 0.3.2, fetch only the guardrail files it loads, fix the install hint

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19504
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_guardrails.py`; associated commits `0d3bbd257d35`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +135/-13, 191 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py` modified +18/-11 (29 lines); hunks: -24,31 +24,38; symbols: download_guardrail_checkpoint, check_video_safety, touching `download_guardrail_checkpoint, check_video_safety`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-1 (3 lines); hunks: -755,7 +755,8 @@ def load_standard_components(; symbols: load_standard_components, touching `load_standard_components`; `examples/visual_gen/models/cosmos3/README.md` modified +1/-1 (2 lines); hunks: -26,7 +26,7 @@ Pass the Hub ID or local path via `--model`:; `tests/unittest/_torch/visual_gen/test_cosmos3_guardrails.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: _RecordingSnapshotDownload, __init__, __call__, _GatedRepo, touching `_RecordingSnapshotDownload, __init__, __call__`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py` modified +18/-11 (29 lines); hunks: -24,31 +24,38; symbols: download_guardrail_checkpoint, check_video_safety
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-1 (3 lines); hunks: -755,7 +755,8 @@ def load_standard_components(; symbols: load_standard_components
  - `examples/visual_gen/models/cosmos3/README.md` modified +1/-1 (2 lines); hunks: -26,7 +26,7 @@ Pass the Hub ID or local path via `--model`:
  - `tests/unittest/_torch/visual_gen/test_cosmos3_guardrails.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: _RecordingSnapshotDownload, __init__, __call__, _GatedRepo
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py
@@ -24,31 +24,38 @@
+# The guardrail repo carries ~17 GB of Cosmos 1.0-era checkpoints that
+# CosmosSafetyChecker no longer instantiates; fetch only what it loads.
+GUARDRAIL_ALLOW_PATTERNS = ["blocklist/*", "face_blur_filter/*"]
+    kwargs = dict(
+        repo_id=GUARDRAIL_HF_REPO,
+        revision=GUARDRAIL_REVISION,
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -755,7 +755,8 @@ def load_standard_components(
-                    "- `pip install cosmos_guardrail==0.3.0 && pip uninstall opencv-python`"
+                    "- `pip install cosmos_guardrail==0.3.2 && pip uninstall opencv-python "
+                    "&& pip install opencv-python-headless`"
diff -- examples/visual_gen/models/cosmos3/README.md
@@ -26,7 +26,7 @@ Pass the Hub ID or local path via `--model`:
-pip install cosmos_guardrail==0.3.0 && pip uninstall opencv-python
+pip install cosmos_guardrail==0.3.2 && pip uninstall opencv-python && pip install opencv-python-headless
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_guardrails.py
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/guardrails.py` modified +18/-11; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +2/-1
  - docs: `examples/visual_gen/models/cosmos3/README.md` modified +1/-1
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_guardrails.py` added +113/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_guardrails.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18705 - [https://nvbugs/6720547][fix] Exclude padded Cosmos3 text from sequence-parallel attention

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18705
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`; associated commits `8a3c90311ea9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +1326/-104, 1826 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +191/-66 (257 lines); hunks: -17,7 +17,7; -61,6 +61,32 @@ def apply_pretrained_config_compat_defaults(; symbols: apply_pretrained_config_compat_defaults, _resolve_cosmos3_cross_attention_backend, _noop_offload_context, __init__, touching `apply_pretrained_config_compat_defaults, _resolve_cosmos3_cross_attention_backend, _noop_offload_context`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +14/-5 (19 lines); hunks: -2742,7 +2742,10 @@ def diffuse_transfer(; -2752,10 +2755,13 @@ def run_branch(; symbols: diffuse_transfer, run_branch, touching `diffuse_transfer, run_branch`; `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +197/-1 (198 lines); hunks: -31,7 +31,10; -159,6 +162,57; symbols: test_cosmos3_cross_attention_backend_resolution, test_cosmos3_cross_attention_rejects_cute_dsl_with_attention2d, test_cute_dsl_ulysses_backend_rejected, _cleanup_mpi_env, touching `test_cosmos3_cross_attention_backend_resolution, test_cosmos3_cross_attention_rejects_cute_dsl_with_attention2d, test_cute_dsl_ulysses_backend_rejected`; `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +33/-1 (34 lines); hunks: -147,17 +147,23 @@ def __init__(self):; -166,12 +172,18 @@ def forward(self, *, hidden_states, timestep, raw_timestep...; symbols: __init__, reset_cache, forward, test_interval_switches_branch_counts, touching `__init__, reset_cache, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +191/-66 (257 lines); hunks: -17,7 +17,7; -61,6 +61,32 @@ def apply_pretrained_config_compat_defaults(; symbols: apply_pretrained_config_compat_defaults, _resolve_cosmos3_cross_attention_backend, _noop_offload_context, __init__
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +14/-5 (19 lines); hunks: -2742,7 +2742,10 @@ def diffuse_transfer(; -2752,10 +2755,13 @@ def run_branch(; symbols: diffuse_transfer, run_branch
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +197/-1 (198 lines); hunks: -31,7 +31,10; -159,6 +162,57; symbols: test_cosmos3_cross_attention_backend_resolution, test_cosmos3_cross_attention_rejects_cute_dsl_with_attention2d, test_cute_dsl_ulysses_backend_rejected, _cleanup_mpi_env
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +33/-1 (34 lines); hunks: -147,17 +147,23 @@ def __init__(self):; -166,12 +172,18 @@ def forward(self, *, hidden_states, timestep, raw_timestep...; symbols: __init__, reset_cache, forward, test_interval_switches_branch_counts
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -17,7 +17,7 @@
-from typing import Callable, ContextManager, Optional, Tuple, TypeVar
+from typing import Any, Callable, ContextManager, Optional, Tuple, TypeVar
@@ -61,6 +61,32 @@ def apply_pretrained_config_compat_defaults(
+def _resolve_cosmos3_cross_attention_backend(
+    backend: str,
+    visual_gen_mapping: Optional[Any],
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -2742,7 +2742,10 @@ def diffuse_transfer(
-        branch_caches: dict[str, tuple[Any, Any]] = {}
+        branch_caches: dict[
+            str,
+            tuple[Any, Any, torch.Tensor | None, list[int] | None, bool | None],
+        ] = {}
@@ -2752,10 +2755,13 @@ def run_branch(
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -31,7 +31,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +191/-66; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +14/-5
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +197/-1; `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +33/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17476 - [None][feat] Load static FP8 Cosmos3 Nano/Super checkpoints without re-quantizing them

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17476
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml`, `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/step_precision.py` and 13 files; associated commits `ace058d1f5f1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +3381/-66, 3841 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/step_precision.py` added +257/-0 (257 lines); hunks: -0,0 +1,257; symbols: StepPrecisionPolicy, parse_diffusion_step_policy, _parse_step_range, StepPrecisionController, touching `StepPrecisionPolicy, parse_diffusion_step_policy, _parse_step_range`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +144/-9 (153 lines); hunks: -31,6 +31,11; -61,6 +66,27 @@ def apply_pretrained_config_compat_defaults(; symbols: apply_pretrained_config_compat_defaults, uses_static_fp8, _resolve_cosmos3_cross_attention_backend, __init__, touching `apply_pretrained_config_compat_defaults, uses_static_fp8, _resolve_cosmos3_cross_attention_backend`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +50/-18 (68 lines); hunks: -780,8 +780,14 @@ def default_warmup_num_frames(self):; -2231,6 +2237,21 @@ def _prepare_request_latents(; symbols: default_warmup_num_frames, default_warmup_steps, default_generation_params, _prepare_request_latents, touching `default_warmup_num_frames, default_warmup_steps, default_generation_params`; `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml` added +40/-0 (40 lines); hunks: -0,0 +1,40.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/step_precision.py` added +257/-0 (257 lines); hunks: -0,0 +1,257; symbols: StepPrecisionPolicy, parse_diffusion_step_policy, _parse_step_range, StepPrecisionController
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +144/-9 (153 lines); hunks: -31,6 +31,11; -61,6 +66,27 @@ def apply_pretrained_config_compat_defaults(; symbols: apply_pretrained_config_compat_defaults, uses_static_fp8, _resolve_cosmos3_cross_attention_backend, __init__
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +50/-18 (68 lines); hunks: -780,8 +780,14 @@ def default_warmup_num_frames(self):; -2231,6 +2237,21 @@ def _prepare_request_latents(; symbols: default_warmup_num_frames, default_warmup_steps, default_generation_params, _prepare_request_latents
  - `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml` added +40/-0 (40 lines); hunks: -0,0 +1,40
  - `examples/visual_gen/models/cosmos3/README.md` modified +29/-0 (29 lines); hunks: -21,6 +21,35 @@ Pass the Hub ID or local path via `--model`:
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/step_precision.py
@@ -0,0 +1,257 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Per-denoising-step activation precision for static-FP8 Cosmos3.
+A ModelOpt-calibrated checkpoint carries one activation scale per projection,
+taken as a max over the whole sampling trajectory. That single scale fits the
+outer denoising steps worst, so this module lets those steps run the resident
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -31,6 +31,11 @@
+from tensorrt_llm._torch.visual_gen.models.cosmos3.step_precision import (
+    StepPrecisionController,
+    install_step_precision,
+    parse_diffusion_step_policy,
+)
@@ -61,6 +66,27 @@ def apply_pretrained_config_compat_defaults(
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -780,8 +780,14 @@ def default_warmup_num_frames(self):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/step_precision.py` added +257/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +144/-9; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +50/-18
  - docs: `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml` added +40/-0; `examples/visual_gen/models/cosmos3/README.md` modified +29/-0; `examples/visual_gen/models/cosmos3/cosmos3.py` modified +12/-0
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py` added +560/-0; `tests/unittest/_torch/visual_gen/test_cosmos3_step_precision.py` added +453/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_step_precision.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19237 - [None][feat] Split VisualGen LPIPS golden media by model family and refresh goldens

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19237
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip`; associated commits `4ea5b0c7fd9c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +125/-91, 397 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` modified +7/-4 (11 lines); hunks: -1,7 +1,7; -20,8 +20,11; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json` modified +5/-5 (10 lines); hunks: -28,11 +28,11; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` added +3/-0 (3 lines); hunks: -0,0 +1,3.
- Code diff details:
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` modified +7/-4 (11 lines); hunks: -1,7 +1,7; -20,8 +20,11
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json` modified +5/-5 (10 lines); hunks: -28,11 +28,11
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` added +3/-0 (3 lines); hunks: -0,0 +1,3
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json
@@ -1,7 +1,7 @@
-  "source": "TensorRT-LLM VisualGen",
+  "source": "TensorRT-LLM VisualGen (self-golden)",
@@ -20,8 +20,11 @@
-  "tensorrt_llm_version": "1.3.0rc21",
-  "tensorrt_llm_commit": "b2131b181f5be6717cd302a0b53c22c6a70c65b3",
+  "tensorrt_llm_version": "1.4.0rc0",
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json
@@ -28,11 +28,11 @@
-  "threshold_rationale": "self-regeneration distance on the cutting host; threshold kept at the pre-existing gate for this test",
+  "threshold_rationale": "self-regeneration golden from DGX_B200-PyTorch-Post-Merge-1 CI; threshold kept at the pre-existing gate for this test",
-  "tensorrt_llm_version": "1.3.0rc25",
-  "tensorrt_llm_commit": "a4ed9a9c13a69b3c024debd0d83e12c8c734bf95",
-  "environment": "Native build, no container; NVIDIA B300 (sm103). Generation pins float32_matmul_precision('highest') (see _lpips_pinned_fp32_matmul_precision), which makes the t
-  "sha256": "32c080983eb8d94d1da5d21378ea87912dadf018f00f15123a33f000640341ad"
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip
@@ -0,0 +1,3 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` modified +7/-4; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json` modified +5/-5; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` added +3/-0
- Risk and verification: The selected diff files include tests in `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_fp8_blockwise_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20203 - [https://nvbugs/6908030][test] Use IPv4 loopback for VisualGen test rendezvous

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20203
- Status/date: merged / 2026-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `3af95a0e99e2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +26/-26, 234 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +1/-1 (2 lines); hunks: -225,7 +225,7 @@ def _cleanup_mpi_env():; symbols: _cleanup_mpi_env, init_distributed_worker, touching `_cleanup_mpi_env, init_distributed_worker`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +1/-1 (2 lines); hunks: -225,7 +225,7 @@ def _cleanup_mpi_env():; symbols: _cleanup_mpi_env, init_distributed_worker
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -225,7 +225,7 @@ def _cleanup_mpi_env():
-    os.environ["MASTER_ADDR"] = "localhost"
+    os.environ["MASTER_ADDR"] = "127.0.0.1"
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20214 - [TRTLLM-15864][chore] Consolidate the VisualGen attention domain under _torch/visual_gen/attention/

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20214
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `57aef0357b9a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +187/-164, 1055 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +1/-1 (2 lines); hunks: -30,14 +30,14; `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +3/-3 (6 lines); hunks: -44,10 +44,10; -680,7 +680,7 @@ def _logic_cosmos3_ulysses_vs_single_gpu(rank, world_size):; symbols: _logic_cosmos3_ulysses_vs_single_gpu, touching `_logic_cosmos3_ulysses_vs_single_gpu`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +1/-1 (2 lines); hunks: -30,14 +30,14
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +3/-3 (6 lines); hunks: -44,10 +44,10; -680,7 +680,7 @@ def _logic_cosmos3_ulysses_vs_single_gpu(rank, world_size):; symbols: _logic_cosmos3_ulysses_vs_single_gpu
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -30,14 +30,14 @@
+from tensorrt_llm._torch.visual_gen.attention.attention import Attention, QKVMode
-from tensorrt_llm._torch.visual_gen.modules.attention import Attention, QKVMode
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -44,10 +44,10 @@
-    from tensorrt_llm._torch.visual_gen.attention_backend.flash_attn4 import (
+    from tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4 import (
-    from tensorrt_llm._torch.visual_gen.attention_backend.parallel import (
+    from tensorrt_llm._torch.visual_gen.attention.backends.parallel import (
@@ -680,7 +680,7 @@ def _logic_cosmos3_ulysses_vs_single_gpu(rank, world_size):
-    from tensorrt_llm._torch.visual_gen.attention_backend import parallel as parallel_attention
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +1/-1
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20239 - [None][infra] Reuse rank processes across visual_gen multi-GPU tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20239
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `5e67a3d9a447`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1383/-1123, 3250 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +6/-49 (55 lines); hunks: -21,7 +21,6; -38,6 +37,8; symbols: _cleanup_mpi_env, init_distributed_worker, cleanup_distributed, _distributed_worker, touching `_cleanup_mpi_env, init_distributed_worker, cleanup_distributed`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +6/-49 (55 lines); hunks: -21,7 +21,6; -38,6 +37,8; symbols: _cleanup_mpi_env, init_distributed_worker, cleanup_distributed, _distributed_worker
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -21,7 +21,6 @@
-import torch.multiprocessing as mp
@@ -38,6 +37,8 @@
+from ._worker_pool import run_distributed
@@ -220,59 +221,15 @@ def _cleanup_mpi_env():
-# Distributed helpers (same pattern as test_wan_tp.py)
+# Distributed helpers
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +6/-49
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20007 - [None][feat] Run static FP8 Cosmos3 with TP/Ulysses/CFG and support the FP8 4-step distilled checkpoints

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20007
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml`, `examples/visual_gen/models/cosmos3/README.md`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py`; associated commits `dfcc6f0d95cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +538/-31, 670 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +12/-20 (32 lines); hunks: -1305,26 +1305,18 @@ def __init__(self, model_config: DiffusionModelConfig):; symbols: __init__, touching `__init__`; `examples/visual_gen/models/cosmos3/README.md` modified +21/-7 (28 lines); hunks: -23,16 +23,27 @@ Pass the Hub ID or local path via `--model`:; -41,8 +52,11 @@ equally fine; pass its directory to `--model` and omit `--rev...; `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml` modified +3/-3 (6 lines); hunks: -22,10 +22,10; `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py` modified +255/-0 (255 lines); hunks: -28,6 +28,7; -128,6 +129,12 @@ def _requires_cuda() -> None:; symbols: _requires_cuda, _requires_fp8_gpu, _tower_of, test_static_fp8_scales_match_checkpoint_calibration, touching `_requires_cuda, _requires_fp8_gpu, _tower_of`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +12/-20 (32 lines); hunks: -1305,26 +1305,18 @@ def __init__(self, model_config: DiffusionModelConfig):; symbols: __init__
  - `examples/visual_gen/models/cosmos3/README.md` modified +21/-7 (28 lines); hunks: -23,16 +23,27 @@ Pass the Hub ID or local path via `--model`:; -41,8 +52,11 @@ equally fine; pass its directory to `--model` and omit `--rev...
  - `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml` modified +3/-3 (6 lines); hunks: -22,10 +22,10
  - `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py` modified +255/-0 (255 lines); hunks: -28,6 +28,7; -128,6 +129,12 @@ def _requires_cuda() -> None:; symbols: _requires_cuda, _requires_fp8_gpu, _tower_of, test_static_fp8_scales_match_checkpoint_calibration
  - `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +247/-1 (248 lines); hunks: -37,6 +37,7; -290,6 +291,7 @@ def _make_model_config(; symbols: _make_model_config, _stabilize_model_weights, _init_static_fp8_weights, _assert_static_fp8_engaged
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -1305,26 +1305,18 @@ def __init__(self, model_config: DiffusionModelConfig):
-        if uses_static_fp8(model_config):
-            # Static FP8 puts cross-attention on SEPARATE_QKV, which the parallel
-            # wrappers treat differently from a fused QKV: Attention2D silently
-            # falls back off Ulysses rather than failing. Reject the untested
-            # combinations outright instead of degrading quietly.
-            # cp_size unifies ring and Attention2D; ring is already rejected above.
diff -- examples/visual_gen/models/cosmos3/README.md
@@ -23,16 +23,27 @@ Pass the Hub ID or local path via `--model`:
-Statically quantized (ModelOpt) FP8 builds of Nano and Super run on this path.
-Quantization is detected from the checkpoint's own metadata, so nothing has to
-be declared on the command line. The weights live on the `fp8` branch of the
-same repos as the BF16 builds rather than under a separate model ID, so select
-them with `--revision`:
+Statically quantized (ModelOpt) FP8 builds of Nano, Super, and the two 4-Step
diff -- examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml
@@ -22,10 +22,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +12/-20
  - docs: `examples/visual_gen/models/cosmos3/README.md` modified +21/-7; `examples/visual_gen/configs/cosmos3-fp8-1gpu.yaml` modified +3/-3
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py` modified +255/-0; `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +247/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20307 - [None][feat] Add Cosmos3-Edge Reasoner support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20307
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/cosmos3.py`, `tensorrt_llm/_torch/configs/cosmos3_edge.py`, `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_edge_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; associated commits `39a44fab74f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +2177/-30, 2425 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` added +1078/-0 (1078 lines); hunks: -0,0 +1,1078; symbols: _config_dtype, _cpu_int_rows, _rename_vision_module_keys, resize_positional_embeddings_packed, touching `_config_dtype, _cpu_int_rows, _rename_vision_module_keys`; `tensorrt_llm/_torch/configs/cosmos3_edge.py` added +318/-0 (318 lines); hunks: -0,0 +1,318; symbols: _as_torch_dtype, _edge_rope_parameters, _use_or_match, Cosmos3EdgeTextConfig, touching `_as_torch_dtype, _edge_rope_parameters, _use_or_match`; `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_edge_weight_mapper.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: Cosmos3EdgeHfWeightMapper, __init__, should_drop_checkpoint_key, preprocess_weights, touching `Cosmos3EdgeHfWeightMapper, __init__, should_drop_checkpoint_key`; `tensorrt_llm/_torch/configs/cosmos3.py` modified +27/-16 (43 lines); hunks: -58,25 +58,36 @@ def __post_init__(self, **kwargs):; symbols: __post_init__, from_dict, from_pretrained, _with_checkpoint_name, touching `__post_init__, from_dict, from_pretrained`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` added +1078/-0 (1078 lines); hunks: -0,0 +1,1078; symbols: _config_dtype, _cpu_int_rows, _rename_vision_module_keys, resize_positional_embeddings_packed
  - `tensorrt_llm/_torch/configs/cosmos3_edge.py` added +318/-0 (318 lines); hunks: -0,0 +1,318; symbols: _as_torch_dtype, _edge_rope_parameters, _use_or_match, Cosmos3EdgeTextConfig
  - `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_edge_weight_mapper.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: Cosmos3EdgeHfWeightMapper, __init__, should_drop_checkpoint_key, preprocess_weights
  - `tensorrt_llm/_torch/configs/cosmos3.py` modified +27/-16 (43 lines); hunks: -58,25 +58,36 @@ def __post_init__(self, **kwargs):; symbols: __post_init__, from_dict, from_pretrained, _with_checkpoint_name
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` added +493/-0 (493 lines); hunks: -0,0 +1,493; symbols: cosmos3_edge_checkpoint, test_edge_mapper_drops_generator_weights_and_renames_reasoner_keys, test_siglip_position_interpolation_keeps_packed_token_count, test_spatial_merge_packs_two_by_two_blocks
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3_edge.py
@@ -0,0 +1,1078 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Cosmos3-Edge Reasoner.
+The Edge checkpoint is a unified Reasoner + Generator model. This module loads
+only the understanding path: a SigLIP2 vision tower, a 4608 -> 11520 -> 2048
+projector, and a dense decoder (attention, RMSNorm, ReLU-squared MLP) with
diff -- tensorrt_llm/_torch/configs/cosmos3_edge.py
@@ -0,0 +1,318 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Local config for cosmos3_edge checkpoints. Registered with AutoConfig only
+# when the installed transformers does not provide the model type natively.
+import torch
diff -- tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_edge_weight_mapper.py
@@ -0,0 +1,68 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` added +1078/-0; `tensorrt_llm/_torch/configs/cosmos3_edge.py` added +318/-0; `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_edge_weight_mapper.py` added +68/-0; `tensorrt_llm/_torch/configs/cosmos3.py` modified +27/-16
  - tests: `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` added +493/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20391 - [TRTLLM-14477][refactor] unify multimodal request data and item metadata

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20391
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; associated commits `9ffa6f439576`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +4130/-1417, 8404 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +19/-13 (32 lines); hunks: -29,7 +29,13; -155,20 +161,20 @@ def test_edge_disagg_handoff_without_deepstack():; symbols: test_edge_disagg_handoff_without_deepstack, _enable_encoder_cache, image_param, touching `test_edge_disagg_handoff_without_deepstack, _enable_encoder_cache, image_param`; `tensorrt_llm/inputs/multimodal.py` modified +520/-78 (598 lines); hunks: -1,16 +1,28; -24,6 +36,417; symbols: MultimodalItemPartition, select, select_multimodal_fields, MultimodalItemMetadata, touching `MultimodalItemPartition, select, select_multimodal_fields`; `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256 (457 lines); hunks: -31,18 +31,21; -87,7 +90,7 @@ class EncoderGroup:; symbols: EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest, touching `EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest`; `tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108 (204 lines); hunks: -23,7 +23,7; -42,13 +42,12; symbols: _padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor, _audio_tokens_per_item, touching `_padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +19/-13 (32 lines); hunks: -29,7 +29,13; -155,20 +161,20 @@ def test_edge_disagg_handoff_without_deepstack():; symbols: test_edge_disagg_handoff_without_deepstack, _enable_encoder_cache, image_param
  - `tensorrt_llm/inputs/multimodal.py` modified +520/-78 (598 lines); hunks: -1,16 +1,28; -24,6 +36,417; symbols: MultimodalItemPartition, select, select_multimodal_fields, MultimodalItemMetadata
  - `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256 (457 lines); hunks: -31,18 +31,21; -87,7 +90,7 @@ class EncoderGroup:; symbols: EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest
  - `tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108 (204 lines); hunks: -23,7 +23,7; -42,13 +42,12; symbols: _padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor, _audio_tokens_per_item
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31 (165 lines); hunks: -30,9 +30,9; -194,11 +194,11 @@ def processor(self) -> AutoProcessor:; symbols: processor, dtype, get_mm_encoder_item_metadata, _build_mm_item_metadata
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py
@@ -29,7 +29,13 @@
-from tensorrt_llm.inputs.multimodal import MultimodalInput, MultimodalParams, MultimodalRuntimeData
+from tensorrt_llm.inputs.multimodal import (
+    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
+    MultimodalInput,
+    MultimodalItemMetadata,
+    MultimodalParams,
diff -- tensorrt_llm/inputs/multimodal.py
@@ -1,16 +1,28 @@
-"""Multimodal utilities for handling images and other media types in TensorRT-LLM."""
+"""Common multimodal data contracts and layout operations.
+`MultimodalItemMetadata` describes request items. `MultimodalParams`
+references processed payloads and the `MultimodalRuntimeData` view for the
+current forward. `MultimodalInput` carries the executor boundary representation.
+`MultimodalItemPartition` describes item axes and packed ranges within payloads.
diff -- tensorrt_llm/_torch/models/modeling_multimodal_mixin.py
@@ -31,18 +31,21 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +19/-13
  - runtime: `tensorrt_llm/inputs/multimodal.py` modified +520/-78; `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256; `tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31; `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +57/-10; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +32/-15
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20932 - [None][perf] Qwen: one-launch vision RoPE and batched mRoPE prep

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20932
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`; associated commits `55f7033f7144`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +408/-118, 656 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-0 (1 lines); hunks: -254,6 +254,7 @@ def apply_rope(; symbols: apply_rope, touching `apply_rope`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-0 (1 lines); hunks: -254,6 +254,7 @@ def apply_rope(; symbols: apply_rope
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3_edge.py
@@ -254,6 +254,7 @@ def apply_rope(
+        packed_qk: Optional[torch.Tensor] = None,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21171 - [https://nvbugs/7004398][doc] Fix VisualGen example commands and feature matrix

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21171
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`; associated commits `812f9ca8839e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +43/-32, 242 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/visual_gen/models/cosmos3/README.md` modified +17/-17 (34 lines); hunks: -16,7 +16,7 @@ Pass the Hub ID or local path via `--model`:; -34,12 +34,12 @@ BF16 builds rather than under a separate model ID, so select...; `examples/visual_gen/serve/README.md` modified +13/-3 (16 lines); hunks: -40,6 +40,8 @@ Before running these examples, ensure you have:; -51,7 +53,14 @@ Before running these examples, ensure you have:; `examples/visual_gen/README.md` modified +2/-2 (4 lines); hunks: -29,11 +29,11 @@ python models/ltx2.py --visual_gen_args configs/ltx2-1gpu.yaml.
- Code diff details:
  - `examples/visual_gen/models/cosmos3/README.md` modified +17/-17 (34 lines); hunks: -16,7 +16,7 @@ Pass the Hub ID or local path via `--model`:; -34,12 +34,12 @@ BF16 builds rather than under a separate model ID, so select...
  - `examples/visual_gen/serve/README.md` modified +13/-3 (16 lines); hunks: -40,6 +40,8 @@ Before running these examples, ensure you have:; -51,7 +53,14 @@ Before running these examples, ensure you have:
  - `examples/visual_gen/README.md` modified +2/-2 (4 lines); hunks: -29,11 +29,11 @@ python models/ltx2.py --visual_gen_args configs/ltx2-1gpu.yaml
- Key code excerpts:

```diff
diff -- examples/visual_gen/models/cosmos3/README.md
@@ -16,7 +16,7 @@ Pass the Hub ID or local path via `--model`:
-- [`nvidia/Cosmos3-Super-Text2Image-4Step`](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image-4Step) — DMD2-distilled text-to-image: fixed 4-step schedule with classifier-fre
+- [`nvidia/Cosmos3-Super-Text2Image-4Step`](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image-4Step) — DMD2-distilled text-to-image: fixed 4-step schedule with classifier-fre
@@ -34,12 +34,12 @@ BF16 builds rather than under a separate model ID, so select them with
-    --visual_gen_args ../configs/cosmos3-nano-1gpu.yaml
+    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml
-    --visual_gen_args ../configs/cosmos3-t2i-1gpu.yaml
diff -- examples/visual_gen/serve/README.md
@@ -40,6 +40,8 @@ Before running these examples, ensure you have:
+   # flux2.yml sets ulysses_size: 2 and therefore needs 2 GPUs; every other
+   # config in ./configs/ runs on a single GPU.
@@ -51,7 +53,14 @@ Before running these examples, ensure you have:
-   For LTX-2, you need to provide a proper text_encoder_path in `./configs/ltx2.yml`.
+   LTX-2 needs a Gemma3 text encoder. `./configs/ltx2.yml` relies on the
+   built-in default (`google/gemma-3-12b-it`); to point at a local copy, set
diff -- examples/visual_gen/README.md
@@ -29,11 +29,11 @@ python models/ltx2.py --visual_gen_args configs/ltx2-1gpu.yaml
```

- Extracted files (not manually reviewed):
  - docs: `examples/visual_gen/models/cosmos3/README.md` modified +17/-17; `examples/visual_gen/serve/README.md` modified +13/-3; `examples/visual_gen/README.md` modified +2/-2
- Risk and verification: The matched documentation or recipe is in `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/serve/README.md`, `examples/visual_gen/README.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #20703 - [TRTLLM-16725][refactor] BREAKING: Use a string enum for checkpoint formats and simplify checkpoint I/O helpers

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20703
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py`; associated commits `14365676e684`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +408/-181, 1649 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` modified +2/-1 (3 lines); hunks: -5,9 +5,10; symbols: Cosmos3HfWeightMapper, touching `Cosmos3HfWeightMapper`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` modified +2/-1 (3 lines); hunks: -5,9 +5,10; symbols: Cosmos3HfWeightMapper
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py
@@ -5,9 +5,10 @@
+from tensorrt_llm.checkpoint_format import CheckpointFormat
-@register_mapper("HF", "Cosmos3ForConditionalGeneration")
+@register_mapper(CheckpointFormat.HF, "Cosmos3ForConditionalGeneration")
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/cosmos3_weight_mapper.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20984 - [None][feat] Add Cosmos3 per-request sigma grid selection

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20984
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` and 11 files; associated commits `bfeeea33c692`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +1745/-124, 2420 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +314/-38 (352 lines); hunks: -29,13 +29,20; -46,6 +53,253; symbols: native_flow_upper_sigma, native_flow_base_sigmas, _shift_flow_sigma, SamplingSchedule, touching `native_flow_upper_sigma, native_flow_base_sigmas, _shift_flow_sigma`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +116/-45 (161 lines); hunks: -81,7 +81,14 @@ def tqdm(iterable, **kwargs):; -395,6 +402,14 @@ class _ResolvedRequest:; symbols: tqdm, _ResolvedRequest, _transfer_flow_shift, __init__, touching `tqdm, _ResolvedRequest, _transfer_flow_shift`; `examples/visual_gen/models/cosmos3/README.md` modified +41/-0 (41 lines); hunks: -265,3 +265,44 @@ python cosmos3.py --model nvidia/Cosmos3-Nano \; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +16/-1 (17 lines); hunks: -774,7 +774,22 @@ def _resolve_field(; symbols: _resolve_field, touching `_resolve_field`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +314/-38 (352 lines); hunks: -29,13 +29,20; -46,6 +53,253; symbols: native_flow_upper_sigma, native_flow_base_sigmas, _shift_flow_sigma, SamplingSchedule
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +116/-45 (161 lines); hunks: -81,7 +81,14 @@ def tqdm(iterable, **kwargs):; -395,6 +402,14 @@ class _ResolvedRequest:; symbols: tqdm, _ResolvedRequest, _transfer_flow_shift, __init__
  - `examples/visual_gen/models/cosmos3/README.md` modified +41/-0 (41 lines); hunks: -265,3 +265,44 @@ python cosmos3.py --model nvidia/Cosmos3-Nano \
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +16/-1 (17 lines); hunks: -774,7 +774,22 @@ def _resolve_field(; symbols: _resolve_field
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` modified +3/-0 (3 lines); hunks: -159,6 +159,8 @@ class Cosmos3TransferConfig:; -298,6 +300,7 @@ def resolve_transfer_config(; symbols: Cosmos3TransferConfig, resolve_transfer_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py
@@ -29,13 +29,20 @@
+A request may select the sigma grid of a base checkpoint with
+``extra_params["sigma_grid"]`` (:data:`SIGMA_GRIDS`); :func:`resolve_sampling_schedule`
+turns that selection, the request's ``flow_shift`` and the mode's own defaults
+into a :class:`SamplingSchedule`. Omitting ``sigma_grid`` selects checkpoint- and
+mode-specific defaults.
+import math
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -81,7 +81,14 @@ def tqdm(iterable, **kwargs):
-from .sampling import DISTILLED_GUIDANCE_SCALE, Cosmos3SamplingPolicy, load_scheduler
+from .sampling import (
+    DISTILLED_GUIDANCE_SCALE,
+    Cosmos3SamplingPolicy,
+    SamplingSchedule,
+    SigmaGrid,
diff -- examples/visual_gen/models/cosmos3/README.md
@@ -265,3 +265,44 @@ python cosmos3.py --model nvidia/Cosmos3-Nano \
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +314/-38; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +116/-45; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +16/-1; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` modified +3/-0
  - docs: `examples/visual_gen/models/cosmos3/README.md` modified +41/-0
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_sigma_grid.py` added +1064/-0; `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +95/-13; `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +42/-13
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_sigma_grid.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21288 - [None][feat] Add SeaCache step caching for Cosmos3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21288
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_seacache.py`; associated commits `24bf56b629ca`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1371/-67, 1705 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +59/-33 (92 lines); hunks: -1651,6 +1651,58 @@ def reset_cache(self):; -1922,39 +1974,13 @@ def forward(; symbols: reset_cache, _run_gen_stack, forward, touching `reset_cache, _run_gen_stack, forward`; `tests/unittest/_torch/visual_gen/test_cosmos3_seacache.py` added +222/-0 (222 lines); hunks: -0,0 +1,222; symbols: _InjectedFailure, _load_pipeline, seacache_pipeline, compiled_seacache_pipeline, touching `_InjectedFailure, _load_pipeline, seacache_pipeline`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +59/-33 (92 lines); hunks: -1651,6 +1651,58 @@ def reset_cache(self):; -1922,39 +1974,13 @@ def forward(; symbols: reset_cache, _run_gen_stack, forward
  - `tests/unittest/_torch/visual_gen/test_cosmos3_seacache.py` added +222/-0 (222 lines); hunks: -0,0 +1,222; symbols: _InjectedFailure, _load_pipeline, seacache_pipeline, compiled_seacache_pipeline
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -1651,6 +1651,58 @@ def reset_cache(self):
+    def _run_gen_stack(
+        self,
+        hidden_gen: torch.Tensor,
+        freqs_gen: Tuple[torch.Tensor, torch.Tensor],
+        *,
+        timestep: torch.Tensor,
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_seacache.py
@@ -0,0 +1,222 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +59/-33
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_seacache.py` added +222/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_seacache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21572 - [None][feat] Load nvidia/Cosmos3-Edge-FP8 with its W8A8/W8A16 step policy

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21572
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/checkpoint_keys.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` and 9 files; associated commits `76f5da4b3b03`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +533/-138, 785 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +17/-132 (149 lines); hunks: -32,6 +32,9; -1988,148 +1991,30 @@ def forward(; symbols: forward, load_weights, touching `forward, load_weights`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/checkpoint_keys.py` added +108/-0 (108 lines); hunks: -0,0 +1,108; symbols: remap_cosmos3_checkpoint_key, touching `remap_cosmos3_checkpoint_key`; `examples/visual_gen/models/cosmos3/README.md` modified +13/-2 (15 lines); hunks: -49,6 +49,16 @@ python cosmos3.py --model nvidia/Cosmos3-Super-Image2Video-4S...; -58,11 +68,12 @@ refused, with an explicit error. Note that CFG parallelism i...; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-0 (1 lines); hunks: -439,6 +439,7 @@ class _PreparedLatents:; symbols: _PreparedLatents, touching `_PreparedLatents`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +17/-132 (149 lines); hunks: -32,6 +32,9; -1988,148 +1991,30 @@ def forward(; symbols: forward, load_weights
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/checkpoint_keys.py` added +108/-0 (108 lines); hunks: -0,0 +1,108; symbols: remap_cosmos3_checkpoint_key
  - `examples/visual_gen/models/cosmos3/README.md` modified +13/-2 (15 lines); hunks: -49,6 +49,16 @@ python cosmos3.py --model nvidia/Cosmos3-Super-Image2Video-4S...; -58,11 +68,12 @@ refused, with an explicit error. Note that CFG parallelism i...
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-0 (1 lines); hunks: -439,6 +439,7 @@ class _PreparedLatents:; symbols: _PreparedLatents
  - `tests/unittest/_torch/visual_gen/test_cosmos3_edge_fp8_manifest.py` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: _load_remap, _expected_edge_runtime_keys, test_edge_fp8_manifest_covers_the_runtime_modules, test_quantizer_buffers_do_not_shadow_real_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -32,6 +32,9 @@
+from tensorrt_llm._torch.visual_gen.models.cosmos3.checkpoint_keys import (
+    remap_cosmos3_checkpoint_key,
+)
@@ -1988,148 +1991,30 @@ def forward(
-        """Load weights with key remapping from Cosmos3-Nano / Diffusers checkpoints.
+        """Load a Cosmos3 diffusion-transformer checkpoint, including Edge-FP8.
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/checkpoint_keys.py
@@ -0,0 +1,108 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Checkpoint-key remap for Cosmos3 diffusion transformers.
+Kept free of torch imports so the Edge-FP8 tensor manifest can be checked
+without constructing the model or a GPU.
+"""
diff -- examples/visual_gen/models/cosmos3/README.md
@@ -49,6 +49,16 @@ python cosmos3.py --model nvidia/Cosmos3-Super-Image2Video-4Step --revision fp8
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +17/-132; `tensorrt_llm/_torch/visual_gen/models/cosmos3/checkpoint_keys.py` added +108/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +1/-0
  - docs: `examples/visual_gen/models/cosmos3/README.md` modified +13/-2
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_edge_fp8_manifest.py` added +174/-0; `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +140/-4; `tests/unittest/_torch/visual_gen/testdata/cosmos3_edge_fp8_quant.json` added +49/-0; `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +24/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_edge_fp8_manifest.py`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/unittest/_torch/visual_gen/testdata/cosmos3_edge_fp8_quant.json`, `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20802 - [None][feat] Let users choose the attention backend for each multimodal encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20802
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`; associated commits `ed33911e7de4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +1097/-14, 1633 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +3/-0 (3 lines); hunks: -1012,6 +1012,9 @@ def _edge_positional_embedding_params(config) -> Positiona...; symbols: _edge_positional_embedding_params, Cosmos3EdgeModel, __init__, touching `_edge_positional_embedding_params, Cosmos3EdgeModel, __init__`; `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +2/-0 (2 lines); hunks: -76,6 +76,8 @@ def get_preferred_media_io_kwargs(self) -> Dict[str, Dict[str,...; symbols: get_preferred_media_io_kwargs, Cosmos3Model, __init__, touching `get_preferred_media_io_kwargs, Cosmos3Model, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +3/-0 (3 lines); hunks: -1012,6 +1012,9 @@ def _edge_positional_embedding_params(config) -> Positiona...; symbols: _edge_positional_embedding_params, Cosmos3EdgeModel, __init__
  - `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +2/-0 (2 lines); hunks: -76,6 +76,8 @@ def get_preferred_media_io_kwargs(self) -> Dict[str, Dict[str,...; symbols: get_preferred_media_io_kwargs, Cosmos3Model, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3_edge.py
@@ -1012,6 +1012,9 @@ def _edge_positional_embedding_params(config) -> PositionalEmbeddingParams:
+    # The custom SigLIP path does not apply encoder overrides.
+    supported_encoder_attention_backends = {"vision": frozenset()}
diff -- tensorrt_llm/_torch/models/modeling_cosmos3.py
@@ -76,6 +76,8 @@ def get_preferred_media_io_kwargs(self) -> Dict[str, Dict[str, Any]]:
+    supported_encoder_attention_backends = Qwen3VLModel.supported_encoder_attention_backends
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +3/-0; `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tensorrt_llm/_torch/models/modeling_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21702 - [TRTLLM-15161][test] Mark speculative, modeling and visual_gen unit tests cpu_only (batches #5, #7, #10, #15, #16, #17, #18)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21702
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/test_cosmos3_example_prompts.py`; associated commits `6a863d715cff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +49/-6, 294 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/test_cosmos3_example_prompts.py` modified +2/-0 (2 lines); hunks: -24,6 +24,8.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/test_cosmos3_example_prompts.py` modified +2/-0 (2 lines); hunks: -24,6 +24,8
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_example_prompts.py
@@ -24,6 +24,8 @@
+pytestmark = pytest.mark.cpu_only
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_example_prompts.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_example_prompts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21368 - [None][refactor] Cosmos3: resolve checkpoint and request settings through one parameter resolver

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21368
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/cosmos3/README.md`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/overrides.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py` and 22 files; associated commits `a68ca04a81ca`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +2693/-1429, 5818 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py` added +769/-0 (769 lines); hunks: -0,0 +1,769; symbols: Resolved, source, select, Conflict, touching `Resolved, source, select`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +346/-357 (703 lines); hunks: -12,31 +12,31; -67,16 +67,313; symbols: normalize_action_resolution, find_closest_target_size, normalize_domain_name, resolve_raw_action_dim, touching `normalize_action_resolution, find_closest_target_size, normalize_domain_name`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +184/-325 (509 lines); hunks: -69,18 +69,23 @@ def tqdm(iterable, **kwargs):; -91,13 +96,12 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, default_negative_prompt, _resolve_use_system_prompt, _validate_request_compatibility, touching `tqdm, default_negative_prompt, _resolve_use_system_prompt`; `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` modified +6/-151 (157 lines); hunks: -13,6 +13,8; -22,134 +24,6; symbols: resolve_raw_action_dim, normalize_action_resolution, normalize_action_mode, resolve_domain_id, touching `resolve_raw_action_dim, normalize_action_resolution, normalize_action_mode`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py` added +769/-0 (769 lines); hunks: -0,0 +1,769; symbols: Resolved, source, select, Conflict
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +346/-357 (703 lines); hunks: -12,31 +12,31; -67,16 +67,313; symbols: normalize_action_resolution, find_closest_target_size, normalize_domain_name, resolve_raw_action_dim
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +184/-325 (509 lines); hunks: -69,18 +69,23 @@ def tqdm(iterable, **kwargs):; -91,13 +96,12 @@ def tqdm(iterable, **kwargs):; symbols: tqdm, default_negative_prompt, _resolve_use_system_prompt, _validate_request_compatibility
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` modified +6/-151 (157 lines); hunks: -13,6 +13,8; -22,134 +24,6; symbols: resolve_raw_action_dim, normalize_action_resolution, normalize_action_mode, resolve_domain_id
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` modified +34/-90 (124 lines); hunks: -22,32 +22,7; -60,17 +35,6 @@ def find_closest_target_size(h: int, w: int, resolution: str...; symbols: find_closest_target_size, transfer_defaults, Cosmos3TransferConfig
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py
@@ -0,0 +1,769 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py
@@ -12,31 +12,31 @@
-"""Per-model default generation parameters for Cosmos3 pipelines.
-Shared by the Cosmos3 OmniMoT text-to-video and image-to-video generation paths.
+"""The Cosmos3 tables: generation defaults per family and mode, the action and
+policy presets per embodiment domain, the prompt templates, and the schema of the
+request's extra parameters. The parameter resolver reads them as the defaults, after
+the request and the checkpoint.
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -69,18 +69,23 @@ def tqdm(iterable, **kwargs):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py` added +769/-0; `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +346/-357; `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +184/-325; `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` modified +6/-151; `tensorrt_llm/_torch/visual_gen/models/cosmos3/transfer.py` modified +34/-90; `tensorrt_llm/_torch/visual_gen/models/cosmos3/overrides.py` added +84/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22334 - [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22334
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`; associated commits `5f937b573483`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +744/-352, 2004 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +1/-3 (4 lines); hunks: -60,9 +60,7 @@ class Cosmos3InputProcessor(Qwen3VLInputProcessorBase):; symbols: Cosmos3InputProcessor, get_preferred_media_io_kwargs, touching `Cosmos3InputProcessor, get_preferred_media_io_kwargs`; `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-3 (4 lines); hunks: -971,9 +971,7 @@ def __init__(self, *args, **kwargs):; symbols: __init__, get_preferred_media_io_kwargs, _edge_positional_embedding_params, touching `__init__, get_preferred_media_io_kwargs, _edge_positional_embedding_params`; `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +2/-11 (13 lines); hunks: -104,19 +104,10 @@ def test_cosmos3_preserves_prepared_video_frame_count(; symbols: test_cosmos3_preserves_prepared_video_frame_count, touching `test_cosmos3_preserves_prepared_video_frame_count`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +1/-3 (4 lines); hunks: -60,9 +60,7 @@ class Cosmos3InputProcessor(Qwen3VLInputProcessorBase):; symbols: Cosmos3InputProcessor, get_preferred_media_io_kwargs
  - `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-3 (4 lines); hunks: -971,9 +971,7 @@ def __init__(self, *args, **kwargs):; symbols: __init__, get_preferred_media_io_kwargs, _edge_positional_embedding_params
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +2/-11 (13 lines); hunks: -104,19 +104,10 @@ def test_cosmos3_preserves_prepared_video_frame_count(; symbols: test_cosmos3_preserves_prepared_video_frame_count
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3.py
@@ -60,9 +60,7 @@ class Cosmos3InputProcessor(Qwen3VLInputProcessorBase):
-        media_io_kwargs = super().get_preferred_media_io_kwargs()
-        media_io_kwargs["video"].update({"num_frames": -1, "fps": -1})
-        return media_io_kwargs
+        return {"video": {"num_frames": -1, "fps": -1}}
diff -- tensorrt_llm/_torch/models/modeling_cosmos3_edge.py
@@ -971,9 +971,7 @@ def __init__(self, *args, **kwargs):
-        media_io_kwargs = super().get_preferred_media_io_kwargs()
-        media_io_kwargs["video"].update({"num_frames": -1, "fps": -1})
-        return media_io_kwargs
+        return {"video": {"num_frames": -1, "fps": -1}}
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3.py
@@ -104,19 +104,10 @@ def test_cosmos3_preserves_prepared_video_frame_count(
-    assert media_io_kwargs == {
-        "image": {"format": "np"},
-        "video": {"format": "np", "num_frames": -1, "fps": -1},
-    }
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +1/-3; `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-3
  - tests: `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +2/-11
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21333 - [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21333
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; associated commits `b976c4136ca0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +2785/-211, 3881 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-0 (1 lines); hunks: -1014,6 +1014,7 @@ class Cosmos3EdgeModel(Qwen3VLModelBase):; symbols: Cosmos3EdgeModel, __init__, touching `Cosmos3EdgeModel, __init__`; `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +78/-0 (78 lines); hunks: -2,6 +2,7; -20,6 +21,7; symbols: test_edge_yarn_fused_cache_matches_decoder, test_edge_decoder_replays_breakable_prefill_graph, forward, test_patch_merger_intermediate_width_is_optional, touching `test_edge_yarn_fused_cache_matches_decoder, test_edge_decoder_replays_breakable_prefill_graph, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-0 (1 lines); hunks: -1014,6 +1014,7 @@ class Cosmos3EdgeModel(Qwen3VLModelBase):; symbols: Cosmos3EdgeModel, __init__
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +78/-0 (78 lines); hunks: -2,6 +2,7; -20,6 +21,7; symbols: test_edge_yarn_fused_cache_matches_decoder, test_edge_decoder_replays_breakable_prefill_graph, forward, test_patch_merger_intermediate_width_is_optional
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3_edge.py
@@ -1014,6 +1014,7 @@ class Cosmos3EdgeModel(Qwen3VLModelBase):
+    supports_multimodal_breakable_cuda_graph = True
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py
@@ -2,6 +2,7 @@
+import weakref
@@ -20,6 +21,7 @@
+    Cosmos3EdgeForCausalLM,
@@ -312,6 +314,82 @@ def test_edge_yarn_fused_cache_matches_decoder():
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
+@torch.inference_mode()
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +78/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22026 - [None][test] Drop L0 entries that skip or never run and move the rest onto live stages.

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22026
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`; associated commits `1aa0192e62d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +85/-96, 578 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +19/-1 (20 lines); hunks: -21,7 +21,25; symbols: cosmos3_nano_checkpoint, touching `cosmos3_nano_checkpoint`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +19/-1 (20 lines); hunks: -21,7 +21,25; symbols: cosmos3_nano_checkpoint
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3.py
@@ -21,7 +21,25 @@
-COSMOS3_NANO_PATH = os.path.join(llm_models_root(), "nvidia", "Cosmos3-Nano")
+def cosmos3_nano_checkpoint(root=None) -> str:
+    """Resolve the Nano checkpoint under LLM_MODELS_ROOT.
+    The CI cache stores it as ``Cosmos3-Nano``. A ``nvidia/Cosmos3-Nano`` layout
+    (see ``tests/test_common/llm_data.py``) is also accepted.
+    """
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +19/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22120 - [None][feat] Add VisualGen layer and step quantization exclusions

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22120
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`; associated commits `1e8eee52247c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 48 files, +4723/-209, 6182 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +24/-17 (41 lines); hunks: -2321,7 +2321,8 @@ def post_step_fn(step_latents, step_extra_stream_latents):; -2710,26 +2711,30 @@ def diffuse_transfer(; symbols: post_step_fn, diffuse_transfer, run_branch, touching `post_step_fn, diffuse_transfer, run_branch`; `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +116/-0 (116 lines); hunks: -24,7 +24,13; -51,7 +57,14; symbols: StubTransformer, __init__, _make_pipeline, test_decode_rejects_a_nonpositive_window, touching `StubTransformer, __init__, _make_pipeline`; `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +32/-6 (38 lines); hunks: -50,7 +50,7; -910,10 +910,12 @@ def test_cosmos3_edge_policy_droid_example(_visual_gen_dep...; symbols: test_cosmos3_edge_policy_droid_example, _run_cosmos3_edge_lpips_pipeline, test_cosmos3_edge_fp8_t2i_smoke, touching `test_cosmos3_edge_policy_droid_example, _run_cosmos3_edge_lpips_pipeline, test_cosmos3_edge_fp8_t2i_smoke`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +24/-17 (41 lines); hunks: -2321,7 +2321,8 @@ def post_step_fn(step_latents, step_extra_stream_latents):; -2710,26 +2711,30 @@ def diffuse_transfer(; symbols: post_step_fn, diffuse_transfer, run_branch
  - `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +116/-0 (116 lines); hunks: -24,7 +24,13; -51,7 +57,14; symbols: StubTransformer, __init__, _make_pipeline, test_decode_rejects_a_nonpositive_window
  - `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +32/-6 (38 lines); hunks: -50,7 +50,7; -910,10 +910,12 @@ def test_cosmos3_edge_policy_droid_example(_visual_gen_dep...; symbols: test_cosmos3_edge_policy_droid_example, _run_cosmos3_edge_lpips_pipeline, test_cosmos3_edge_fp8_t2i_smoke
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -2321,7 +2321,8 @@ def post_step_fn(step_latents, step_extra_stream_latents):
-        self.transformer.reset_cache()
+        for _, model in self.transformer_quant_models("transformer"):
+            model.reset_cache()
@@ -2710,26 +2711,30 @@ def diffuse_transfer(
-            str,
+            tuple[str, Cosmos3VFMTransformer, bool],
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py
@@ -24,7 +24,13 @@
+from test_common.visual_gen_quantization import (
+    ToyDiT,
+    assert_quantization_routes,
+    observe_quantization_paths,
+)
+from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
diff -- tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py
@@ -50,7 +50,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +24/-17
  - tests: `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py` modified +116/-0; `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +32/-6
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/test_cosmos3_transfer.py`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17746 - [None][doc] Document Cosmos3 generator and Reasoner serving

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17746
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `examples/models/core/cosmos3/README.md`, `examples/visual_gen/configs/cosmos3-super-4gpu-hopper.yaml`, `examples/visual_gen/configs/cosmos3-super-4gpu.yaml`, `examples/visual_gen/models/cosmos3/README.md`; associated commits `f3bac58d70e5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +443/-85, 666 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/models/core/cosmos3/README.md` added +112/-0 (112 lines); hunks: -0,0 +1,112; `examples/visual_gen/models/cosmos3/README.md` modified +33/-13 (46 lines); hunks: -17,7 +17,7 @@ Pass the Hub ID or local path via `--model`:; -68,23 +68,41 @@ refused, with an explicit error. Note that CFG parallelism i...; `examples/visual_gen/configs/cosmos3-super-4gpu-hopper.yaml` added +30/-0 (30 lines); hunks: -0,0 +1,30; `examples/visual_gen/configs/cosmos3-super-4gpu.yaml` modified +4/-2 (6 lines); hunks: -13,12 +13,14.
- Code diff details:
  - `examples/models/core/cosmos3/README.md` added +112/-0 (112 lines); hunks: -0,0 +1,112
  - `examples/visual_gen/models/cosmos3/README.md` modified +33/-13 (46 lines); hunks: -17,7 +17,7 @@ Pass the Hub ID or local path via `--model`:; -68,23 +68,41 @@ refused, with an explicit error. Note that CFG parallelism i...
  - `examples/visual_gen/configs/cosmos3-super-4gpu-hopper.yaml` added +30/-0 (30 lines); hunks: -0,0 +1,30
  - `examples/visual_gen/configs/cosmos3-super-4gpu.yaml` modified +4/-2 (6 lines); hunks: -13,12 +13,14
  - `examples/visual_gen/serve/README.md` modified +261/-69 (330 lines); hunks: -10,6 +10,9 @@ These examples show how to interact with the visual generation...; -20,7 +23,12 @@ For online benchmarking, see [Benchmarking VisualGen](../../....
- Key code excerpts:

```diff
diff -- examples/models/core/cosmos3/README.md
@@ -0,0 +1,112 @@
+<!--
+SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+SPDX-License-Identifier: Apache-2.0
+Licensed under the Apache License, Version 2.0 (the "License");
+you may not use this file except in compliance with the License.
+You may obtain a copy of the License at
diff -- examples/visual_gen/models/cosmos3/README.md
@@ -17,7 +17,7 @@ Pass the Hub ID or local path via `--model`:
-- [`nvidia/Cosmos3-Super-Image2Video-4Step`](https://huggingface.co/nvidia/Cosmos3-Super-Image2Video-4Step) — DMD2-distilled image-to-video: same fixed 4-step, guidance-baked-in c
+- [`nvidia/Cosmos3-Super-Image2Video-4Step`](https://huggingface.co/nvidia/Cosmos3-Super-Image2Video-4Step) — DMD2-distilled image-to-video: same fixed 4-step, guidance-baked-in c
@@ -68,23 +68,41 @@ refused, with an explicit error. Note that CFG parallelism is irrelevant to the
-The Nano, Super, and distilled checkpoints ship the audio tower (`sound_gen: true`), so T2AV/TI2AV run
-rather than being refused — audio is quantized and generated like any other
-supported task. It simply has not been exercised as thoroughly as the four
diff -- examples/visual_gen/configs/cosmos3-super-4gpu-hopper.yaml
@@ -0,0 +1,30 @@
```

- Extracted files (not manually reviewed):
  - docs: `examples/models/core/cosmos3/README.md` added +112/-0; `examples/visual_gen/models/cosmos3/README.md` modified +33/-13; `examples/visual_gen/configs/cosmos3-super-4gpu-hopper.yaml` added +30/-0; `examples/visual_gen/configs/cosmos3-super-4gpu.yaml` modified +4/-2; `examples/visual_gen/serve/README.md` modified +261/-69
- Risk and verification: The matched documentation or recipe is in `examples/models/core/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/configs/cosmos3-super-4gpu-hopper.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #21052 - [TRTLLM-13419][perf] Batch multimodal encoder inputs across requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21052
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`; associated commits `921ec5a63bba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 39 files, +2498/-917, 5240 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +7/-9 (16 lines); hunks: -71,7 +71,11; -464,16 +468,10 @@ def encode_batched(self, pixel_values: torch.Tensor, grid_...; symbols: encode_batched, mm_encoder_groups, forward, Cosmos3EdgeAttention, touching `encode_batched, mm_encoder_groups, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +7/-9 (16 lines); hunks: -71,7 +71,11; -464,16 +468,10 @@ def encode_batched(self, pixel_values: torch.Tensor, grid_...; symbols: encode_batched, mm_encoder_groups, forward, Cosmos3EdgeAttention
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3_edge.py
@@ -71,7 +71,11 @@
-from .modeling_qwen2vl import Qwen2_5_VLVisionAttention, _prepare_qwen_vl_vision_attn_metadata
+from .modeling_qwen2vl import (
+    Qwen2_5_VLVisionAttention,
+    _prepare_qwen_vl_vision_attn_metadata,
+    _qwen_vision_groups,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +7/-9
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19694 - [None][perf] Skip MoE padding in breakable prefill graphs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19694
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; associated commits `86c96075bc3e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +709/-16, 1083 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +1/-1 (2 lines); hunks: -349,7 +349,7 @@ def test_edge_decoder_replays_breakable_prefill_graph():; symbols: test_edge_decoder_replays_breakable_prefill_graph, touching `test_edge_decoder_replays_breakable_prefill_graph`; `tensorrt_llm/_torch/moe/fused_moe/moe_scheduler.py` modified +57/-1 (58 lines); hunks: -52,7 +52,7; -157,6 +157,36 @@ def run_post_routing(self) -> None:; symbols: run_post_routing, _mask_prefill_padding_routes, _get_supported_graph_padding, routes_padding_nowhere, touching `run_post_routing, _mask_prefill_padding_routes, _get_supported_graph_padding`; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +45/-0 (45 lines); hunks: -67,6 +67,7; -455,6 +456,27 @@ def __init__(; symbols: __init__, record_cached_kv_tokens_per_req, _publish_moe_graph_padding, pad_tokens, touching `__init__, record_cached_kv_tokens_per_req, _publish_moe_graph_padding`; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +18/-0 (18 lines); hunks: -378,6 +378,24 @@ def projection(name: str, in_features: int, out_features: i...; symbols: projection, validate_breakable_cuda_graph, finalize_decode_weights, touching `projection, validate_breakable_cuda_graph, finalize_decode_weights`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +1/-1 (2 lines); hunks: -349,7 +349,7 @@ def test_edge_decoder_replays_breakable_prefill_graph():; symbols: test_edge_decoder_replays_breakable_prefill_graph
  - `tensorrt_llm/_torch/moe/fused_moe/moe_scheduler.py` modified +57/-1 (58 lines); hunks: -52,7 +52,7; -157,6 +157,36 @@ def run_post_routing(self) -> None:; symbols: run_post_routing, _mask_prefill_padding_routes, _get_supported_graph_padding, routes_padding_nowhere
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +45/-0 (45 lines); hunks: -67,6 +67,7; -455,6 +456,27 @@ def __init__(; symbols: __init__, record_cached_kv_tokens_per_req, _publish_moe_graph_padding, pad_tokens
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +18/-0 (18 lines); hunks: -378,6 +378,24 @@ def projection(name: str, in_features: int, out_features: i...; symbols: projection, validate_breakable_cuda_graph, finalize_decode_weights
  - `tensorrt_llm/_torch/utils.py` modified +10/-0 (10 lines); hunks: -184,6 +184,16 @@ def get_model_extra_attrs():; symbols: get_model_extra_attrs, get_moe_graph_padding, is_nvfp4_marlin_supported_sm
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py
@@ -349,7 +349,7 @@ def test_edge_decoder_replays_breakable_prefill_graph():
-    model.model_config = SimpleNamespace(disable_mm_encoder=False)
+    model.model_config = SimpleNamespace(disable_mm_encoder=False, extra_attrs={})
diff -- tensorrt_llm/_torch/moe/fused_moe/moe_scheduler.py
@@ -52,7 +52,7 @@
-from tensorrt_llm._torch.utils import EventType, Fp4QuantizedTensor
+from tensorrt_llm._torch.utils import EventType, Fp4QuantizedTensor, get_moe_graph_padding
@@ -157,6 +157,36 @@ def run_post_routing(self) -> None:
+def _mask_prefill_padding_routes(
+    slots: torch.Tensor, padding: torch.Tensor, row_offset: Optional[int]
+) -> torch.Tensor:
diff -- tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py
@@ -67,6 +67,7 @@
+    MOE_TRIM_GRAPH_PADDING,
@@ -455,6 +456,27 @@ def __init__(
+        # Allocate once: captured MoE kernels retain this address across batches.
+        self._moe_row_is_padding_cuda: torch.Tensor | None = (
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +1/-1
  - runtime: `tensorrt_llm/_torch/moe/fused_moe/moe_scheduler.py` modified +57/-1; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +45/-0; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +18/-0; `tensorrt_llm/_torch/utils.py` modified +10/-0; `tensorrt_llm/_torch/moe/expert_statistic.py` modified +7/-2; `tensorrt_llm/_torch/pyexecutor/model_engine.py` modified +8/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22526 - [None][test] Refresh NVFP4 goldens and unwaive tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22526
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`; associated commits `ccce3d6fcc0d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +26/-25, 89 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` modified +8/-10 (18 lines); hunks: -17,14 +17,12; `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +6/-1 (7 lines); hunks: -103,6 +103,7; -142,7 +143,11 @@ def _build_cosmos3_accuracy_cases():; symbols: _build_cosmos3_accuracy_cases, touching `_build_cosmos3_accuracy_cases`; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` modified +2/-2 (4 lines); hunks: -1,3 +1,3.
- Code diff details:
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` modified +8/-10 (18 lines); hunks: -17,14 +17,12
  - `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +6/-1 (7 lines); hunks: -103,6 +103,7; -142,7 +143,11 @@ def _build_cosmos3_accuracy_cases():; symbols: _build_cosmos3_accuracy_cases
  - `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` modified +2/-2 (4 lines); hunks: -1,3 +1,3
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json
@@ -17,14 +17,12 @@
-  "lpips_threshold": 0.05,
-  "diffusers_version": "0.39.0",
-  "torch_version": "2.12.0a0+5aff3928d8.nv26.05",
-  "tensorrt_llm_version": "1.4.0rc0",
-  "tensorrt_llm_commit": "1a1620c37cbfdd743edf6b24bf1851d2cc16f128",
-  "container_image": "urm.nvidia.com/sw-tensorrt-docker/tensorrt-llm@sha256:475999862b896593159f10f486e16a748e7b7abb5cee558932a59ea6fc690d6b",
diff -- tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py
@@ -103,6 +103,7 @@
+COSMOS3_NVFP4_LPIPS_THRESHOLD = 0.15
@@ -142,7 +143,11 @@ def _build_cosmos3_accuracy_cases():
-                    lpips_threshold=COSMOS3_FEATURE_LPIPS_THRESHOLD,
+                    lpips_threshold=(
+                        COSMOS3_NVFP4_LPIPS_THRESHOLD
+                        if profile_id == "nvfp4"
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip
@@ -1,3 +1,3 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` modified +8/-10; `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +6/-1; `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22635 - [TRTLLM-18000][feat] Accept precomputed prompt_embeds on the PyTorch backend

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22635
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`; associated commits `e64b2cf2ce54`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +3671/-114, 5051 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +2/-0 (2 lines); hunks: -642,6 +642,8 @@ def forward(; symbols: forward, Cosmos3EdgeForCausalLM, __init__, touching `forward, Cosmos3EdgeForCausalLM, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +2/-0 (2 lines); hunks: -642,6 +642,8 @@ def forward(; symbols: forward, Cosmos3EdgeForCausalLM, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3_edge.py
@@ -642,6 +642,8 @@ def forward(
+    supports_prompt_embeds = True
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23666 - [None][test] Remove outdated and orphaned PyTorch modeling unit tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23666
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/_cosmos3_test_utils.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; associated commits `ef3df2571107`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 47 files, +471/-10865, 6638 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/_cosmos3_test_utils.py` added +181/-0 (181 lines); hunks: -0,0 +1,181; symbols: Cosmos3Scenario, __repr__, Cosmos3MropeTestBase, get_trtllm_inputs, touching `Cosmos3Scenario, __repr__, Cosmos3MropeTestBase`; `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +32/-20 (52 lines); hunks: -6,17 +6,17; -41,14 +41,8 @@ def cosmos3_nano_checkpoint(root=None) -> str:; symbols: cosmos3_nano_checkpoint, _FakeVideoCapture, test_cosmos3_preserves_prepared_video_frame_count, TestCosmos3, touching `cosmos3_nano_checkpoint, _FakeVideoCapture, test_cosmos3_preserves_prepared_video_frame_count`; `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +12/-11 (23 lines); hunks: -6,9 +6,9; -30,6 +30,7; symbols: test_edge_to_device_keeps_grids_on_cpu, test_patch_merger_intermediate_width_is_optional, TestCosmos3Edge, setUp, touching `test_edge_to_device_keeps_grids_on_cpu, test_patch_merger_intermediate_width_is_optional, TestCosmos3Edge`.
- Code diff details:
  - `tests/unittest/_torch/modeling/_cosmos3_test_utils.py` added +181/-0 (181 lines); hunks: -0,0 +1,181; symbols: Cosmos3Scenario, __repr__, Cosmos3MropeTestBase, get_trtllm_inputs
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +32/-20 (52 lines); hunks: -6,17 +6,17; -41,14 +41,8 @@ def cosmos3_nano_checkpoint(root=None) -> str:; symbols: cosmos3_nano_checkpoint, _FakeVideoCapture, test_cosmos3_preserves_prepared_video_frame_count, TestCosmos3
  - `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +12/-11 (23 lines); hunks: -6,9 +6,9; -30,6 +30,7; symbols: test_edge_to_device_keeps_grids_on_cpu, test_patch_merger_intermediate_width_is_optional, TestCosmos3Edge, setUp
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/_cosmos3_test_utils.py
@@ -0,0 +1,181 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3.py
@@ -6,17 +6,17 @@
-import test_modeling_qwen3vl as _qwen3vl
-from test_modeling_qwen3vl import QWEN3_VL_8B_CONFIG
-from test_modeling_qwen3vl import TestQwen3VLScenario as _TestQwen3VLScenario
+from _cosmos3_test_utils import COSMOS3_BASE_CONFIG, Cosmos3MropeTestBase, Cosmos3Scenario
+from test_modeling_multimodal import MultimodalForwardInputs
+from tensorrt_llm._utils import get_sm_version
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py
@@ -6,9 +6,9 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/_cosmos3_test_utils.py` added +181/-0; `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +32/-20; `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +12/-11
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/_cosmos3_test_utils.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22907 - [None][feat] Add Cosmos3 Nano Sim Bimanual: chunked causal video generation driven by an action trajectory

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22907
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/cosmos3-nano-sim-1gpu.yaml`, `examples/visual_gen/models/cosmos3/README.md`, `examples/visual_gen/models/cosmos3/cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/__init__.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/action.py` and 26 files; associated commits `94bb5e0b166f`
- Generated inventory (not a manual audit): GitHub files API, 43 files, +9053/-311, 10727 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py` added +1757/-0 (1757 lines); hunks: -0,0 +1,1757; symbols: _validate_audio_off, _validate_domain_ids, _validate_domain_names, split_row_domain_ids
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py` modified +514/-42 (556 lines); hunks: -26,7 +26,7; -37,7 +37,7; symbols: select, Conflict, doc, value
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +526/-21 (547 lines); hunks: -17,7 +17,7; -31,10 +31,14; symbols: uses_static_fp8, forward, fused, fused_add_
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +100/-69 (169 lines); hunks: -348,6 +348,12 @@ class _ResolvedRequest:; -608,11 +614,7 @@ def load_standard_components(; symbols: _ResolvedRequest, load_standard_components, _load_vae, default_warmup_resolutions
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +95/-36 (131 lines); hunks: -12,10 +12,10; -293,6 +293,9 @@ def resolve_raw_action_dim(; symbols: resolve_raw_action_dim, checkpoint_row, get_domain_preset
- `examples/visual_gen/models/cosmos3/cosmos3.py` modified +102/-15 (117 lines); hunks: -74,6 +74,54 @@ def _load_transfer_controls(extra_params: dict[str, Any]) ->...; -209,6 +257,20 @@ def resolve_prompt_and_options(; symbols: _load_transfer_controls, _action_extra_params, _apply_action_json, _json_object
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/frame_packing.py` added +98/-0 (98 lines); hunks: -0,0 +1,98; symbols: FramePacking, tokens_per_frame, num_tokens, interleave
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +77/-0 (77 lines); hunks: -45,7 +45,9; -334,6 +336,56 @@ def load_scheduler(checkpoint_dir: str, subfolder: str = "s...; symbols: load_scheduler, FixedStochasticSchedule, __len__, step

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py
@@ -0,0 +1,1757 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/parameter_resolver.py
@@ -26,7 +26,7 @@
-  policy block), else the per-family tables and the embodiment presets.
+  policy block), else the tables of the checkpoint's row and the embodiment presets.
@@ -37,7 +37,7 @@
-from collections.abc import Mapping
+from collections.abc import Mapping, Sequence
@@ -49,6 +49,7 @@
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -17,7 +17,7 @@
```

### PR #23750 - [None][feat] separate Q/KV length, grouped K/V heads, and cross-attention routing for DeCo-Attention

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23750
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `81433059e150`
- Generated inventory (not a manual audit): GitHub files API, 37 files, +1305/-666, 4895 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +16/-3 (19 lines); hunks: -33,6 +33,7; -75,15 +76,25 @@ def uses_static_fp8(model_config: DiffusionModelConfig) -> b...; symbols: uses_static_fp8, _cosmos3_cute_dsl_backend, _resolve_cosmos3_cross_attention_backend, _noop_offload_context
- `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +6/-0 (6 lines); hunks: -37,6 +37,7; -183,6 +184,11; symbols: test_cosmos3_cross_attention_backend_resolution

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -33,6 +33,7 @@
+from tensorrt_llm._torch.visual_gen.attention.backends.utils import get_quant_algorithm
@@ -75,15 +76,25 @@ def uses_static_fp8(model_config: DiffusionModelConfig) -> bool:
+def _cosmos3_cute_dsl_backend(quant_attention_config: Optional[Any]) -> str:
+    """The generation attention runs DeCo-Attention unquantized on VANILLA."""
+    if get_quant_algorithm(quant_attention_config) == "deco_attention":
+        return "VANILLA"
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -37,6 +37,7 @@
+from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig
@@ -183,6 +184,11 @@
+    # Under DeCo-Attention, CUTEDSL resolves to VANILLA.
+    recipe = DeCoQuantAttentionConfig()
+    assert _resolve_cosmos3_cross_attention_backend(backend, mapping, recipe) == (
+        "VANILLA" if expected == "CUTEDSL" else expected
```

### PR #23630 - [None][test] Enable Pyrefly missing-attribute checks in tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23630
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_cosmos3.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`, `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` and 8 files; associated commits `be0ef84367a5`
- Generated inventory (not a manual audit): GitHub files API, 479 files, +3945/-2004, 19216 patch lines available.

- `tests/unittest/_torch/visual_gen/test_cosmos3_sigma_grid.py` modified +24/-21 (45 lines); hunks: -22,7 +22,8; -368,8 +369,16; symbols: _policy, _unipc_scheduler, test_matches_the_pinned_scheduler_flow_branch, TestKarrasGrid
- `tests/unittest/_torch/visual_gen/test_cosmos3_sim_transformer.py` modified +14/-16 (30 lines); hunks: -83,6 +83,16 @@ def _cleanup_mpi_env():; -151,26 +161,14 @@ def model(request):; symbols: _cleanup_mpi_env, model, make_cache, prompt
- `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +11/-5 (16 lines); hunks: -15,7 +15,10; -242,9 +245,10 @@ def test_diffusers_retains_unexpected_config_keys(self):; symbols: test_diffusers_retains_unexpected_config_keys, test_t_list_on_unipc_raises, test_unipc_rebuilds_on_change, test_current_shift_read_from_scheduler_config
- `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py` modified +5/-2 (7 lines); hunks: -731,14 +731,17 @@ def _build_distilled_test_models(device):; -768,7 +771,7 @@ def _run_distilled_loop(model, device) -> torch.Tensor:; symbols: _build_distilled_test_models, _run_distilled_loop
- `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py` modified +3/-2 (5 lines); hunks: -20,7 +20,7; -631,7 +631,8 @@ def test_non_native_keeps_checkpoint_config(self):; symbols: test_non_native_keeps_checkpoint_config, test_matches_cosmos_framework_reference
- `tests/unittest/_torch/modeling/test_modeling_cosmos3.py` modified +1/-0 (1 lines); hunks: -121,6 +121,7 @@ def test_cosmos3_preserves_prepared_video_frame_count(; symbols: test_cosmos3_preserves_prepared_video_frame_count
- `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +0/-1 (1 lines); hunks: -222,7 +222,6 @@ def test_edge_resize_keeps_a_factor_on_each_side():; symbols: test_edge_resize_keeps_a_factor_on_each_side, capture_resize
- `tests/unittest/_torch/visual_gen/cosmos3_edge_diffusers_parity.py` modified +0/-1 (1 lines); hunks: -72,7 +72,6 @@ def spy(**kwargs):; symbols: spy

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_sigma_grid.py
@@ -22,7 +22,8 @@
-from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
+from diffusers import FlowMatchEulerDiscreteScheduler
+from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
@@ -368,8 +369,16 @@
-def _policy(*, native_flow_schedule: bool = False) -> tuple[Cosmos3SamplingPolicy, object]:
-    base = UniPCMultistepScheduler.from_config(BASE_UNIPC_CONFIG)
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_sim_transformer.py
@@ -83,6 +83,16 @@ def _cleanup_mpi_env():
+_TOKENS_PER_FRAME = A + (H // 2) * (W // 2)
+_ROLLOUT_SPEC = RolloutSpec(
+    window_tokens=(WINDOW_FRAMES - 1) * _TOKENS_PER_FRAME,
+    max_staged_tokens=CHUNK_FRAMES * _TOKENS_PER_FRAME,
+    causal_blocks={
+        _TOKENS_PER_FRAME: CHUNK_FRAMES,
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py
@@ -15,7 +15,10 @@
```

### PR #20707 - [None][chore] VisualGen: windowed paged K/V cache for causal video rollouts

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20707
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_sim_ulysses.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_sim_transformer.py`; associated commits `29c3f1e842d0`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +5457/-5650, 10379 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py` modified +9/-9 (18 lines); hunks: -38,7 +38,7; -334,7 +334,7 @@ class _SimRollout:; symbols: _SimRollout, __init__, _kv_geometry, _pool_bytes_for_tokens
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +3/-3 (6 lines); hunks: -34,7 +34,7; -1928,7 +1928,7 @@ def _run_gen_stack(; symbols: _run_gen_stack, write_prompt_kv, forward_causal
- `tests/unittest/_torch/visual_gen/test_cosmos3_sim_transformer.py` modified +10/-8 (18 lines); hunks: -36,7 +36,7; -161,13 +161,13 @@ def model(request):; symbols: model, make_cache, open_with_prompt, cached_kv
- `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py` modified +8/-8 (16 lines); hunks: -33,7 +33,7; -158,14 +158,14 @@ def test_window_tokens_invert_the_pool_size():; symbols: test_window_tokens_invert_the_pool_size, test_settings_require_the_checkpoint_keys, test_pool_built_without_warmup_takes_its_share_of_free_memory, pipe_on_backend
- `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_sim_ulysses.py` modified +2/-4 (6 lines); hunks: -213,16 +213,14 @@ def build_and_fail():; symbols: build_and_fail, FailingOnce, __init__

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py
@@ -38,7 +38,7 @@
-from ...cache import BlockCausalKVCacheManager, RolloutSpec
+from ...cache import PagedRolloutKVCache, RolloutSpec
@@ -334,7 +334,7 @@ class _SimRollout:
-    kv_cache: BlockCausalKVCacheManager
+    kv_cache: PagedRolloutKVCache
@@ -471,7 +471,7 @@ def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -34,7 +34,7 @@
-from tensorrt_llm._torch.visual_gen.cache import BlockCausalKVCacheManager, ForwardPlan
+from tensorrt_llm._torch.visual_gen.cache import ForwardPlan, PagedRolloutKVCache
@@ -1928,7 +1928,7 @@ def _run_gen_stack(
-        kv_cache: BlockCausalKVCacheManager,
+        kv_cache: PagedRolloutKVCache,
@@ -2011,7 +2011,7 @@ def forward_causal(
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_sim_transformer.py
@@ -36,7 +36,7 @@
```

### PR #23680 - [None][fix] Adjust VisualGen LPIPS thresholds and prune dynamic quant tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23680
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json`, `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip`, `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py`; associated commits `059e38dc6a1e`
- Generated inventory (not a manual audit): GitHub files API, 32 files, +59/-713, 1087 patch lines available.

- `tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py` modified +3/-11 (14 lines); hunks: -102,8 +102,7; -123,10 +122,7 @@ class Cosmos3AccuracyCase:; symbols: Cosmos3AccuracyCase, _build_cosmos3_accuracy_cases
- `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip` modified +2/-2 (4 lines); hunks: -1,3 +1,3
- `tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json` modified +1/-1 (2 lines); hunks: -17,7 +17,7

```diff
diff -- tests/integration/defs/examples/visual_gen/test_visual_gen_cosmos3.py
@@ -102,8 +102,7 @@
-COSMOS3_FEATURE_LPIPS_THRESHOLD = 0.05
-COSMOS3_NVFP4_LPIPS_THRESHOLD = 0.15
+COSMOS3_NVFP4_LPIPS_THRESHOLD = 0.2
@@ -123,10 +122,7 @@ class Cosmos3AccuracyCase:
-COSMOS3_FEATURE_PROFILES = (
-    ("fp8-blockwise", FeatureConfigState(quantization="FP8_BLOCK_SCALES")),
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3.zip
@@ -1,3 +1,3 @@
-oid sha256:d70fb60ba4c659ac52d0f4956f8d91292b99ee172e4720e407d48d1250f83e65
-size 6509351
+oid sha256:cc70eec979c9f22c1ee41e81dc261f4179330562f8962e8908b996154800992f
+size 5156466
diff -- tests/integration/defs/examples/visual_gen/golden/visual_gen_lpips/cosmos3_nano_nvfp4_lpips_golden.json
@@ -17,7 +17,7 @@
-  "lpips_threshold": 0.15,
+  "lpips_threshold": 0.2,
```

### PR #22831 - [#20141][fix] Share one video frame plan between the loader and the model processor

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22831
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3.py`, `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py`; associated commits `b203a9118552`
- Generated inventory (not a manual audit): GitHub files API, 47 files, +2705/-400, 4557 patch lines available.

- `tensorrt_llm/_torch/models/modeling_cosmos3.py` modified +4/-0 (4 lines); hunks: -15,6 +15,7; -57,6 +58,9 @@ def _get_cosmos3_model_paths(config: PretrainedConfig) -> Tupl...; symbols: _get_cosmos3_model_paths, Cosmos3InputProcessor, get_preferred_media_io_kwargs
- `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +4/-0 (4 lines); hunks: -47,6 +47,7; -964,6 +965,9 @@ def register_cosmos3_edge_processor() -> None:; symbols: register_cosmos3_edge_processor, Cosmos3EdgeInputProcessor, __init__
- `tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py` modified +3/-0 (3 lines); hunks: -400,6 +400,9 @@ def test_patch_merger_intermediate_width_is_optional():; symbols: test_patch_merger_intermediate_width_is_optional, TestCosmos3Edge, setUp

```diff
diff -- tensorrt_llm/_torch/models/modeling_cosmos3.py
@@ -15,6 +15,7 @@
+from ...inputs.video import VideoFrameSampler
@@ -57,6 +58,9 @@ def _get_cosmos3_model_paths(config: PretrainedConfig) -> Tuple[str, str, str]:
+    # Keep the frames of an already sampled clip unless the request asks for sampling.
+    video_frame_sampler = VideoFrameSampler(default_enabled=False)
diff -- tensorrt_llm/_torch/models/modeling_cosmos3_edge.py
@@ -47,6 +47,7 @@
+from ...inputs.video import VideoFrameSampler
@@ -964,6 +965,9 @@ def register_cosmos3_edge_processor() -> None:
+    # Keep the frames of an already sampled clip unless the request asks for sampling.
+    video_frame_sampler = VideoFrameSampler(default_enabled=False)
diff -- tests/unittest/_torch/modeling/test_modeling_cosmos3_edge.py
@@ -400,6 +400,9 @@ def test_patch_merger_intermediate_width_is_optional():
+    # Eight frames at temporal patch size 1 take about 16.4k prompt tokens.
+    video_token_budget = 32768
```

### PR #23849 - [None][feat] MoT shared attention enablement for DeCo-Attention via key ordering

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23849
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py`; associated commits `f646cf511f29`
- Generated inventory (not a manual audit): GitHub files API, 18 files, +1567/-257, 2751 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +10/-2 (12 lines); hunks: -77,9 +77,15 @@ def uses_static_fp8(model_config: DiffusionModelConfig) -> bool:; -838,6 +844,8 @@ def __init__(; symbols: uses_static_fp8, _cosmos3_cute_dsl_backend, __init__
- `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +26/-5 (31 lines); hunks: -27,6 +27,7; -182,13 +183,18; symbols: test_cosmos3_cross_attention_backend_resolution, test_cute_dsl_ulysses_backend_rejected, test_cosmos3_deco_rejected_on_sm120, _cleanup_mpi_env
- `tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py` modified +3/-0 (3 lines); hunks: -287,6 +287,9 @@ def test_topology_follows_quantization(checkpoint_subdir, st...; symbols: test_topology_follows_quantization

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -77,9 +77,15 @@ def uses_static_fp8(model_config: DiffusionModelConfig) -> bool:
-    """The generation attention runs DeCo-Attention unquantized on VANILLA."""
+    """Return CUTEDSL; DeCo-Attention on SM120 raises (its kernels serve SM100, SM103 and SM107)."""
-        return "VANILLA"
+        from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import target
+        if target.kernel_family() == "sm120":
+            raise ValueError(
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -27,6 +27,7 @@
+from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import target
@@ -182,13 +183,18 @@
-def test_cosmos3_cross_attention_backend_resolution(backend, mapping, expected):
+def test_cosmos3_cross_attention_backend_resolution(backend, mapping, expected, monkeypatch):
-    # Under DeCo-Attention, CUTEDSL resolves to VANILLA.
+    # With DeCo-Attention, CUTEDSL stays on SM100, SM103 and SM107 and raises on SM120.
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_fp8.py
@@ -287,6 +287,9 @@ def test_topology_follows_quantization(checkpoint_subdir, static_fp8):
```

### PR #24176 - [None][feat] VisualGen: per-request MP4 encoder settings and JSON work-log lines

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24176
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py`; associated commits `7172f6a835e6`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +3412/-139, 4236 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py` modified +1/-1 (2 lines); hunks: -1544,7 +1544,7 @@ def _rollout_chunk(; symbols: _rollout_chunk
- `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py` modified +52/-0 (52 lines); hunks: -1830,3 +1830,55 @@ def pipe_with(decode_device, offloaded=(), parallel_vae_s...; symbols: pipe_with, _chunk_pipe, test_rollout_chunk_records_each_generated_chunk_once

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_sim.py
@@ -1544,7 +1544,7 @@ def _rollout_chunk(
-                else enumerate(steps.timesteps)
+                else self._count_denoise_steps(enumerate(steps.timesteps), len(steps.timesteps))
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py
@@ -1830,3 +1830,55 @@ def pipe_with(decode_device, offloaded=(), parallel_vae_size=1):
+def _chunk_pipe():
+    """A pipeline with what ``_rollout_chunk`` reads: a transformer that returns ones,
+    the profiler off, and a request's work log."""
+    pipe = Cosmos3SimPipeline.__new__(Cosmos3SimPipeline)
+    pipe._device = torch.device("cpu")
+    pipe.pipeline_config = SimpleNamespace(torch_dtype=torch.float32)
```

### PR #24023 - [None][feat] Cross-attention in DeCo-Attention with valid key and query lengths and key token tags

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24023
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `5616bea4e71b`
- Generated inventory (not a manual audit): GitHub files API, 41 files, +1680/-749, 4843 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +11/-9 (20 lines); hunks: -77,15 +77,15 @@ def uses_static_fp8(model_config: DiffusionModelConfig) -> b...; -846,6 +846,8 @@ def __init__(; symbols: uses_static_fp8, _cosmos3_cute_dsl_backend, __init__
- `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +45/-10 (55 lines); hunks: -14,6 +14,7; -26,8 +27,8; symbols: test_cosmos3_cross_attention_backend_resolution, test_cosmos3_deco_cross_attention, test_cosmos3_cross_attention_rejects_cute_dsl_with_attention2d, test_cute_dsl_ulysses_backend_rejected

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -77,15 +77,15 @@ def uses_static_fp8(model_config: DiffusionModelConfig) -> bool:
-    """Return CUTEDSL; DeCo-Attention on SM120 raises (its kernels serve SM100, SM103 and SM107)."""
-    if get_quant_algorithm(quant_attention_config) == "deco_attention":
-        from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import target
-        if target.kernel_family() == "sm120":
-            raise ValueError(
-                "Cosmos3 with DeCo-Attention is not supported on SM120. Use attention backend "
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -14,6 +14,7 @@
+from unittest.mock import patch
@@ -26,8 +27,8 @@
+    create_attention_metadata_state,
-from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import target
@@ -183,20 +184,55 @@
-def test_cosmos3_cross_attention_backend_resolution(backend, mapping, expected, monkeypatch):
```

### PR #22788 - [None][perf] VisualGen: Overlap Ulysses exchanges with head-group attention

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22788
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `63c4b94ecfdf`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +6193/-356, 8870 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +1/-0 (1 lines); hunks: -855,6 +855,7 @@ def __init__(; symbols: __init__
- `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +40/-0 (40 lines); hunks: -197,6 +197,46 @@ def test_cosmos3_cross_attention_backend_resolution(backend...; symbols: test_cosmos3_cross_attention_backend_resolution, test_cosmos3_cross_attention_keeps_nccl_with_ce_plan, record_plan, test_cosmos3_deco_cross_attention

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -855,6 +855,7 @@ def __init__(
+                cross_attention_layer=True,
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -197,6 +197,46 @@ def test_cosmos3_cross_attention_backend_resolution(backend, mapping, expected):
+@pytest.mark.cpu_only
+def test_cosmos3_cross_attention_keeps_nccl_with_ce_plan(
+    monkeypatch: pytest.MonkeyPatch,
+) -> None:
+    from tensorrt_llm._torch.visual_gen.attention import attention as attention_module
+    from tensorrt_llm._torch.visual_gen.attention.attention import Attention
```

### PR #24120 - [None][test] Reduce VisualGen pre-merge setup and focus parallel video checks

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24120
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py`; associated commits `060b983dc3a8`
- Generated inventory (not a manual audit): GitHub files API, 23 files, +590/-202, 1348 patch lines available.

- `tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py` modified +26/-11 (37 lines); hunks: -79,8 +79,24 @@ def _cleanup_mpi_env():; -716,16 +732,15 @@ def test_resolution_is_keyed_on_output_kind(self, output_t...; symbols: _cleanup_mpi_env, _pipeline_cache, _cleanup_gpu, test_resolution_is_keyed_on_output_kind
- `tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py` modified +5/-1 (6 lines); hunks: -43,7 +43,11

```diff
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_pipeline.py
@@ -79,8 +79,24 @@ def _cleanup_mpi_env():
+@pytest.fixture(scope="module")
+def _pipeline_cache() -> Generator[dict[str, Cosmos3OmniMoTPipeline], None, None]:
+    pipelines: dict[str, Cosmos3OmniMoTPipeline] = {}
+    yield pipelines
+    pipelines.clear()
+    gc.collect()
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_distilled.py
@@ -43,7 +43,11 @@
-pytestmark = [pytest.mark.cosmos3, pytest.mark.usefixtures("disable_cosmos3_guardrails")]
+pytestmark = [
+    pytest.mark.cpu_only,
+    pytest.mark.cosmos3,
+    pytest.mark.usefixtures("disable_cosmos3_guardrails"),
+]
```

### PR #24552 - [https://nvbugs/6859087][fix] Validate parallel VAE resolutions on every rank

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24552
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py`; associated commits `cacb84241957`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +543/-7, 685 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +11/-0 (11 lines); hunks: -1409,6 +1409,7 @@ def _encode_video_tensor(self, video_tensor: torch.Tensor)...; -1838,6 +1839,16 @@ def _resolve_request(; symbols: _encode_video_tensor, _resolve_request
- `tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py` modified +208/-0 (208 lines); hunks: -65,6 +65,214; symbols: _tiny_cosmos_pretrained, test_request_resolution_checks_parallel_vae, encode_boundary, test_sim_prompt_only_one_frame_keeps_request

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -1409,6 +1409,7 @@ def _encode_video_tensor(self, video_tensor: torch.Tensor) -> torch.Tensor:
+        self.validate_parallel_vae_resolution(video_tensor.shape[-2], video_tensor.shape[-1])
@@ -1838,6 +1839,16 @@ def _resolve_request(
+        if getattr(self, "_parallel_vae_enabled", False):
+            scale = self.vae_scale_factor_spatial
+            if do_action:
+                assert action_content_h is not None and action_content_w is not None
diff -- tests/unittest/_torch/visual_gen/test_cosmos3_sim_pipeline.py
@@ -65,6 +65,214 @@
+def _tiny_cosmos_pretrained(*, action_gen=False):
+    return SimpleNamespace(
+        action_dim=16,
+        action_gen=action_gen,
+        hidden_size=32,
+        intermediate_size=64,
```

### PR #24431 - [None][fix] Resolve Pyrefly diagnostics in production Python code

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24431
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py`, `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py`; associated commits `e47847e670ca`
- Generated inventory (not a manual audit): GitHub files API, 281 files, +3095/-1319, 11841 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py` modified +5/-5 (10 lines); hunks: -3221,19 +3221,19 @@ def _forward_transfer(; symbols: _forward_transfer
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py` modified +4/-1 (5 lines); hunks: -46,7 +46,10
- `tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py` modified +2/-2 (4 lines); hunks: -439,7 +439,7 @@ def checkpoint_row(backbone: str, has_rollout: bool) -> str:; -452,7 +452,7 @@ def _normalize_condition_video_latent_indexes(; symbols: checkpoint_row, _normalize_condition_video_latent_indexes
- `tensorrt_llm/_torch/models/modeling_cosmos3_edge.py` modified +1/-0 (1 lines); hunks: -692,6 +692,7 @@ class Cosmos3EdgeImagesKwargs(Siglip2ImageProcessor.valid_kw...; symbols: Cosmos3EdgeImagesKwargs, Cosmos3EdgeImageProcessor

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/pipeline_cosmos3.py
@@ -3221,19 +3221,19 @@ def _forward_transfer(
-        video = host_output
+        output_video = host_output
-                video = check_video_safety(video, self.safety_checker)
+                output_video = check_video_safety(output_video, self.safety_checker)
-        if video is not None:
-            video = video.to(self.device)
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/sampling.py
@@ -46,7 +46,10 @@
-from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
+from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
+    FlowMatchEulerDiscreteScheduler,
+)
+from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/defaults.py
@@ -439,7 +439,7 @@ def checkpoint_row(backbone: str, has_rollout: bool) -> str:
-    indexes: Iterable[int] | None,
```

### PR #24180 - [None][feat] Require per-modality sampling tags for DeCo-Attention

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24180
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py`, `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py`; associated commits `fe147a8546b5`
- Generated inventory (not a manual audit): GitHub files API, 44 files, +972/-219, 2843 patch lines available.

- `tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py` modified +38/-4 (42 lines); hunks: -17,7 +17,7; -47,7 +47,7; symbols: _resolve_cosmos3_cross_attention_backend, _run_tags, _noop_offload_context, forward_with_kv
- `tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py` modified +17/-3 (20 lines); hunks: -37,6 +37,7; -238,7 +239,7 @@ def record_plan(inner: object, **kwargs: object) -> object:; symbols: record_plan, test_cosmos3_deco_cross_attention

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/cosmos3/transformer_cosmos3.py
@@ -17,7 +17,7 @@
-from typing import Any, Callable, ContextManager, Optional, Sequence, Tuple
+from typing import Any, Callable, ContextManager, Optional, Sequence, Tuple, Union
@@ -47,7 +47,7 @@
-from tensorrt_llm._torch.visual_gen.utils import SequenceSharder
+from tensorrt_llm._torch.visual_gen.utils import Modality, SequenceSharder, modality_tags
@@ -118,6 +118,14 @@ def _resolve_cosmos3_cross_attention_backend(
diff -- tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py
@@ -37,6 +37,7 @@
+from tensorrt_llm._torch.visual_gen.utils import Modality
@@ -238,7 +239,7 @@ def record_plan(inner: object, **kwargs: object) -> object:
-    """A fused generation projection still attends to a separate text prefix."""
+    """A fused generation projection still attends to a separate text prefix and tags each row."""
@@ -262,14 +263,27 @@ def test_cosmos3_deco_cross_attention(require_deco_kernels):
-    inputs = (q, k, v, kt, vt, [0, 16], None)
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
