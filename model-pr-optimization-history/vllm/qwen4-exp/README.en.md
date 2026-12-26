# vLLM Qwen4-Exp (Qwen3.8-Flash-Next) Model PR Optimization History

## 2026-12-12 · The 32-row boundary in Qwen4Exp hyper-connections

[PR #73348](https://github.com/vllm-project/vllm/pull/73348) merged on 2026-12-10 at 14:45:37 UTC.
Reviewed all 21 diff lines at `1880c74db67125a5ae452a493806bee73babc2f2`.
The only file changed was [vllm/models/qwen4_exp/nvidia/hyperconnection.py](https://github.com/vllm-project/vllm/blob/5f121cffb49909094ea8bc34ed6523656296afb0/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L236-L281) (+6/−3).

Both `mix` and `combine_and_mix` pass the low-rank activation and normalized streams to `_up_gate_mix`.
Its dispatch key is `xn.shape[0]`, the rows in this invocation. A long prompt can be chunked into several calls.
The previous large-row path wrote the gate projection before reading it back for the gated mean.
The new SM120-family branch adds `if self._use_hc_up_gate_mix_triton and num_tokens > 32:` so the supported path can fuse the projection with mixing.

| Rows in this call | SM120 family | SM80 family |
| --- | --- | --- |
| 32 | CuTe small-M | Triton |
| 33 | Triton | Triton |

The table assumes both kernels are supported, batch invariance is off and the projection is unwrapped. [Initialization](https://github.com/vllm-project/vllm/blob/5f121cffb49909094ea8bc34ed6523656296afb0/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L163-L171) also checks weight and stream support.
A LoRA wrapper must execute the module to preserve its delta.

**Validation.** Exercised the extracted dispatch with stand-ins for the platform and kernels on CPU. Confirmed SM120 at 32 and 33 and SM80 at 32, including fallback with a wrapped projection or disabled flags.
The PR author reports median TTFT of 348.9 → 339.2 ms for 8192-token prefill on RTX PRO 6000 Blackwell with Qwen4-35B-A3B-FP8, four runs per side. That timing is upstream evidence only. Recheck row counts, kernel identity and numerical agreement before benchmarking another GPU.

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tests/evals/qwen4_exp/README.md` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `tests/evals/qwen4_exp/__init__.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `tests/evals/qwen4_exp/configs/Qwen3.8-Flash-Next-FP8-rocm.yaml` | no retained PR matched this path |
| `tests/evals/qwen4_exp/configs/Qwen3.8-Flash-Next-FP8.yaml` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `tests/evals/qwen4_exp/configs/models-b200.txt` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `tests/evals/qwen4_exp/configs/models-h200.txt` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `tests/evals/qwen4_exp/configs/models-rocm.txt` | no retained PR matched this path |
| `tests/evals/qwen4_exp/conftest.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `tests/evals/qwen4_exp/test_accuracy.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `tests/kernels/test_qwen4_exp_cpu_kernels.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `tests/models/qwen4_exp/__init__.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `tests/models/qwen4_exp/amd_specialized_decode/test_mono_forward_dispatch.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973), [#72507](https://github.com/vllm-project/vllm/pull/72507) |
| `tests/models/qwen4_exp/test_config.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#55272](https://github.com/vllm-project/vllm/pull/55272), [#56322](https://github.com/vllm-project/vllm/pull/56322), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#59958](https://github.com/vllm-project/vllm/pull/59958), [#60234](https://github.com/vllm-project/vllm/pull/60234), [#61471](https://github.com/vllm-project/vllm/pull/61471), [#61770](https://github.com/vllm-project/vllm/pull/61770), [#62318](https://github.com/vllm-project/vllm/pull/62318), [#62675](https://github.com/vllm-project/vllm/pull/62675), [#62847](https://github.com/vllm-project/vllm/pull/62847), [#67725](https://github.com/vllm-project/vllm/pull/67725), ... (14 total) |
| `tests/models/qwen4_exp/test_hc_ops.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#54687](https://github.com/vllm-project/vllm/pull/54687), [#58957](https://github.com/vllm-project/vllm/pull/58957), [#64898](https://github.com/vllm-project/vllm/pull/64898), [#66461](https://github.com/vllm-project/vllm/pull/66461), [#66784](https://github.com/vllm-project/vllm/pull/66784), [#66791](https://github.com/vllm-project/vllm/pull/66791), [#68154](https://github.com/vllm-project/vllm/pull/68154), [#70160](https://github.com/vllm-project/vllm/pull/70160), [#70750](https://github.com/vllm-project/vllm/pull/70750), [#71659](https://github.com/vllm-project/vllm/pull/71659), [#71876](https://github.com/vllm-project/vllm/pull/71876), ... (15 total) |
| `tests/models/qwen4_exp/test_hc_ops_amd.py` | [#59442](https://github.com/vllm-project/vllm/pull/59442), [#66307](https://github.com/vllm-project/vllm/pull/66307), [#71659](https://github.com/vllm-project/vllm/pull/71659), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `tests/models/qwen4_exp/test_mega_moe.py` | [#64315](https://github.com/vllm-project/vllm/pull/64315) |
| `tests/models/qwen4_exp/test_model_cpu.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `tests/models/qwen4_exp/test_model_xpu.py` | [#71866](https://github.com/vllm-project/vllm/pull/71866), [#71939](https://github.com/vllm-project/vllm/pull/71939) |
| `tests/models/qwen4_exp/test_ple.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#54371](https://github.com/vllm-project/vllm/pull/54371), [#54517](https://github.com/vllm-project/vllm/pull/54517), [#54722](https://github.com/vllm-project/vllm/pull/54722), [#55272](https://github.com/vllm-project/vllm/pull/55272), [#55309](https://github.com/vllm-project/vllm/pull/55309), [#55375](https://github.com/vllm-project/vllm/pull/55375), [#56273](https://github.com/vllm-project/vllm/pull/56273), [#56322](https://github.com/vllm-project/vllm/pull/56322), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#57497](https://github.com/vllm-project/vllm/pull/57497), [#58489](https://github.com/vllm-project/vllm/pull/58489), ... (26 total) |
| `tests/models/qwen4_exp/test_ple_xpu.py` | [#71939](https://github.com/vllm-project/vllm/pull/71939) |
| `tests/models/qwen4_exp/test_qsa_amd.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#60650](https://github.com/vllm-project/vllm/pull/60650), [#61529](https://github.com/vllm-project/vllm/pull/61529), [#62589](https://github.com/vllm-project/vllm/pull/62589), [#62590](https://github.com/vllm-project/vllm/pull/62590), [#64110](https://github.com/vllm-project/vllm/pull/64110), [#65474](https://github.com/vllm-project/vllm/pull/65474), [#70126](https://github.com/vllm-project/vllm/pull/70126), [#71659](https://github.com/vllm-project/vllm/pull/71659), [#73048](https://github.com/vllm-project/vllm/pull/73048), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `tests/models/qwen4_exp/test_qsa_prepare.py` | [#57097](https://github.com/vllm-project/vllm/pull/57097), [#59533](https://github.com/vllm-project/vllm/pull/59533), [#64110](https://github.com/vllm-project/vllm/pull/64110), [#70349](https://github.com/vllm-project/vllm/pull/70349), [#71659](https://github.com/vllm-project/vllm/pull/71659), [#73459](https://github.com/vllm-project/vllm/pull/73459), [#75342](https://github.com/vllm-project/vllm/pull/75342) |
| `tests/models/qwen4_exp/test_qsa_prepare_amd.py` | [#61529](https://github.com/vllm-project/vllm/pull/61529), [#64110](https://github.com/vllm-project/vllm/pull/64110) |
| `tests/models/qwen4_exp/test_qsa_reference.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#54513](https://github.com/vllm-project/vllm/pull/54513), [#54873](https://github.com/vllm-project/vllm/pull/54873), [#54890](https://github.com/vllm-project/vllm/pull/54890), [#54915](https://github.com/vllm-project/vllm/pull/54915), [#55272](https://github.com/vllm-project/vllm/pull/55272), [#55309](https://github.com/vllm-project/vllm/pull/55309), [#55557](https://github.com/vllm-project/vllm/pull/55557), [#57097](https://github.com/vllm-project/vllm/pull/57097), [#58961](https://github.com/vllm-project/vllm/pull/58961), [#59528](https://github.com/vllm-project/vllm/pull/59528), [#60023](https://github.com/vllm-project/vllm/pull/60023), ... (28 total) |
| `tests/models/qwen4_exp/test_qsa_xpu.py` | [#71866](https://github.com/vllm-project/vllm/pull/71866), [#71939](https://github.com/vllm-project/vllm/pull/71939) |
| `tests/models/qwen4_exp/test_tpsp.py` | [#56322](https://github.com/vllm-project/vllm/pull/56322), [#61471](https://github.com/vllm-project/vllm/pull/61471), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` | [#54513](https://github.com/vllm-project/vllm/pull/54513), [#54873](https://github.com/vllm-project/vllm/pull/54873), [#64110](https://github.com/vllm-project/vllm/pull/64110), [#67741](https://github.com/vllm-project/vllm/pull/67741), [#71659](https://github.com/vllm-project/vllm/pull/71659), [#72087](https://github.com/vllm-project/vllm/pull/72087), [#74707](https://github.com/vllm-project/vllm/pull/74707), [#74770](https://github.com/vllm-project/vllm/pull/74770), [#74773](https://github.com/vllm-project/vllm/pull/74773) |
| `vllm/models/qwen4_exp/__init__.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#57294](https://github.com/vllm-project/vllm/pull/57294), [#71866](https://github.com/vllm-project/vllm/pull/71866) |
| `vllm/models/qwen4_exp/amd/__init__.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `vllm/models/qwen4_exp/amd/hyperconnection.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#59442](https://github.com/vllm-project/vllm/pull/59442), [#61454](https://github.com/vllm-project/vllm/pull/61454), [#66784](https://github.com/vllm-project/vllm/pull/66784), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `vllm/models/qwen4_exp/amd/low_latency_gemm.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `vllm/models/qwen4_exp/amd/model.py` | [#51289](https://github.com/vllm-project/vllm/pull/51289), [#53896](https://github.com/vllm-project/vllm/pull/53896), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#60021](https://github.com/vllm-project/vllm/pull/60021), [#60234](https://github.com/vllm-project/vllm/pull/60234), [#60650](https://github.com/vllm-project/vllm/pull/60650), [#61471](https://github.com/vllm-project/vllm/pull/61471), [#71973](https://github.com/vllm-project/vllm/pull/71973), [#71999](https://github.com/vllm-project/vllm/pull/71999), [#72364](https://github.com/vllm-project/vllm/pull/72364), [#72846](https://github.com/vllm-project/vllm/pull/72846), [#73121](https://github.com/vllm-project/vllm/pull/73121), ... (13 total) |
| `vllm/models/qwen4_exp/amd/model_state.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#60234](https://github.com/vllm-project/vllm/pull/60234), [#62675](https://github.com/vllm-project/vllm/pull/62675) |
| `vllm/models/qwen4_exp/amd/mtp.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#60021](https://github.com/vllm-project/vllm/pull/60021), [#60234](https://github.com/vllm-project/vllm/pull/60234), [#60650](https://github.com/vllm-project/vllm/pull/60650), [#61471](https://github.com/vllm-project/vllm/pull/61471), [#61770](https://github.com/vllm-project/vllm/pull/61770), [#71659](https://github.com/vllm-project/vllm/pull/71659), [#71973](https://github.com/vllm-project/vllm/pull/71973), [#71999](https://github.com/vllm-project/vllm/pull/71999), [#72846](https://github.com/vllm-project/vllm/pull/72846), [#73162](https://github.com/vllm-project/vllm/pull/73162), ... (13 total) |
| `vllm/models/qwen4_exp/amd/ops/__init__.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `vllm/models/qwen4_exp/amd/ops/hc.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#64820](https://github.com/vllm-project/vllm/pull/64820), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `vllm/models/qwen4_exp/amd/ops/qsa.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#60650](https://github.com/vllm-project/vllm/pull/60650), [#61529](https://github.com/vllm-project/vllm/pull/61529), [#62589](https://github.com/vllm-project/vllm/pull/62589), [#62590](https://github.com/vllm-project/vllm/pull/62590), [#65474](https://github.com/vllm-project/vllm/pull/65474), [#70126](https://github.com/vllm-project/vllm/pull/70126), [#71659](https://github.com/vllm-project/vllm/pull/71659), [#71992](https://github.com/vllm-project/vllm/pull/71992), [#73048](https://github.com/vllm-project/vllm/pull/73048), [#75342](https://github.com/vllm-project/vllm/pull/75342) |
| `vllm/models/qwen4_exp/amd/ops/qsa_prepare.py` | [#61529](https://github.com/vllm-project/vllm/pull/61529), [#75342](https://github.com/vllm-project/vllm/pull/75342) |
| `vllm/models/qwen4_exp/amd/ple_layer.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#56273](https://github.com/vllm-project/vllm/pull/56273), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#57497](https://github.com/vllm-project/vllm/pull/57497), [#60021](https://github.com/vllm-project/vllm/pull/60021), [#61454](https://github.com/vllm-project/vllm/pull/61454), [#61471](https://github.com/vllm-project/vllm/pull/61471), [#68574](https://github.com/vllm-project/vllm/pull/68574), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `vllm/models/qwen4_exp/amd/qsa.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#59945](https://github.com/vllm-project/vllm/pull/59945), [#60650](https://github.com/vllm-project/vllm/pull/60650), [#61529](https://github.com/vllm-project/vllm/pull/61529), [#64110](https://github.com/vllm-project/vllm/pull/64110), [#65812](https://github.com/vllm-project/vllm/pull/65812), [#70114](https://github.com/vllm-project/vllm/pull/70114), [#71973](https://github.com/vllm-project/vllm/pull/71973), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `vllm/models/qwen4_exp/amd/qsa_indexer.py` | [#60650](https://github.com/vllm-project/vllm/pull/60650), [#62589](https://github.com/vllm-project/vllm/pull/62589), [#64110](https://github.com/vllm-project/vllm/pull/64110), [#65474](https://github.com/vllm-project/vllm/pull/65474), [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/models/qwen4_exp/amd/specialized_decode/README.md` | [#71973](https://github.com/vllm-project/vllm/pull/71973), [#72507](https://github.com/vllm-project/vllm/pull/72507), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `vllm/models/qwen4_exp/amd/specialized_decode/__init__.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/__init__.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/__init__.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/epoch.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/guard.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/ops.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/peer.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/plan.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/sync.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/config.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/kernel.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/layout.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/packing.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973) |
| `vllm/models/qwen4_exp/amd/specialized_decode/mono/runner.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973), [#72507](https://github.com/vllm-project/vllm/pull/72507) |
| `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py` | [#71973](https://github.com/vllm-project/vllm/pull/71973), [#72507](https://github.com/vllm-project/vllm/pull/72507), [#73162](https://github.com/vllm-project/vllm/pull/73162) |
| `vllm/models/qwen4_exp/common/__init__.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896) |
| `vllm/models/qwen4_exp/common/hyperconnection.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#61471](https://github.com/vllm-project/vllm/pull/61471), [#72364](https://github.com/vllm-project/vllm/pull/72364) |
| `vllm/models/qwen4_exp/common/ngram_embedding.py` | [#56273](https://github.com/vllm-project/vllm/pull/56273), [#56322](https://github.com/vllm-project/vllm/pull/56322), [#57497](https://github.com/vllm-project/vllm/pull/57497), [#59443](https://github.com/vllm-project/vllm/pull/59443), [#59848](https://github.com/vllm-project/vllm/pull/59848), [#59958](https://github.com/vllm-project/vllm/pull/59958), [#59990](https://github.com/vllm-project/vllm/pull/59990), [#60142](https://github.com/vllm-project/vllm/pull/60142), [#60390](https://github.com/vllm-project/vllm/pull/60390), [#61454](https://github.com/vllm-project/vllm/pull/61454), [#61471](https://github.com/vllm-project/vllm/pull/61471), [#62847](https://github.com/vllm-project/vllm/pull/62847), ... (14 total) |
| `vllm/models/qwen4_exp/common/ops/__init__.py` | [#60021](https://github.com/vllm-project/vllm/pull/60021) |
| `vllm/models/qwen4_exp/common/ops/ple.py` | [#56322](https://github.com/vllm-project/vllm/pull/56322), [#60021](https://github.com/vllm-project/vllm/pull/60021), [#61454](https://github.com/vllm-project/vllm/pull/61454), [#64820](https://github.com/vllm-project/vllm/pull/64820) |
| `vllm/models/qwen4_exp/common/ple.py` | [#53896](https://github.com/vllm-project/vllm/pull/53896), [#61454](https://github.com/vllm-project/vllm/pull/61454), [#65692](https://github.com/vllm-project/vllm/pull/65692), [#70786](https://github.com/vllm-project/vllm/pull/70786) |
| `vllm/models/qwen4_exp/common/qsa.py` | [#64110](https://github.com/vllm-project/vllm/pull/64110) |
| `vllm/models/qwen4_exp/common/qsa_indexer.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294), [#60650](https://github.com/vllm-project/vllm/pull/60650), [#64110](https://github.com/vllm-project/vllm/pull/64110), [#71242](https://github.com/vllm-project/vllm/pull/71242) |
| `vllm/models/qwen4_exp/cpu/__init__.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/gdn.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/hyperconnection.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/model.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/model_state.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/mtp.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/ngram_embedding.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/ops/__init__.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/ops/ple.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/ops/qsa.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/ple_layer.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/qsa.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| `vllm/models/qwen4_exp/cpu/qsa_indexer.py` | [#57294](https://github.com/vllm-project/vllm/pull/57294) |
| ... | 44 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 131
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 131
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-08-31 | [#53896](https://github.com/vllm-project/vllm/pull/53896) | merged | [Model] Support Qwen3.8-Flash-Next | `vllm/models/qwen4_exp/nvidia/ple_layer.py`, `vllm/models/qwen4_exp/amd/ple_layer.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py` |
| 2026-09-01 | [#54560](https://github.com/vllm-project/vllm/pull/54560) | merged | [Kernel][Qwen] Add Hopper LL-GEMM tuning table for Qwen4Exp | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-09-02 | [#54513](https://github.com/vllm-project/vllm/pull/54513) | merged | [Qwen3.8-Flash-Next] Separate prefill and decode paths for QSA indexer | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `tests/models/qwen4_exp/test_qsa_reference.py` |
| 2026-09-02 | [#54517](https://github.com/vllm-project/vllm/pull/54517) | merged | [Qwen3.8-Flash-Next] Fuse Qwen4Exp PLE kernels | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py`, `vllm/models/qwen4_exp/nvidia/ops/ple.py` |
| 2026-09-02 | [#54722](https://github.com/vllm-project/vllm/pull/54722) | merged | [Qwen4] validate FP8 PLE weight scale after loading | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py` |
| 2026-09-04 | [#54687](https://github.com/vllm-project/vllm/pull/54687) | merged | [Kernel] Reuse Qwen4Exp HC combine-norm for MTP input | `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-09-04 | [#54873](https://github.com/vllm-project/vllm/pull/54873) | merged | [Qwen3.8-Flash-Next] Improve QSA sparse GQA for prefill and short-ctx decode | `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` |
| 2026-09-04 | [#54915](https://github.com/vllm-project/vllm/pull/54915) | merged | [Qwen3.8-Flash-Next] Compact indexer logits workspace to improve prefill efficiency | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/common/qsa_cache.py` |
| 2026-09-05 | [#55375](https://github.com/vllm-project/vllm/pull/55375) | merged | [Bugfix][Qwen4Exp] fix state index strides in fused PLE conv | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ops/ple.py` |
| 2026-09-07 | [#54890](https://github.com/vllm-project/vllm/pull/54890) | merged | [Qwen3.8-Flash-Next] Support FP8 indexer cache for QSA | `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`, `vllm/models/qwen4_exp/common/qsa_cache.py` |
| 2026-09-07 | [#55272](https://github.com/vllm-project/vllm/pull/55272) | merged | [Qwen3.8-Flash-Next] Remove torch.compile for NVIDIA implementation | `vllm/models/qwen4_exp/nvidia/qsa.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py` |
| 2026-09-09 | [#54371](https://github.com/vllm-project/vllm/pull/54371) | merged | [Qwen4Exp] Support UVA PLE-offload and Engram tensor parallelism | `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py`, `tests/models/qwen4_exp/test_ple.py` |
| 2026-09-14 | [#55309](https://github.com/vllm-project/vllm/pull/55309) | merged | [Qwen3.8-Flash-Next] Fuse PLE residual and QSA output gate | `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py`, `vllm/models/qwen4_exp/nvidia/ops/ple.py` |
| 2026-09-16 | [#55557](https://github.com/vllm-project/vllm/pull/55557) | merged | [Model] Qwen4Exp: fp8_e4m3 main KV cache on the QSA path | `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `tests/models/qwen4_exp/test_qsa_reference.py` |
| 2026-09-17 | [#57273](https://github.com/vllm-project/vllm/pull/57273) | merged | [Perf][Model] Qwen4Exp QSA: sm_90 tuning table for _select_config | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` |
| 2026-09-25 | [#57497](https://github.com/vllm-project/vllm/pull/57497) | merged | [Qwen4Exp][ROCm] PLE n-gram table CPU offload | `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`, `tests/models/qwen4_exp/test_ple.py` |
| 2026-09-25 | [#58489](https://github.com/vllm-project/vllm/pull/58489) | merged | [Bugfix][Qwen4Exp] Keep pinned PLE prefetch ids out of the CUDA graph pool | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` |
| 2026-09-27 | [#57105](https://github.com/vllm-project/vllm/pull/57105) | merged | [Qwen3.8-Flash-Next] Avoid memory fragmentation in QSA indexer logits workspace | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` |
| 2026-09-28 | [#58957](https://github.com/vllm-project/vllm/pull/58957) | merged | [Perf][Qwen4Exp] Fuse HC down projection and SiLU on NVIDIA | `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_mma.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` |
| 2026-09-28 | [#58961](https://github.com/vllm-project/vllm/pull/58961) | merged | [Bugfix][Qwen4Exp] Release the profiling KV cache held by QSA key views | `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/common/qsa_cache.py` |
| 2026-09-29 | [#51289](https://github.com/vllm-project/vllm/pull/51289) | merged | [Model] Extend device-side mm normalization to Qwen3VL/Qwen3.5/Qwen4Next | `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/nvidia/model.py` |
| 2026-10-01 | [#57097](https://github.com/vllm-project/vllm/pull/57097) | merged | [Qwen3.8-Flash-Next] Fuse main QK-norm/RoPE/gate and KV-cache write into the QSA pre-indexer launch | `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_prepare.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-10-01 | [#59214](https://github.com/vllm-project/vllm/pull/59214) | merged | [Perf][Qwen4Exp] Add SM100 low-latency decode GEMM plans | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-10-02 | [#57387](https://github.com/vllm-project/vllm/pull/57387) | merged | [Model] Use upstream GLM-5.3 and Qwen4-Exp configs and processor | `vllm/models/glm5next/common/model.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/nvidia/model.py` |
| 2026-10-02 | [#59753](https://github.com/vllm-project/vllm/pull/59753) | merged | [Perf][Qwen4Exp] Add SM121 TP=1 skinny-GEMM plans | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-10-05 | [#59990](https://github.com/vllm-project/vllm/pull/59990) | merged | [Bugfix] Fix Qwen4Exp PLE embedding rejecting INC (AutoRound) checkpoints | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py` |
| 2026-10-05 | [#59533](https://github.com/vllm-project/vllm/pull/59533) | merged | [Perf][Qwen4Exp] Merge QSA QKVG and indexer QK projections | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` |
| 2026-10-05 | [#59443](https://github.com/vllm-project/vllm/pull/59443) | merged | [Bugfix][Qwen4Exp] Load PLE tables unquantized under Quark checkpoints | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py` |
| 2026-10-05 | [#60027](https://github.com/vllm-project/vllm/pull/60027) | merged | [Perf][Qwen4Exp] Keep the HC up projection on the skinny GEMM path | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-10-05 | [#60023](https://github.com/vllm-project/vllm/pull/60023) | merged | [Bugfix][Qwen4Exp] Honor --kv-cache-dtype-skip-layers in QSA attention | `vllm/models/qwen4_exp/nvidia/qsa.py`, `tests/models/qwen4_exp/test_qsa_reference.py` |
| 2026-10-06 | [#60142](https://github.com/vllm-project/vllm/pull/60142) | merged | [Bugfix] Fix Qwen4Exp FP8 PLE pinned lookup kernel failing to compile below SM89 | `vllm/models/qwen4_exp/common/ngram_embedding.py` |
| 2026-10-07 | [#59945](https://github.com/vllm-project/vllm/pull/59945) | merged | [Bugfix][Qwen4Exp] Derive the QSA head_dim from the unsharded head count | `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-10-08 | [#60021](https://github.com/vllm-project/vllm/pull/60021) | merged | [ROCm][Qwen4Exp] Use fused PLE Triton kernels on the AMD backend | `vllm/models/qwen4_exp/amd/ple_layer.py`, `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/amd/model.py` |
| 2026-10-08 | [#59528](https://github.com/vllm-project/vllm/pull/59528) | merged | [Bugfix] Keep the GLM-5.3 kpool tail and Qwen4 QSA ring out of the null block | `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/common/qsa_cache.py`, `vllm/v1/attention/backends/mla/indexer.py` |
| 2026-10-09 | [#60776](https://github.com/vllm-project/vllm/pull/60776) | merged | [Perf][Qwen4Exp] Retune H200 M=4 merged QSA LL-GEMM plan | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-10-12 | [#56322](https://github.com/vllm-project/vllm/pull/56322) | merged | [Qwen4Exp] support Sequence Parallelism for Qwen3.8-Flash-Next | `tests/models/qwen4_exp/test_tpsp.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `tests/models/qwen4_exp/test_ple.py` |
| 2026-10-13 | [#60602](https://github.com/vllm-project/vllm/pull/60602) | merged | [Model][Qwen4Exp] FP8 QSA main KV cache on Ampere (sm_80, sm_86) | `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-10-13 | [#61437](https://github.com/vllm-project/vllm/pull/61437) | merged | [Perf][Qwen4Exp] Add SM121 TP=2 merged QSA projection plans | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-10-14 | [#56273](https://github.com/vllm-project/vllm/pull/56273) | merged | [Quantization] Support packed NVFP4 Qwen4Exp PLE embeddings | `vllm/models/qwen4_exp/common/ngram_embedding.py`, `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` |
| 2026-10-14 | [#60992](https://github.com/vllm-project/vllm/pull/60992) | merged | [Perf][Model][Qwen4Exp] QSA: decode four FP8 e4m3 bytes per register below sm_89 | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` |
| 2026-10-16 | [#61471](https://github.com/vllm-project/vllm/pull/61471) | merged | [ROCm][Qwen4Exp] Support HC and MoE sequence parallelism on ROCm | `vllm/models/qwen4_exp/amd/ple_layer.py`, `vllm/models/qwen4_exp/amd/model.py`, `tests/models/qwen4_exp/test_tpsp.py` |
| 2026-10-18 | [#61454](https://github.com/vllm-project/vllm/pull/61454) | merged | [Qwen4Exp] Clean up HC and PLE implementations for Qwen3.8-Flash-Next | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ple.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py` |
| 2026-10-20 | [#61601](https://github.com/vllm-project/vllm/pull/61601) | merged | [Perf][Qwen4Exp] Internal prefill checkpoints for the PLE short conv | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py` |
| 2026-10-27 | [#60234](https://github.com/vllm-project/vllm/pull/60234) | merged | [Bugfix] Allow pipeline parallelism for Qwen4Exp PLE models and their MTP drafter | `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/nvidia/model.py` |
| 2026-10-27 | [#60490](https://github.com/vllm-project/vllm/pull/60490) | merged | [Bugfix][Qwen4Exp] Reserve QSA indexer prefill workspace during memory profiling | `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-10-27 | [#62318](https://github.com/vllm-project/vllm/pull/62318) | merged | [Bugfix][Model] Qwen3.8-Flash-Next: load checkpoints with quantized q/k/v and a BF16 QSA indexer | `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-10-29 | [#61529](https://github.com/vllm-project/vllm/pull/61529) | merged | [ROCm][Qwen4Exp] Enable fp8 KV and indexer caches on the AMD QSA path | `vllm/models/qwen4_exp/amd/qsa.py`, `tests/models/qwen4_exp/test_qsa_prepare_amd.py`, `tests/models/qwen4_exp/test_qsa_amd.py` |
| 2026-10-30 | [#64110](https://github.com/vllm-project/vllm/pull/64110) | merged | [Qwen4Exp] Remove FlashAttention dependency and standardize QSA naming | `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/common/qsa.py` |
| 2026-10-30 | [#59958](https://github.com/vllm-project/vllm/pull/59958) | merged | [Qwen4Exp] PLE disk offload | `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`, `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py` |
| 2026-10-31 | [#64820](https://github.com/vllm-project/vllm/pull/64820) | merged | [Kernel] Qwen4Exp: compute HyperConnection and PLE gate row offsets in int64 | `vllm/models/qwen4_exp/amd/ops/hc.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `vllm/models/qwen4_exp/common/ops/ple.py` |
| 2026-11-04 | [#65619](https://github.com/vllm-project/vllm/pull/65619) | merged | [Perf][Qwen4Exp] Share the QSA top-k buffer across layers | `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/nvidia/mtp.py` |
| 2026-11-04 | [#61770](https://github.com/vllm-project/vllm/pull/61770) | merged | [Bugfix][ROCm][Qwen4Exp] Remap Quark layer names for the MTP draft model | `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/mtp.py` |
| 2026-11-05 | [#65692](https://github.com/vllm-project/vllm/pull/65692) | merged | [Perf][Qwen4Exp] Route the PLE shard copy through copy_weight_ | `vllm/models/qwen4_exp/common/ple.py` |
| 2026-11-05 | [#64898](https://github.com/vllm-project/vllm/pull/64898) | merged | [Perf][Qwen4Exp] Fuse HyperConnection up projection and gate mix for long prefills | `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-11-05 | [#65812](https://github.com/vllm-project/vllm/pull/65812) | merged | [Bugfix] Honor checkpoint FP8 KV scales in Qwen4Exp QSA | `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-11-08 | [#62675](https://github.com/vllm-project/vllm/pull/62675) | merged | [Bugfix][ROCm] Pad Qwen4Exp PLE n-gram inputs for piecewise CUDA graph replays | `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/amd/model_state.py` |
| 2026-11-09 | [#66461](https://github.com/vllm-project/vllm/pull/66461) | merged | [Bugfix][Qwen4Exp] Exclude the HC padding shard from the loaded-shard check | `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-11-09 | [#64315](https://github.com/vllm-project/vllm/pull/64315) | merged | [Model][Qwen4Exp] Run routed experts on DeepGEMM MegaMoE (MXFP8 or MXFP4) | `vllm/models/qwen4_exp/nvidia/mega_moe.py`, `tests/models/qwen4_exp/test_mega_moe.py`, `vllm/models/qwen4_exp/nvidia/model.py` |
| 2026-11-09 | [#60390](https://github.com/vllm-project/vllm/pull/60390) | merged | [Model][Core] Share the CPU-offloaded Qwen4Exp PLE table across co-located DP replicas | `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`, `tests/models/qwen4_exp/test_ple.py` |
| 2026-11-09 | [#66307](https://github.com/vllm-project/vllm/pull/66307) | merged | [CI][ROCm] Add AMD HC kernel tests for Qwen4 Exp and mirror the B200 HC step | `tests/models/qwen4_exp/test_hc_ops_amd.py` |
| 2026-11-09 | [#66512](https://github.com/vllm-project/vllm/pull/66512) | merged | [Perf][Qwen4Exp] Faster QSA kernel for large fp8 batches on Blackwell | `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py` |
| 2026-11-13 | [#66784](https://github.com/vllm-project/vllm/pull/66784) | merged | [Bugfix][Model Loader] Handle merged-linear padding for Qwen4Exp and Kimi KDA | `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/amd/hyperconnection.py` |
| 2026-11-16 | [#67728](https://github.com/vllm-project/vllm/pull/67728) | merged | [Perf][Qwen4Exp] Drop the defensive zero fill from the QSA output path | `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-11-16 | [#67725](https://github.com/vllm-project/vllm/pull/67725) | merged | [Perf][Qwen4Exp] Fuse the MTP drafter's pre-FC Gemma RMSNorms into one Triton launch | `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/nvidia/mtp.py` |
| 2026-11-17 | [#62590](https://github.com/vllm-project/vllm/pull/62590) | merged | [ROCm][Perf][Qwen4Exp] Tune sparse GQA prefill profile on gfx942 and gfx950 | `vllm/models/qwen4_exp/amd/ops/qsa.py`, `tests/models/qwen4_exp/test_qsa_amd.py` |
| 2026-11-17 | [#67741](https://github.com/vllm-project/vllm/pull/67741) | merged | [Perf][Qwen4Exp] QSA top-k: default to FlashInfer gvr_2 on SM100 | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` |
| 2026-11-18 | [#68154](https://github.com/vllm-project/vllm/pull/68154) | merged | [Perf][Qwen4Exp] Raster the fused HC up+gate mix tiles N-fastest | `tests/models/qwen4_exp/test_hc_ops.py` |
| 2026-11-19 | [#66791](https://github.com/vllm-project/vllm/pull/66791) | merged | [Perf][Qwen4Exp] Fuse HyperConnection up projection and gate mix on SM90 | `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `tests/models/qwen4_exp/test_hc_ops.py` |
| 2026-11-19 | [#68574](https://github.com/vllm-project/vllm/pull/68574) | merged | [ROCm][Perf][Qwen4Exp] Export PLE short-conv prefill checkpoints on ROCm | `vllm/models/qwen4_exp/amd/ple_layer.py`, `tests/models/qwen4_exp/test_ple.py` |
| 2026-11-20 | [#62589](https://github.com/vllm-project/vllm/pull/62589) | merged | [ROCm][Perf][Qwen4Exp] Tile QSA indexer scoring and skip invisible columns | `vllm/models/qwen4_exp/amd/ops/qsa.py`, `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/qsa_indexer.py` |
| 2026-11-20 | [#68842](https://github.com/vllm-project/vllm/pull/68842) | merged | [Perf][Qwen4Exp] QSA: sm_100 split-K launch configs for small batches | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` |
| 2026-11-20 | [#59442](https://github.com/vllm-project/vllm/pull/59442) | merged | [ROCm][Perf][Qwen4Exp] Dispatch HC combine_and_mix to the AITER FlyDSL two-stage kernel on gfx942 and gfx950 | `tests/models/qwen4_exp/test_hc_ops_amd.py`, `vllm/models/qwen4_exp/amd/hyperconnection.py` |
| 2026-11-23 | [#68684](https://github.com/vllm-project/vllm/pull/68684) | merged | [Qwen4Exp] Share FP8 PLE tables over NVLink and RDMA | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` |
| 2026-11-24 | [#65474](https://github.com/vllm-project/vllm/pull/65474) | merged | [ROCm][Perf][Qwen4Exp] Tune QSA sparse GQA and indexer on gfx942 and gfx950 | `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`, `vllm/models/qwen4_exp/amd/qsa_indexer.py` |
| 2026-11-24 | [#69122](https://github.com/vllm-project/vllm/pull/69122) | merged | [Perf][Qwen4Exp] Small NVIDIA-path wins: HC expand via cat, GDN ba overlap, fused HC mix from M=48 | `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `vllm/models/qwen4_exp/nvidia/model.py` |
| 2026-11-24 | [#69529](https://github.com/vllm-project/vllm/pull/69529) | merged | [Perf][Qwen4Exp] Add SM100 TP=2 and TP=8 skinny GEMM plans | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-11-25 | [#62847](https://github.com/vllm-project/vllm/pull/62847) | merged | [Model] Qwen4Exp: stage CPU-offloaded PLE rows on the host when UVA is unavailable | `vllm/models/qwen4_exp/nvidia/host_staged_embedding.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`, `tests/models/qwen4_exp/test_ple.py` |
| 2026-11-26 | [#69882](https://github.com/vllm-project/vllm/pull/69882) | merged | [Qwen4Exp] Keep QSA cache layouts consistent across prefill and decode | `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-11-26 | [#69735](https://github.com/vllm-project/vllm/pull/69735) | merged | [Perf][Qwen4Exp] Run QSA prefill steps with FlashInfer on Blackwell | `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py`, `tests/models/qwen4_exp/test_qsa_reference.py` |
| 2026-11-27 | [#70214](https://github.com/vllm-project/vllm/pull/70214) | merged | [Model][Qwen4Exp] Apply an online quantization target to the lm_head | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`, `vllm/models/qwen4_exp/nvidia/model.py` |
| 2026-11-27 | [#70187](https://github.com/vllm-project/vllm/pull/70187) | merged | [Perf][Qwen4Exp] Split-K, fused tiny-M slots, PDL, and cvt.rn.bf16x2.e4m3x2 for Blackwell FP8 QSA | `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `tests/models/qwen4_exp/test_qsa_reference.py` |
| 2026-11-27 | [#70160](https://github.com/vllm-project/vllm/pull/70160) | merged | [Perf][Qwen4Exp] Add SM100 tcgen05 fused HC down+inject+SiLU kernel | `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-11-28 | [#70329](https://github.com/vllm-project/vllm/pull/70329) | merged | [Perf][Qwen4Exp] HC up-gate kernel restructure, early PDL trigger, SM100 down from M = 9 | `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py` |
| 2026-11-28 | [#70349](https://github.com/vllm-project/vllm/pull/70349) | merged | [Perf][Qwen4Exp] Use FP8 Q for QSA attention with an FP8 KV cache | `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-12-01 | [#70786](https://github.com/vllm-project/vllm/pull/70786) | merged | [Fast Start] Support DP-shared pinned Qwen4Exp PLE tables in preload daemon | `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/common/ple.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` |
| 2026-12-01 | [#70750](https://github.com/vllm-project/vllm/pull/70750) | merged | [Perf][Qwen4Exp] Fuse small-M HC up-projection and gate mix in CuTe-DSL | `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `tests/models/qwen4_exp/test_hc_ops.py` |
| 2026-12-02 | [#71242](https://github.com/vllm-project/vllm/pull/71242) | merged | [Bugfix][Qwen4Exp] Align QSA raw-key ring capacity to a power of two | `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/common/qsa_indexer.py` |
| 2026-12-03 | [#70114](https://github.com/vllm-project/vllm/pull/70114) | merged | [ROCm][Qwen4Exp] Declare and test UMBP KV offloading support for Qwen3.8-Flash-Next | `vllm/models/qwen4_exp/amd/qsa.py` |
| 2026-12-04 | [#71748](https://github.com/vllm-project/vllm/pull/71748) | merged | [Bugfix][Qwen4Exp] Reject the FP8 QSA indexer cache below SM89 | `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` |
| 2026-12-04 | [#71659](https://github.com/vllm-project/vllm/pull/71659) | merged | [Model] Add Qwen4 MoE | `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-12-04 | [#71783](https://github.com/vllm-project/vllm/pull/71783) | merged | [Perf][Qwen4Exp] Use the small-M HC up/gate/mix kernel on SM120 | `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-12-05 | [#71974](https://github.com/vllm-project/vllm/pull/71974) | merged | [Perf][Qwen4Exp] Add SM121 TP=1 and TP=2 skinny GEMM plans for Qwen4-35B-A3B | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-12-05 | [#71906](https://github.com/vllm-project/vllm/pull/71906) | merged | [Perf][Qwen4Exp] Use the Triton HC up+gate-mix kernel on SM8x from 32 tokens | `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-12-05 | [#72079](https://github.com/vllm-project/vllm/pull/72079) | merged | [Perf][Qwen4Exp] One tile per stream and scalar injection in hc_combine_norm | `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py` |
| 2026-12-05 | [#71866](https://github.com/vllm-project/vllm/pull/71866) | merged | [Qwen4][XPU] Enable Qwen4 MoE | `vllm/models/qwen4_exp/xpu/model.py`, `vllm/models/qwen4_exp/xpu/ops/qsa.py`, `vllm/models/qwen4_exp/xpu/ngram_embedding.py` |
| 2026-12-05 | [#71999](https://github.com/vllm-project/vllm/pull/71999) | merged | [Bugfix][Qwen4Exp] Pass quant_config to the MTP lm_head | `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/mtp.py` |
| 2026-12-06 | [#71869](https://github.com/vllm-project/vllm/pull/71869) | merged | [Perf][Qwen4Exp] Add SM120 low-latency skinny GEMM plans and lm_head padding | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-12-06 | [#72087](https://github.com/vllm-project/vllm/pull/72087) | merged | [Qwen4Exp] Support the NVFP4 KV cache for QSA on SM11x-12x | `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` |
| 2026-12-06 | [#71992](https://github.com/vllm-project/vllm/pull/71992) | merged | [Perf][ROCm][Qwen4Exp][3/N] No Triton JIT during serving for GDN state gather/scatter and QSA index expand | `vllm/models/qwen4_exp/amd/ops/qsa.py` |
| 2026-12-06 | [#71973](https://github.com/vllm-project/vllm/pull/71973) | merged | [Perf][ROCm][Qwen4Exp][2/N] --monokernel: Qwen4-35B-A3B decode and MTP verify steps as persistent FlyDSL launches | `vllm/models/qwen4_exp/amd/specialized_decode/mono/kernel.py`, `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py`, `tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py` |
| 2026-12-06 | [#60650](https://github.com/vllm-project/vllm/pull/60650) | merged | [ROCm][Model] Qwen4Exp: serve the AMD path in fp16 | `vllm/models/qwen4_exp/amd/qsa.py`, `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/qsa_indexer.py` |
| 2026-12-06 | [#71876](https://github.com/vllm-project/vllm/pull/71876) | merged | [Perf][Qwen4Exp] Optimize SM100 decode hc_down_silu PDL prefetch and H=2048 skinny GEMM plans | `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py`, `tests/models/qwen4_exp/test_hc_ops.py` |
| 2026-12-06 | [#72187](https://github.com/vllm-project/vllm/pull/72187) | merged | [Perf][Qwen4Exp] Add SM90 TP=1 skinny GEMM plans for Qwen4-35B-A3B | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-12-08 | [#72080](https://github.com/vllm-project/vllm/pull/72080) | merged | [Perf][Qwen4Exp] Split-K Triton HC down+SiLU for decode batches on SM8x | `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `tests/models/qwen4_exp/test_hc_ops.py` |
| 2026-12-08 | [#72560](https://github.com/vllm-project/vllm/pull/72560) | merged | [Perf][Qwen4Exp] SM120 split-K plans for the fused HC down+SiLU kernel | `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py`, `tests/models/qwen4_exp/test_hc_ops.py` |
| 2026-12-08 | [#71939](https://github.com/vllm-project/vllm/pull/71939) | merged | [XPU][Qwen4] NVFP4 KV cache, BLOCK_N 8 QSA launch config, pinned PLE and bf16 KV fixes, kernel tests | `tests/models/qwen4_exp/test_qsa_xpu.py`, `vllm/models/qwen4_exp/xpu/ops/qsa.py`, `tests/models/qwen4_exp/test_ple_xpu.py` |
| 2026-12-09 | [#72846](https://github.com/vllm-project/vllm/pull/72846) | merged | [Bugfix][Spec Decode][Qwen4Exp] Avoid temporary MTP vocab allocations | `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`, `vllm/models/qwen4_exp/xpu/mtp.py` |
| 2026-12-09 | [#72822](https://github.com/vllm-project/vllm/pull/72822) | merged | [Perf][Qwen4Exp] Enable fused hc_up_gate_mix_small_m on SM80 | `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-12-09 | [#72507](https://github.com/vllm-project/vllm/pull/72507) | merged | [ROCm][CI] Run the Qwen4Exp monokernel tests on a whole MI355 GPU | `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py`, `vllm/models/qwen4_exp/amd/specialized_decode/mono/runner.py`, `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py` |
| 2026-12-10 | [#73162](https://github.com/vllm-project/vllm/pull/73162) | merged | [Qwen4][ROCm] Remove torch.compile | `vllm/models/qwen4_exp/amd/ple_layer.py`, `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/amd/ops/hc.py` |
| 2026-12-10 | [#73057](https://github.com/vllm-project/vllm/pull/73057) | merged | [Perf][Qwen4Exp] Enable CuTe-DSL skinny GEMM on SM80 and add Qwen4-35B-A3B plans | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-12-10 | [#73269](https://github.com/vllm-project/vllm/pull/73269) | merged | [Perf][Qwen4Exp] Add SM89 TP=1 skinny GEMM plans for Qwen4-35B-A3B | `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| 2026-12-10 | [#59848](https://github.com/vllm-project/vllm/pull/59848) | merged | [Bugfix][Qwen4Exp] Pin the offloaded PLE table at its exact size | `vllm/models/qwen4_exp/common/ngram_embedding.py`, `tests/models/qwen4_exp/test_ple.py` |
| 2026-12-10 | [#73348](https://github.com/vllm-project/vllm/pull/73348) | merged | [Perf][Qwen4Exp] Use the Triton HC up+gate-mix kernel on SM120 above 32 tokens | `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-12-11 | [#73459](https://github.com/vllm-project/vllm/pull/73459) | merged | [Model][Hardware] Qwen4Exp: enable the NVFP4 KV cache on SM80/SM86 | `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_reference.py` |
| 2026-12-11 | [#73121](https://github.com/vllm-project/vllm/pull/73121) | merged | [Bugfix][LoRA] Fix lm_head-only LoRA warmup and enable lm_head LoRA on Qwen4Exp | `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/xpu/model.py` |
| 2026-12-13 | [#72527](https://github.com/vllm-project/vllm/pull/72527) | merged | [Bugfix][ROCm][Qwen4Exp] Pin the offloaded PLE table at its exact size on ROCm | `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py` |
| 2026-12-15 | [#72647](https://github.com/vllm-project/vllm/pull/72647) | merged | [Qwen4Exp] cleanup qwen_sparse_attention layer type | `vllm/models/qwen4_exp/xpu/model.py`, `vllm/models/qwen4_exp/xpu/mtp.py` |
| 2026-12-15 | [#74492](https://github.com/vllm-project/vllm/pull/74492) | merged | [Bugfix][Qwen4Exp] Fit the QSA indexer prefill tile to shared memory | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` |
| 2026-12-15 | [#74467](https://github.com/vllm-project/vllm/pull/74467) | merged | [Qwen4] Allow the NVFP4 KV cache for any Qwen4Exp architecture name | `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/xpu/qsa.py` |
| 2026-12-15 | [#74707](https://github.com/vllm-project/vllm/pull/74707) | merged | [HiSparse][Qwen4Exp] Support HiSparse with the NVFP4 QSA KV cache | `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-12-16 | [#74416](https://github.com/vllm-project/vllm/pull/74416) | merged | [Perf][Qwen4Exp] Enable Blackwell FP8 QSA sparse attention and tune Split-K on SM121 | `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py` |
| 2026-12-16 | [#71918](https://github.com/vllm-project/vllm/pull/71918) | merged | [Bugfix][Qwen4Exp][LoRA] Guard fused hc_down_silu path against LoRA-wrapped linear | `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| 2026-12-17 | [#57294](https://github.com/vllm-project/vllm/pull/57294) | merged | [CPU] Add Qwen3.8-Flash-Next CPU backend | `vllm/models/qwen4_exp/cpu/model.py`, `vllm/models/qwen4_exp/cpu/qsa.py`, `vllm/models/qwen4_exp/cpu/ops/ple.py` |
| 2026-12-18 | [#75342](https://github.com/vllm-project/vllm/pull/75342) | merged | [Bugfix][Qwen4Exp] Don't read the QSA ring from the null block | `tests/models/qwen4_exp/test_qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py` |
| 2026-12-18 | [#74647](https://github.com/vllm-project/vllm/pull/74647) | merged | [Model Loader] Skip target-only checkpoint shards for Qwen4Exp MTP | `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`, `vllm/models/qwen4_exp/xpu/mtp.py` |
| 2026-12-18 | [#70126](https://github.com/vllm-project/vllm/pull/70126) | merged | [ROCm][Perf][Qwen4Exp] QSA: FP8 K/V sparse attention launch table for 128-CU gfx950 (MI350P) | `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py` |
| 2026-12-18 | [#72364](https://github.com/vllm-project/vllm/pull/72364) | merged | [Model][SpecDecode] Enable auxiliary hidden states and DSpark/DFlash speculative decoding for Qwen4Exp | `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `tests/models/qwen4_exp/test_config.py` |
| 2026-12-19 | [#73048](https://github.com/vllm-project/vllm/pull/73048) | merged | [ROCm][Perf][Qwen4Exp] QSA sparse attention: stop at the last selected index | `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py` |
| 2026-12-21 | [#74773](https://github.com/vllm-project/vllm/pull/74773) | merged | [Bugfix][Qwen4Exp] Serve split-K QSA partials from pre-reserved WorkspaceManager | `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` |
| 2026-12-21 | [#74770](https://github.com/vllm-project/vllm/pull/74770) | merged | [HiSparse][Qwen4Exp] Give QSA kernels the standard paged inputs under HiSparse | `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py`, `tests/models/qwen4_exp/test_qsa_reference.py` |

## Per-PR Diff Audit Cards

### PR #53896 - [Model] Support Qwen3.8-Flash-Next

- Link: https://github.com/vllm-project/vllm/pull/53896
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/qwen4_exp/README.md`, `tests/evals/qwen4_exp/__init__.py`, `tests/evals/qwen4_exp/configs/Qwen3.8-Flash-Next-FP8.yaml`, `tests/evals/qwen4_exp/configs/models-b200.txt`, `tests/evals/qwen4_exp/configs/models-h200.txt` and 42 files; associated commits `e126687a9a82`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 124 files, +19425/-451, 22004 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ple_layer.py` added +1256/-0 (1256 lines); hunks: -0,0 +1,1256; symbols: Qwen4ExpPLEGroupedNorm, __init__, forward, Qwen4ExpPLEFp8EmbeddingMethod, touching `Qwen4ExpPLEGroupedNorm, __init__, forward`; `vllm/models/qwen4_exp/amd/ple_layer.py` added +1131/-0 (1131 lines); hunks: -0,0 +1,1131; symbols: Qwen4ExpPLEGroupedNorm, __init__, forward, Qwen4ExpNGramEmbedding, touching `Qwen4ExpPLEGroupedNorm, __init__, forward`; `vllm/models/qwen4_exp/amd/ops/qsa.py` added +1128/-0 (1128 lines); hunks: -0,0 +1,1128; symbols: _qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel, touching `_qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel`; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` added +1115/-0 (1115 lines); hunks: -0,0 +1,1115; symbols: _qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel, touching `_qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ple_layer.py` added +1256/-0 (1256 lines); hunks: -0,0 +1,1256; symbols: Qwen4ExpPLEGroupedNorm, __init__, forward, Qwen4ExpPLEFp8EmbeddingMethod
  - `vllm/models/qwen4_exp/amd/ple_layer.py` added +1131/-0 (1131 lines); hunks: -0,0 +1,1131; symbols: Qwen4ExpPLEGroupedNorm, __init__, forward, Qwen4ExpNGramEmbedding
  - `vllm/models/qwen4_exp/amd/ops/qsa.py` added +1128/-0 (1128 lines); hunks: -0,0 +1,1128; symbols: _qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` added +1115/-0 (1115 lines); hunks: -0,0 +1,1115; symbols: _qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel
  - `vllm/models/qwen4_exp/amd/model.py` added +1065/-0 (1065 lines); hunks: -0,0 +1,1065; symbols: without_modelopt_fp4, _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock, __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ple_layer.py
@@ -0,0 +1,1256 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GPU-resident Qwen4Exp position-learning enhancement layers."""
+import math
+from collections.abc import Iterable, Sequence
+import torch
diff -- vllm/models/qwen4_exp/amd/ple_layer.py
@@ -0,0 +1,1131 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GPU-resident Qwen4Exp position-learning enhancement layers."""
+import math
+from collections.abc import Iterable, Sequence
+import torch
diff -- vllm/models/qwen4_exp/amd/ops/qsa.py
@@ -0,0 +1,1128 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ple_layer.py` added +1256/-0; `vllm/models/qwen4_exp/amd/ple_layer.py` added +1131/-0; `vllm/models/qwen4_exp/amd/ops/qsa.py` added +1128/-0; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` added +1115/-0; `vllm/models/qwen4_exp/amd/model.py` added +1065/-0; `vllm/models/qwen4_exp/nvidia/model.py` added +1065/-0
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` added +973/-0
- Risk and verification: The diff ships test coverage in `tests/config/test_config_utils.py`, `tests/config/test_speculative_draft_hf_overrides.py`, `tests/distributed/test_custom_all_reduce.py`, `tests/evals/qwen4_exp/README.md`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54560 - [Kernel][Qwen] Add Hopper LL-GEMM tuning table for Qwen4Exp

- Link: https://github.com/vllm-project/vllm/pull/54560
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `191cecd51e25`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +151/-6, 237 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +82/-4 (86 lines); hunks: -1,6 +1,6; -78,11 +78,88; symbols: _is_sm103, _is_sm90, _gemm_plans, _is_packed_row_major, touching `_is_sm103, _is_sm90, _gemm_plans`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +82/-4 (86 lines); hunks: -1,6 +1,6; -78,11 +78,88; symbols: _is_sm103, _is_sm90, _gemm_plans, _is_packed_row_major
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -1,6 +1,6 @@
-"""Qwen4Exp decode GEMM selection on Blackwell.
+"""Qwen4Exp decode GEMM selection on Hopper and Blackwell.
@@ -78,11 +78,88 @@
+# H200 plans selected by exhaustive CUDA graph replay measurements over
+# M={1, 2, 4, 8, 16}. Only points that beat the standard linear implementation
+# in both hot-cache and L2-flush measurements are retained; other token counts
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +82/-4
- Risk and verification: The diff ships test coverage in `tests/kernels/test_bf16_skinny_gemm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54513 - [Qwen3.8-Flash-Next] Separate prefill and decode paths for QSA indexer

- Link: https://github.com/vllm-project/vllm/pull/54513
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py`, `vllm/models/qwen4_exp/common/qsa_cache.py`, `vllm/models/qwen4_exp/nvidia/indexer_qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py` and 6 files; associated commits `003e34341a82`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +1105/-523, 2064 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` added +617/-0 (617 lines); hunks: -0,0 +1,617; symbols: _qsa_mqa_paged_uniform_kernel, _qsa_mqa_paged_prefill_kernel, _expand_qsa_indices_kernel, _decode_tiles_per_program, touching `_qsa_mqa_paged_uniform_kernel, _qsa_mqa_paged_prefill_kernel, _expand_qsa_indices_kernel`; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +1/-405 (406 lines); hunks: -1,193 +1,13; -588,227 +408,6 @@ def _compress_qsa_groups_kernel(; symbols: _qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel, _compress_qsa_groups_kernel, touching `_qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +252/-83 (335 lines); hunks: -14,6 +14,7; -67,8 +68,13 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, _expand_qsa_indices_reference, _qsa_select_paged_tokens_reference, _qsa_select_paged_reference, touching `test_qsa_mtp_index_share_updates_cache_but_skips_selection, _expand_qsa_indices_reference, _qsa_select_paged_tokens_reference`; `vllm/models/qwen4_exp/common/qsa_cache.py` modified +86/-20 (106 lines); hunks: -11,8 +11,6; -34,7 +32,10; symbols: _build_qsa_metadata_kernel, build_qsa_metadata_triton, touching `_build_qsa_metadata_kernel, build_qsa_metadata_triton`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` added +617/-0 (617 lines); hunks: -0,0 +1,617; symbols: _qsa_mqa_paged_uniform_kernel, _qsa_mqa_paged_prefill_kernel, _expand_qsa_indices_kernel, _decode_tiles_per_program
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +1/-405 (406 lines); hunks: -1,193 +1,13; -588,227 +408,6 @@ def _compress_qsa_groups_kernel(; symbols: _qsa_mqa_paged_kernel, _expand_qsa_indices_kernel, _qsa_sparse_paged_gqa_splitk_kernel, _compress_qsa_groups_kernel
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +252/-83 (335 lines); hunks: -14,6 +14,7; -67,8 +68,13 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, _expand_qsa_indices_reference, _qsa_select_paged_tokens_reference, _qsa_select_paged_reference
  - `vllm/models/qwen4_exp/common/qsa_cache.py` modified +86/-20 (106 lines); hunks: -11,8 +11,6; -34,7 +32,10; symbols: _build_qsa_metadata_kernel, build_qsa_metadata_triton
  - `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +79/-15 (94 lines); hunks: -2,8 +2,6; -185,6 +183,22 @@ def _metadata(; symbols: _metadata, forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
@@ -0,0 +1,617 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Triton kernels for Qwen4Exp QSA index selection."""
+import torch
+import vllm.envs as envs
+from vllm.model_executor.warmup.jit_warmup_triton_helper import (
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -1,193 +1,13 @@
-"""Triton kernels for the Qwen4Exp weight-free QSA path."""
+"""Triton kernels for Qwen4Exp QSA sparse attention and cache updates."""
-import math
-from vllm.platforms import current_platform
-_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
-_TOPK_WORKSPACE_BYTES = 1024 * 1024
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -14,6 +14,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` added +617/-0; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +1/-405; `vllm/models/qwen4_exp/common/qsa_cache.py` modified +86/-20; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +79/-15; `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` added +66/-0
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +252/-83
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54517 - [Qwen3.8-Flash-Next] Fuse Qwen4Exp PLE kernels

- Link: https://github.com/vllm-project/vllm/pull/54517
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`, `vllm/models/qwen4_exp/nvidia/ops/ple.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py`; associated commits `f870b9297685`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1836/-594, 2752 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +983/-65 (1048 lines); hunks: -1,7 +1,9; -17,13 +19,16; symbols: _make_ngram_embedding_for_load_test, test_ple_fp8_embedding_respects_checkpoint_shard_exclusions, test_ple_ngram_ids_custom_op_uses_current_request_layout, RuntimeNGramEmbedding, touching `_make_ngram_embedding_for_load_test, test_ple_fp8_embedding_respects_checkpoint_shard_exclusions, test_ple_ngram_ids_custom_op_uses_current_request_layout`; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +173/-516 (689 lines); hunks: -2,7 +2,6; -11,7 +10,7; symbols: Qwen4ExpPLEGroupedNorm, __init__, _shift_precompute, compute_ngram_ids, touching `Qwen4ExpPLEGroupedNorm, __init__, _shift_precompute`; `vllm/models/qwen4_exp/nvidia/ops/ple.py` added +669/-0 (669 lines); hunks: -0,0 +1,669; symbols: _ple_ngram_ids_kernel, _ple_ngram_ids, ple_ngram_ids, _ple_gate_kernel, touching `_ple_ngram_ids_kernel, _ple_ngram_ids, ple_ngram_ids`; `vllm/models/qwen4_exp/nvidia/model.py` modified +9/-5 (14 lines); hunks: -141,9 +141,9 @@ def _remap_qsa_cache_scale_name(; -153,6 +153,8 @@ def _remap_qsa_cache_scale_name(; symbols: _remap_qsa_cache_scale_name, update_physical_experts_metadata, Qwen4ExpModel, __init__, touching `_remap_qsa_cache_scale_name, update_physical_experts_metadata, Qwen4ExpModel`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +983/-65 (1048 lines); hunks: -1,7 +1,9; -17,13 +19,16; symbols: _make_ngram_embedding_for_load_test, test_ple_fp8_embedding_respects_checkpoint_shard_exclusions, test_ple_ngram_ids_custom_op_uses_current_request_layout, RuntimeNGramEmbedding
  - `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +173/-516 (689 lines); hunks: -2,7 +2,6; -11,7 +10,7; symbols: Qwen4ExpPLEGroupedNorm, __init__, _shift_precompute, compute_ngram_ids
  - `vllm/models/qwen4_exp/nvidia/ops/ple.py` added +669/-0 (669 lines); hunks: -0,0 +1,669; symbols: _ple_ngram_ids_kernel, _ple_ngram_ids, ple_ngram_ids, _ple_gate_kernel
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +9/-5 (14 lines); hunks: -141,9 +141,9 @@ def _remap_qsa_cache_scale_name(; -153,6 +153,8 @@ def _remap_qsa_cache_scale_name(; symbols: _remap_qsa_cache_scale_name, update_physical_experts_metadata, Qwen4ExpModel, __init__
  - `vllm/models/qwen4_exp/nvidia/mtp.py` modified +2/-2 (4 lines); hunks: -52,7 +52,7; -157,7 +157,7 @@ def _make_draft_vllm_config(; symbols: _make_draft_vllm_config, Qwen4ExpMultiTokenPredictor, __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -1,7 +1,9 @@
+from dataclasses import dataclass
+from itertools import accumulate
@@ -17,13 +19,16 @@
-from vllm.models.qwen4_exp.nvidia import ple_layer as ple_layer_module
+from vllm.v1.attention.backends.short_conv_attn import (
+    PleShortConvAttentionMetadata,
diff -- vllm/models/qwen4_exp/nvidia/ple_layer.py
@@ -2,7 +2,6 @@
-import math
@@ -11,7 +10,7 @@
-from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.linear import MergedColumnParallelLinear
@@ -42,9 +41,9 @@
-from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
diff -- vllm/models/qwen4_exp/nvidia/ops/ple.py
@@ -0,0 +1,669 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +983/-65
  - runtime: `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +173/-516; `vllm/models/qwen4_exp/nvidia/ops/ple.py` added +669/-0; `vllm/models/qwen4_exp/nvidia/model.py` modified +9/-5; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +2/-2
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54722 - [Qwen4] validate FP8 PLE weight scale after loading

- Link: https://github.com/vllm-project/vllm/pull/54722
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py`; associated commits `1e300895acec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +26/-5, 84 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +19/-4 (23 lines); hunks: -72,7 +72,7 @@ def _make_fp8_ngram_embedding_for_load_test() -> Qwen4ExpNGram...; -156,11 +156,17 @@ def test_ngram_embedding_loads_fp8_shards_and_global_scale...; symbols: _make_fp8_ngram_embedding_for_load_test, test_ngram_embedding_loads_fp8_shards_and_global_scale, _make_fp8_embedding_layer, test_ple_fp8_embedding_dequantizes_in_ple_layer, touching `_make_fp8_ngram_embedding_for_load_test, test_ngram_embedding_loads_fp8_shards_and_global_scale, _make_fp8_embedding_layer`; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +7/-1 (8 lines); hunks: -106,10 +106,16 @@ def create_weights(; symbols: create_weights, process_weights_after_loading, apply, touching `create_weights, process_weights_after_loading, apply`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +19/-4 (23 lines); hunks: -72,7 +72,7 @@ def _make_fp8_ngram_embedding_for_load_test() -> Qwen4ExpNGram...; -156,11 +156,17 @@ def test_ngram_embedding_loads_fp8_shards_and_global_scale...; symbols: _make_fp8_ngram_embedding_for_load_test, test_ngram_embedding_loads_fp8_shards_and_global_scale, _make_fp8_embedding_layer, test_ple_fp8_embedding_dequantizes_in_ple_layer
  - `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +7/-1 (8 lines); hunks: -106,10 +106,16 @@ def create_weights(; symbols: create_weights, process_weights_after_loading, apply
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -72,7 +72,7 @@ def _make_fp8_ngram_embedding_for_load_test() -> Qwen4ExpNGramEmbedding:
-        nn.Parameter(torch.zeros(1, dtype=torch.bfloat16), requires_grad=False),
+        nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False),
@@ -156,11 +156,17 @@ def test_ngram_embedding_loads_fp8_shards_and_global_scale() -> None:
-    assert torch.equal(module.ngram_embedding.weight_scale, weight_scale)
+    assert module.ngram_embedding.weight_scale.dtype == torch.float32
+    torch.testing.assert_close(
diff -- vllm/models/qwen4_exp/nvidia/ple_layer.py
@@ -106,10 +106,16 @@ def create_weights(
-            scale_dtype=torch.bfloat16,
+            scale_dtype=torch.float32,
+    def process_weights_after_loading(self, layer: nn.Module) -> None:
+        """Reject FP8 PLE checkpoints without a global scale."""
+        sentinel = torch.finfo(torch.float32).min
+        if torch.any(layer.weight_scale == sentinel):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +19/-4
  - runtime: `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +7/-1
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54687 - [Kernel] Reuse Qwen4Exp HC combine-norm for MTP input

- Link: https://github.com/vllm-project/vllm/pull/54687
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `fd4a1512628a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +93/-40, 326 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +45/-28 (73 lines); hunks: -215,14 +215,17 @@ def _hc_combine_kernel(; -232,17 +235,20 @@ def _hc_combine_kernel(; symbols: _hc_combine_kernel, _hc_combine, _hc_combine_norm_kernel, touching `_hc_combine_kernel, _hc_combine, _hc_combine_norm_kernel`; `tests/models/qwen4_exp/test_hc_ops.py` modified +33/-0 (33 lines); hunks: -68,6 +68,18 @@ def test_hc_combine() -> None:; -92,3 +104,24 @@ def test_hc_combine_norm() -> None:; symbols: test_hc_combine, test_hc_combine_unit_injection, test_hc_combine_norm, test_hc_combine_norm_unit_injection, touching `test_hc_combine, test_hc_combine_unit_injection, test_hc_combine_norm`; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +8/-6 (14 lines); hunks: -52,9 +52,10 @@ class GatedResidual(nn.Module):; -153,13 +154,14 @@ def combine_and_mix(; symbols: GatedResidual, combine_and_mix, combine, touching `GatedResidual, combine_and_mix, combine`; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +3/-4 (7 lines); hunks: -280,6 +280,7 @@ def forward(; -300,10 +301,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +45/-28 (73 lines); hunks: -215,14 +215,17 @@ def _hc_combine_kernel(; -232,17 +235,20 @@ def _hc_combine_kernel(; symbols: _hc_combine_kernel, _hc_combine, _hc_combine_norm_kernel
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +33/-0 (33 lines); hunks: -68,6 +68,18 @@ def test_hc_combine() -> None:; -92,3 +104,24 @@ def test_hc_combine_norm() -> None:; symbols: test_hc_combine, test_hc_combine_unit_injection, test_hc_combine_norm, test_hc_combine_norm_unit_injection
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +8/-6 (14 lines); hunks: -52,9 +52,10 @@ class GatedResidual(nn.Module):; -153,13 +154,14 @@ def combine_and_mix(; symbols: GatedResidual, combine_and_mix, combine
  - `vllm/models/qwen4_exp/nvidia/mtp.py` modified +3/-4 (7 lines); hunks: -280,6 +280,7 @@ def forward(; -300,10 +301,8 @@ def forward(; symbols: forward
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +4/-2 (6 lines); hunks: -284,11 +284,13 @@ def forward(; -304,7 +306,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -215,14 +215,17 @@ def _hc_combine_kernel(
-    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
+    if inj_ptr is not None:
+        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
-    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
-    out = res.to(tl.float32) + block.to(tl.float32)[None, :] * inj[:, None]
+    if inj_ptr is not None:
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -68,6 +68,18 @@ def test_hc_combine() -> None:
+def test_hc_combine_unit_injection() -> None:
+    torch.manual_seed(0)
+    block_output = torch.randn(2, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
+    residual = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
+    actual = hc_combine(residual, block_output, None, HC)
+    expected = residual.unflatten(-1, (HC, HIDDEN_SIZE))
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -52,9 +52,10 @@ class GatedResidual(nn.Module):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +45/-28; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +8/-6; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +3/-4; `vllm/models/qwen4_exp/nvidia/model.py` modified +4/-2
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +33/-0
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54873 - [Qwen3.8-Flash-Next] Improve QSA sparse GQA for prefill and short-ctx decode

- Link: https://github.com/vllm-project/vllm/pull/54873
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py`, `vllm/models/qwen4_exp/nvidia/indexer_qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` and 6 files; associated commits `31a8a2666227`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +366/-107, 826 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +202/-44 (246 lines); hunks: -6,10 +6,14; -52,6 +56,12 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel, touching `_qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +65/-26 (91 lines); hunks: -754,7 +754,10 @@ def test_qsa_block_expansion_correctness() -> None:; -771,30 +774,47 @@ def test_qsa_block_expansion_correctness() -> None:; symbols: test_qsa_block_expansion_correctness, test_qsa_sparse_paged_attention_correctness, touching `test_qsa_block_expansion_correctness, test_qsa_sparse_paged_attention_correctness`; `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +47/-24 (71 lines); hunks: -5,6 +5,8; -15,37 +17,41; symbols: qwen4_exp_qsa_triton_warmup, block_table_for, touching `qwen4_exp_qsa_triton_warmup, block_table_for`; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +24/-4 (28 lines); hunks: -167,8 +167,19 @@ def __init__(; -211,19 +222,28 @@ def forward(; symbols: __init__, output_width, packed_output_width, _metadata, touching `__init__, output_width, packed_output_width`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +202/-44 (246 lines); hunks: -6,10 +6,14; -52,6 +56,12 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +65/-26 (91 lines); hunks: -754,7 +754,10 @@ def test_qsa_block_expansion_correctness() -> None:; -771,30 +774,47 @@ def test_qsa_block_expansion_correctness() -> None:; symbols: test_qsa_block_expansion_correctness, test_qsa_sparse_paged_attention_correctness
  - `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +47/-24 (71 lines); hunks: -5,6 +5,8; -15,37 +17,41; symbols: qwen4_exp_qsa_triton_warmup, block_table_for
  - `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +24/-4 (28 lines); hunks: -167,8 +167,19 @@ def __init__(; -211,19 +222,28 @@ def forward(; symbols: __init__, output_width, packed_output_width, _metadata
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +15/-8 (23 lines); hunks: -30,7 +30,6; -124,6 +123,7 @@ def forward_qsa(; symbols: forward_qsa, __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -6,10 +6,14 @@
+from vllm.model_executor.warmup.jit_warmup_triton_helper import (
+    TritonWarmupTensor,
+    triton_scalar_specialization_rep,
+)
-@triton.jit
+@triton.jit(do_not_specialize=["num_rows", "num_requests"])
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -754,7 +754,10 @@ def test_qsa_block_expansion_correctness() -> None:
-    actual = torch.empty((2, 11), device="cuda", dtype=torch.int32)
+    # Packed layout: one trailing column per row holds the valid-entry count
+    # (never a token index). Row 0: 1 visible block + 2 tail; row 1: 2 blocks
+    # + 3 tail.
+    actual = torch.empty((2, 12), device="cuda", dtype=torch.int32)
@@ -771,30 +774,47 @@ def test_qsa_block_expansion_correctness() -> None:
diff -- vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py
@@ -5,6 +5,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +202/-44; `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +47/-24; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +24/-4; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +15/-8; `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +13/-1
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +65/-26
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54915 - [Qwen3.8-Flash-Next] Compact indexer logits workspace to improve prefill efficiency

- Link: https://github.com/vllm-project/vllm/pull/54915
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/common/qsa_cache.py`, `vllm/models/qwen4_exp/nvidia/indexer_qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`; associated commits `a5c9179e731e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +46/-16, 239 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +23/-13 (36 lines); hunks: -97,7 +97,7 @@ def _qsa_mqa_paged_uniform_kernel(; -123,16 +123,16 @@ def _qsa_mqa_paged_prefill_kernel(; symbols: _qsa_mqa_paged_uniform_kernel, _qsa_mqa_paged_prefill_kernel, touching `_qsa_mqa_paged_uniform_kernel, _qsa_mqa_paged_prefill_kernel`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +20/-3 (23 lines); hunks: -244,6 +244,7 @@ def test_qsa_side_metadata_marks_cudagraph_padding_inert() -...; -297,6 +298,7 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_reques...; symbols: test_qsa_side_metadata_marks_cudagraph_padding_inert, test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix, test_qsa_compressed_metadata_keeps_dummy_slots_inert, test_qsa_decode_selection_correctness, touching `test_qsa_side_metadata_marks_cudagraph_padding_inert, test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix, test_qsa_compressed_metadata_keeps_dummy_slots_inert`; `vllm/models/qwen4_exp/common/qsa_cache.py` modified +2/-0 (2 lines); hunks: -591,6 +591,7 @@ class QSAForwardMetadata(AttentionMetadata):; -717,6 +718,7 @@ def build(; symbols: QSAForwardMetadata, build, touching `QSAForwardMetadata, build`; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +1/-0 (1 lines); hunks: -405,6 +405,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +23/-13 (36 lines); hunks: -97,7 +97,7 @@ def _qsa_mqa_paged_uniform_kernel(; -123,16 +123,16 @@ def _qsa_mqa_paged_prefill_kernel(; symbols: _qsa_mqa_paged_uniform_kernel, _qsa_mqa_paged_prefill_kernel
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +20/-3 (23 lines); hunks: -244,6 +244,7 @@ def test_qsa_side_metadata_marks_cudagraph_padding_inert() -...; -297,6 +298,7 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_reques...; symbols: test_qsa_side_metadata_marks_cudagraph_padding_inert, test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix, test_qsa_compressed_metadata_keeps_dummy_slots_inert, test_qsa_decode_selection_correctness
  - `vllm/models/qwen4_exp/common/qsa_cache.py` modified +2/-0 (2 lines); hunks: -591,6 +591,7 @@ class QSAForwardMetadata(AttentionMetadata):; -717,6 +718,7 @@ def build(; symbols: QSAForwardMetadata, build
  - `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +1/-0 (1 lines); hunks: -405,6 +405,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
@@ -97,7 +97,7 @@ def _qsa_mqa_paged_uniform_kernel(
-        score = tl.sum(scores, axis=2) / HEAD_DIM**0.5
+        score = tl.sum(scores, axis=2)
@@ -123,16 +123,16 @@ def _qsa_mqa_paged_prefill_kernel(
+    page_table_width,
-    PAGE_TABLE_WIDTH: tl.constexpr,
-    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -244,6 +244,7 @@ def test_qsa_side_metadata_marks_cudagraph_padding_inert() -> None:
+        max_seq_len=68,
@@ -297,6 +298,7 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix() -> None:
+        max_seq_len=11,
@@ -428,6 +430,7 @@ def test_qsa_compressed_metadata_keeps_dummy_slots_inert() -> None:
+        max_seq_len=12,
@@ -673,13 +676,24 @@ def test_qsa_decode_selection_correctness(
diff -- vllm/models/qwen4_exp/common/qsa_cache.py
@@ -591,6 +591,7 @@ class QSAForwardMetadata(AttentionMetadata):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +23/-13; `vllm/models/qwen4_exp/common/qsa_cache.py` modified +2/-0; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +1/-0
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +20/-3
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55375 - [Bugfix][Qwen4Exp] fix state index strides in fused PLE conv

- Link: https://github.com/vllm-project/vllm/pull/55375
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ops/ple.py`; associated commits `28e605fb3300`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +31/-3, 113 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +23/-1 (24 lines); hunks: -1077,6 +1077,8 @@ class _ConvBatchCase:; -1123,9 +1125,18 @@ def _make_conv_metadata(; symbols: _ConvBatchCase, _make_conv_metadata, test_fused_conv_correctness, touching `_ConvBatchCase, _make_conv_metadata, test_fused_conv_correctness`; `vllm/models/qwen4_exp/nvidia/ops/ple.py` modified +8/-2 (10 lines); hunks: -330,6 +330,7 @@ def _ple_conv_kernel(; -386,7 +387,7 @@ def _ple_conv_kernel(; symbols: _ple_conv_kernel, _ple_conv_writeback_kernel, ple_conv, touching `_ple_conv_kernel, _ple_conv_writeback_kernel, ple_conv`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +23/-1 (24 lines); hunks: -1077,6 +1077,8 @@ class _ConvBatchCase:; -1123,9 +1125,18 @@ def _make_conv_metadata(; symbols: _ConvBatchCase, _make_conv_metadata, test_fused_conv_correctness
  - `vllm/models/qwen4_exp/nvidia/ops/ple.py` modified +8/-2 (10 lines); hunks: -330,6 +330,7 @@ def _ple_conv_kernel(; -386,7 +387,7 @@ def _ple_conv_kernel(; symbols: _ple_conv_kernel, _ple_conv_writeback_kernel, ple_conv
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -1077,6 +1077,8 @@ class _ConvBatchCase:
+    state_index_stride: int = 1
+    include_null_state: bool = True
@@ -1123,9 +1125,18 @@ def _make_conv_metadata(
+    if case.state_index_stride > 1:
+        strided_indices = torch.full(
+            (non_spec_state_indices.numel(), case.state_index_stride),
diff -- vllm/models/qwen4_exp/nvidia/ops/ple.py
@@ -330,6 +330,7 @@ def _ple_conv_kernel(
+    state_idx_stride,
@@ -386,7 +387,7 @@ def _ple_conv_kernel(
-    sid = tl.load(state_idx_ptr + r).to(tl.int64)
+    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
@@ -484,6 +485,7 @@ def _ple_conv_writeback_kernel(
+    state_idx_stride,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +23/-1
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/ple.py` modified +8/-2
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54890 - [Qwen3.8-Flash-Next] Support FP8 indexer cache for QSA

- Link: https://github.com/vllm-project/vllm/pull/54890
- Status/date: merged / 2026-09-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/common/qsa_cache.py`, `vllm/models/qwen4_exp/nvidia/indexer_qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`; associated commits `94e26dd3dd7d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +142/-24, 369 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_reference.py` modified +61/-6 (67 lines); hunks: -48,6 +48,7 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; -484,6 +485,7 @@ def test_qsa_unfused_cache_update_ignores_padded_qk() -> None:; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_unfused_cache_update_ignores_padded_qk, make_buffers, test_qsa_decode_selection_correctness, touching `test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_unfused_cache_update_ignores_padded_qk, make_buffers`; `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +17/-6 (23 lines); hunks: -200,6 +200,9 @@ def _qsa_mqa_paged_prefill_kernel(; -337,7 +340,7 @@ def warmup_qsa_mqa_paged_decode(; symbols: _qsa_mqa_paged_prefill_kernel, warmup_qsa_mqa_paged_decode, _prefill_logits, touching `_qsa_mqa_paged_prefill_kernel, warmup_qsa_mqa_paged_decode, _prefill_logits`; `vllm/models/qwen4_exp/common/qsa_cache.py` modified +15/-5 (20 lines); hunks: -725,10 +725,16 @@ def build(; -790,8 +796,12 @@ def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:; symbols: build, QSAStateBackend, get_name, bind_kv_cache, touching `build, QSAStateBackend, get_name`; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +18/-1 (19 lines); hunks: -147,6 +147,21 @@ def __init__(; -158,7 +173,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +61/-6 (67 lines); hunks: -48,6 +48,7 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; -484,6 +485,7 @@ def test_qsa_unfused_cache_update_ignores_padded_qk() -> None:; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_unfused_cache_update_ignores_padded_qk, make_buffers, test_qsa_decode_selection_correctness
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +17/-6 (23 lines); hunks: -200,6 +200,9 @@ def _qsa_mqa_paged_prefill_kernel(; -337,7 +340,7 @@ def warmup_qsa_mqa_paged_decode(; symbols: _qsa_mqa_paged_prefill_kernel, warmup_qsa_mqa_paged_decode, _prefill_logits
  - `vllm/models/qwen4_exp/common/qsa_cache.py` modified +15/-5 (20 lines); hunks: -725,10 +725,16 @@ def build(; -790,8 +796,12 @@ def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:; symbols: build, QSAStateBackend, get_name, bind_kv_cache
  - `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +18/-1 (19 lines); hunks: -147,6 +147,21 @@ def __init__(; -158,7 +173,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -48,6 +48,7 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(
+        indexer_dtype=torch.bfloat16,
@@ -484,6 +485,7 @@ def test_qsa_unfused_cache_update_ignores_padded_qk() -> None:
+        indexer_dtype=torch.bfloat16,
@@ -666,13 +668,16 @@ def make_buffers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tens
+@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
-    decode_query_len: int, num_requests: int
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
@@ -200,6 +200,9 @@ def _qsa_mqa_paged_prefill_kernel(
+        # With an fp8 cache, SM90 lowers this dot to reduced-precision wgmma
+        # accumulation; SM100 tcgen05 accumulates in fp32. The SM90 error
+        # (~1e-4 relative) is far below the e4m3 quantization noise floor.
@@ -337,7 +340,7 @@ def warmup_qsa_mqa_paged_decode(
-            torch.bfloat16,
+            k_cache.dtype,
diff -- vllm/models/qwen4_exp/common/qsa_cache.py
@@ -725,10 +725,16 @@ def build(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +61/-6
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +17/-6; `vllm/models/qwen4_exp/common/qsa_cache.py` modified +15/-5; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +18/-1
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_qsa_pre_indexer.py`, `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55272 - [Qwen3.8-Flash-Next] Remove torch.compile for NVIDIA implementation

- Link: https://github.com/vllm-project/vllm/pull/55272
- Status/date: merged / 2026-09-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/indexer_qsa.py`, `vllm/models/qwen4_exp/nvidia/model.py` and 9 files; associated commits `d9105ea8001e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +165/-185, 669 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/qsa.py` modified +14/-60 (74 lines); hunks: -9,6 +9,7; -27,10 +28,6; symbols: get_kv_cache_spec, _run_qsa, forward, qwen4_exp_qsa_with_output, touching `get_kv_cache_spec, _run_qsa, forward`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +66/-2 (68 lines); hunks: -45,7 +45,6 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; -80,7 +79,7 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_compressed_metadata_keeps_dummy_slots_inert, test_qsa_unfused_cache_update_ignores_padded_qk, touching `test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_compressed_metadata_keeps_dummy_slots_inert, test_qsa_unfused_cache_update_ignores_padded_qk`; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +5/-61 (66 lines); hunks: -8,6 +8,7; -38,7 +39,6; symbols: __init__, forward, load_weights, _short_conv_dilated_dispatch, touching `__init__, forward, load_weights`; `tests/models/qwen4_exp/test_config.py` modified +37/-14 (51 lines); hunks: -147,9 +147,9 @@ def test_qwen4_exp_model_state_prepares_ngram_context() -> N...; -167,34 +167,57 @@ def test_qwen4_exp_model_state_prepares_ngram_context() ->...; symbols: test_qwen4_exp_model_state_prepares_ngram_context, test_qwen4_exp_model_state_prepares_stable_dummy_ngram_inputs, touching `test_qwen4_exp_model_state_prepares_ngram_context, test_qwen4_exp_model_state_prepares_stable_dummy_ngram_inputs`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +14/-60 (74 lines); hunks: -9,6 +9,7; -27,10 +28,6; symbols: get_kv_cache_spec, _run_qsa, forward, qwen4_exp_qsa_with_output
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +66/-2 (68 lines); hunks: -45,7 +45,6 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; -80,7 +79,7 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_compressed_metadata_keeps_dummy_slots_inert, test_qsa_unfused_cache_update_ignores_padded_qk
  - `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +5/-61 (66 lines); hunks: -8,6 +8,7; -38,7 +39,6; symbols: __init__, forward, load_weights, _short_conv_dilated_dispatch
  - `tests/models/qwen4_exp/test_config.py` modified +37/-14 (51 lines); hunks: -147,9 +147,9 @@ def test_qwen4_exp_model_state_prepares_ngram_context() -> N...; -167,34 +167,57 @@ def test_qwen4_exp_model_state_prepares_ngram_context() ->...; symbols: test_qwen4_exp_model_state_prepares_ngram_context, test_qwen4_exp_model_state_prepares_stable_dummy_ngram_inputs
  - `vllm/models/qwen4_exp/nvidia/mtp.py` modified +0/-19 (19 lines); hunks: -19,7 +19,6; -147,15 +146,6 @@ def _make_draft_vllm_config(; symbols: _make_draft_vllm_config, Qwen4ExpMultiTokenPredictor, load_weights, Qwen4ExpMTP
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -9,6 +9,7 @@
+from vllm.compilation.breakable_cudagraph import eager_break_during_capture
@@ -27,10 +28,6 @@
-    LayerNameType,
-    _encode_layer_name,
-    _resolve_layer_name,
-    direct_register_custom_op,
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -45,7 +45,6 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(
-        index_qk_proj=lambda hidden: (torch.zeros(2, 2), None),
@@ -80,7 +79,7 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(
-        torch.zeros(2, 4),
+        torch.zeros(2, 2),
@@ -446,6 +445,71 @@ def test_qsa_compressed_metadata_keeps_dummy_slots_inert() -> None:
+@requires_qsa_kernels
diff -- vllm/models/qwen4_exp/nvidia/ple_layer.py
@@ -8,6 +8,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/qsa.py` modified +14/-60; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +5/-61; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +0/-19; `vllm/models/qwen4_exp/nvidia/model_state.py` modified +11/-7; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +6/-8
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +66/-2; `tests/models/qwen4_exp/test_config.py` modified +37/-14; `tests/models/qwen4_exp/test_ple.py` modified +12/-0
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `tests/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54371 - [Qwen4Exp] Support UVA PLE-offload and Engram tensor parallelism

- Link: https://github.com/vllm-project/vllm/pull/54371
- Status/date: merged / 2026-09-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py`; associated commits `3116c5d06bfe`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +1712/-495, 2601 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` added +939/-0 (939 lines); hunks: -0,0 +1,939; symbols: Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight, dequantize, touching `Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight`; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +30/-467 (497 lines); hunks: -2,10 +2,9; -18,24 +17,6; symbols: Qwen4ExpPLEGroupedNorm, forward, Qwen4ExpPLEFp8EmbeddingMethod, create_weights, touching `Qwen4ExpPLEGroupedNorm, forward, Qwen4ExpPLEFp8EmbeddingMethod`; `tests/models/qwen4_exp/test_ple.py` modified +327/-21 (348 lines); hunks: -13,27 +13,50; -171,11 +194,57 @@ def test_ngram_embedding_loads_fp8_shards_and_global_scale...; symbols: _mock_etp_group, _make_ngram_embedding_for_load_test, test_ngram_embedding_loads_fp8_shards_and_global_scale, test_etp_lookup_gathers_and_returns_dp_local_rows, touching `_mock_etp_group, _make_ngram_embedding_for_load_test, test_ngram_embedding_loads_fp8_shards_and_global_scale`; `vllm/models/qwen4_exp/nvidia/model.py` modified +37/-0 (37 lines); hunks: -461,6 +461,27 @@ def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:; -487,10 +508,26 @@ def forward(; symbols: get_layer, embed_input_ids, _start_layer_ple_prefetch, forward, touching `get_layer, embed_input_ids, _start_layer_ple_prefetch`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` added +939/-0 (939 lines); hunks: -0,0 +1,939; symbols: Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight, dequantize
  - `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +30/-467 (497 lines); hunks: -2,10 +2,9; -18,24 +17,6; symbols: Qwen4ExpPLEGroupedNorm, forward, Qwen4ExpPLEFp8EmbeddingMethod, create_weights
  - `tests/models/qwen4_exp/test_ple.py` modified +327/-21 (348 lines); hunks: -13,27 +13,50; -171,11 +194,57 @@ def test_ngram_embedding_loads_fp8_shards_and_global_scale...; symbols: _mock_etp_group, _make_ngram_embedding_for_load_test, test_ngram_embedding_loads_fp8_shards_and_global_scale, test_etp_lookup_gathers_and_returns_dp_local_rows
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +37/-0 (37 lines); hunks: -461,6 +461,27 @@ def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:; -487,10 +508,26 @@ def forward(; symbols: get_layer, embed_input_ids, _start_layer_ple_prefetch, forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -0,0 +1,939 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Qwen4Exp n-gram embeddings with device and pinned-host storage."""
+from abc import ABC, abstractmethod
+from collections.abc import Iterable
+from typing import ClassVar
diff -- vllm/models/qwen4_exp/nvidia/ple_layer.py
@@ -2,10 +2,9 @@
-from collections.abc import Iterable, Sequence
+from collections.abc import Sequence
-import torch.nn.functional as F
@@ -18,24 +17,6 @@
-from vllm.model_executor.layers.quantization.base_config import (
-    QuantizationConfig,
diff -- tests/models/qwen4_exp/test_ple.py
@@ -13,27 +13,50 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` added +939/-0; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +30/-467; `vllm/models/qwen4_exp/nvidia/model.py` modified +37/-0
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +327/-21
- Risk and verification: The diff ships test coverage in `tests/engine/test_arg_utils.py`, `tests/models/qwen4_exp/test_ple.py`, `tests/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55309 - [Qwen3.8-Flash-Next] Fuse PLE residual and QSA output gate

- Link: https://github.com/vllm-project/vllm/pull/55309
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/ops/ple.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py` and 7 files; associated commits `3f55ad2f073a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +111/-12, 448 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +48/-0 (48 lines); hunks: -24,6 +24,7 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; -36,6 +37,8 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel, touching `_qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel`; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +26/-4 (30 lines); hunks: -195,6 +195,7 @@ def _short_conv_dilated_dispatch(; -209,6 +210,7 @@ def _short_conv_dilated_dispatch(; symbols: _short_conv_dilated_dispatch, touching `_short_conv_dilated_dispatch`; `vllm/models/qwen4_exp/nvidia/ops/ple.py` modified +15/-2 (17 lines); hunks: -322,6 +322,7 @@ def _ple_conv_kernel(; -442,11 +443,21 @@ def _ple_conv_kernel(; symbols: _ple_conv_kernel, ple_conv, touching `_ple_conv_kernel, ple_conv`; `tests/models/qwen4_exp/test_ple.py` modified +12/-3 (15 lines); hunks: -1610,13 +1610,20 @@ def test_fused_conv_correctness(; -1630,15 +1637,17 @@ def test_fused_conv_correctness(; symbols: test_fused_conv_correctness, touching `test_fused_conv_correctness`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +48/-0 (48 lines); hunks: -24,6 +24,7 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; -36,6 +37,8 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel
  - `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +26/-4 (30 lines); hunks: -195,6 +195,7 @@ def _short_conv_dilated_dispatch(; -209,6 +210,7 @@ def _short_conv_dilated_dispatch(; symbols: _short_conv_dilated_dispatch
  - `vllm/models/qwen4_exp/nvidia/ops/ple.py` modified +15/-2 (17 lines); hunks: -322,6 +322,7 @@ def _ple_conv_kernel(; -442,11 +443,21 @@ def _ple_conv_kernel(; symbols: _ple_conv_kernel, ple_conv
  - `tests/models/qwen4_exp/test_ple.py` modified +12/-3 (15 lines); hunks: -1610,13 +1610,20 @@ def test_fused_conv_correctness(; -1630,15 +1637,17 @@ def test_fused_conv_correctness(; symbols: test_fused_conv_correctness
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +6/-2 (8 lines); hunks: -121,6 +121,7 @@ def forward_qsa(; -157,6 +158,7 @@ def forward_qsa(; symbols: forward_qsa, _run_qsa, forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -24,6 +24,7 @@ def _qsa_sparse_paged_gqa_splitk_kernel(
+    output_gate_ptr,
@@ -36,6 +37,8 @@ def _qsa_sparse_paged_gqa_splitk_kernel(
+    stride_output_gate_row,
+    stride_output_gate_head,
@@ -151,6 +154,18 @@ def _qsa_sparse_paged_gqa_splitk_kernel(
+        # Preserve the unfused path's BF16 attention-output rounding before
diff -- vllm/models/qwen4_exp/nvidia/ple_layer.py
@@ -195,6 +195,7 @@ def _short_conv_dilated_dispatch(
+        outer_residual: torch.Tensor,
@@ -209,6 +210,7 @@ def _short_conv_dilated_dispatch(
+        outer_residual = outer_residual[: metadata.num_actual_tokens]
@@ -235,6 +237,7 @@ def _short_conv_dilated_dispatch(
+                outer_residual=outer_residual,
@@ -259,11 +262,17 @@ def _short_conv_dilated_dispatch(
diff -- vllm/models/qwen4_exp/nvidia/ops/ple.py
@@ -322,6 +322,7 @@ def _ple_conv_kernel(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +48/-0; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +26/-4; `vllm/models/qwen4_exp/nvidia/ops/ple.py` modified +15/-2; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +6/-2; `vllm/models/qwen4_exp/nvidia/model.py` modified +1/-1
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +12/-3; `tests/models/qwen4_exp/test_qsa_reference.py` modified +3/-0
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55557 - [Model] Qwen4Exp: fp8_e4m3 main KV cache on the QSA path

- Link: https://github.com/vllm-project/vllm/pull/55557
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `dff1bde84dd6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +287/-45, 595 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +124/-16 (140 lines); hunks: -4,15 +4,24; -24,6 +33,8 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _is_sm120, _qsa_sparse_paged_gqa_splitk_kernel, touching `_is_sm120, _qsa_sparse_paged_gqa_splitk_kernel`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +106/-11 (117 lines); hunks: -24,6 +24,7; -64,7 +65,38 @@ class Qwen4ExpQSAFlashAttentionBackend(FlashAttentionBackend):; symbols: Qwen4ExpQSAFlashAttentionBackend, supports_kv_cache_dtype, supports_combination, get_name, touching `Qwen4ExpQSAFlashAttentionBackend, supports_kv_cache_dtype, supports_combination`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +57/-18 (75 lines); hunks: -203,7 +203,14 @@ def _qsa_sparse_paged_attention_reference(; -215,13 +222,15 @@ def _qsa_sparse_paged_attention_reference(; symbols: _qsa_sparse_paged_attention_reference, test_qsa_block_expansion_correctness, test_qsa_sparse_paged_attention_correctness, touching `_qsa_sparse_paged_attention_reference, test_qsa_block_expansion_correctness, test_qsa_sparse_paged_attention_correctness`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +124/-16 (140 lines); hunks: -4,15 +4,24; -24,6 +33,8 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _is_sm120, _qsa_sparse_paged_gqa_splitk_kernel
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +106/-11 (117 lines); hunks: -24,6 +24,7; -64,7 +65,38 @@ class Qwen4ExpQSAFlashAttentionBackend(FlashAttentionBackend):; symbols: Qwen4ExpQSAFlashAttentionBackend, supports_kv_cache_dtype, supports_combination, get_name
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +57/-18 (75 lines); hunks: -203,7 +203,14 @@ def _qsa_sparse_paged_attention_reference(; -215,13 +222,15 @@ def _qsa_sparse_paged_attention_reference(; symbols: _qsa_sparse_paged_attention_reference, test_qsa_block_expansion_correctness, test_qsa_sparse_paged_attention_correctness
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -4,15 +4,24 @@
+from functools import lru_cache
+from vllm.platforms import current_platform
+@lru_cache(maxsize=1)
+def _is_sm120() -> bool:
+    """True on sm_120 (RTX PRO 6000 Blackwell): selects the sm_120 tuning table."""
+    return current_platform.get_device_capability() == (12, 0)
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -24,6 +24,7 @@
+from vllm.platforms.interface import DeviceCapability
@@ -64,7 +65,38 @@ class Qwen4ExpQSAFlashAttentionBackend(FlashAttentionBackend):
-    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]
+    # fp8/fp8_e4m3: e4m3 bytes in a uint8 cache, written by reshape_and_cache
+    # with the layer's per-tensor scales and dequantized on load inside the QSA
+    # Triton kernel. flash-attn never runs over this cache, so its fp8 probe
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -203,7 +203,14 @@ def _qsa_sparse_paged_attention_reference(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +124/-16; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +106/-11
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +57/-18
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57273 - [Perf][Model] Qwen4Exp QSA: sm_90 tuning table for _select_config

- Link: https://github.com/vllm-project/vllm/pull/57273
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/ops/qsa.py`; associated commits `7bbce752b85f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +39/-1, 67 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +39/-1 (40 lines); hunks: -22,6 +22,12 @@ def _is_sm120() -> bool:; -509,6 +515,33 @@ def _select_sm120_config(; symbols: _is_sm120, _is_sm90, _qsa_sparse_paged_gqa_splitk_kernel, _select_sm120_config, touching `_is_sm120, _is_sm90, _qsa_sparse_paged_gqa_splitk_kernel`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +39/-1 (40 lines); hunks: -22,6 +22,12 @@ def _is_sm120() -> bool:; -509,6 +515,33 @@ def _select_sm120_config(; symbols: _is_sm120, _is_sm90, _qsa_sparse_paged_gqa_splitk_kernel, _select_sm120_config
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -22,6 +22,12 @@ def _is_sm120() -> bool:
+@lru_cache(maxsize=1)
+def _is_sm90() -> bool:
+    """True on sm_90 (H100/H200/H20): selects the sm_90 tuning table."""
+    return current_platform.get_device_capability() == (9, 0)
@@ -509,6 +515,33 @@ def _select_sm120_config(
+def _select_sm90_config(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +39/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/ops/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57497 - [Qwen4Exp][ROCm] PLE n-gram table CPU offload

- Link: https://github.com/vllm-project/vllm/pull/57497
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/amd/ple_layer.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`; associated commits `267eee54bf23`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +887/-529, 1568 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/common/ngram_embedding.py` added +542/-0 (542 lines); hunks: -0,0 +1,542; symbols: Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight, dequantize, touching `Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight`; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +17/-509 (526 lines); hunks: -2,534 +2,42; symbols: Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight, dequantize, touching `Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight`; `tests/models/qwen4_exp/test_ple.py` modified +214/-1 (215 lines); hunks: -13,19 +13,24; -1715,3 +1720,211 @@ def grouped_norm(inputs: torch.Tensor, weight: torch.Ten...; symbols: grouped_norm, _build_amd_ngram_embedding, test_amd_fp8_embedding_loads_checkpoint_shards_and_global_scale, test_amd_pinned_embedding_output_written_under_compile, touching `grouped_norm, _build_amd_ngram_embedding, test_amd_fp8_embedding_loads_checkpoint_shards_and_global_scale`; `vllm/models/qwen4_exp/amd/ple_layer.py` modified +90/-4 (94 lines); hunks: -11,13 +11,17; -30,7 +34,13; symbols: Qwen4ExpPLEGroupedNorm, __init__, forward, touching `Qwen4ExpPLEGroupedNorm, __init__, forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` added +542/-0 (542 lines); hunks: -0,0 +1,542; symbols: Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight, dequantize
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +17/-509 (526 lines); hunks: -2,534 +2,42; symbols: Qwen4ExpPLEEmbedding, __init__, allocate_embedding_weight, dequantize
  - `tests/models/qwen4_exp/test_ple.py` modified +214/-1 (215 lines); hunks: -13,19 +13,24; -1715,3 +1720,211 @@ def grouped_norm(inputs: torch.Tensor, weight: torch.Ten...; symbols: grouped_norm, _build_amd_ngram_embedding, test_amd_fp8_embedding_loads_checkpoint_shards_and_global_scale, test_amd_pinned_embedding_output_written_under_compile
  - `vllm/models/qwen4_exp/amd/ple_layer.py` modified +90/-4 (94 lines); hunks: -11,13 +11,17; -30,7 +34,13; symbols: Qwen4ExpPLEGroupedNorm, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -0,0 +1,542 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Shared Qwen4Exp n-gram embedding storage with device and pinned-host backends.
+Both the NVIDIA and AMD Qwen4Exp implementations use these classes so the (large)
+n-gram embedding table can be kept in pinned host memory and looked up through
+Unified Virtual Addressing on any CUDA-alike platform.
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -2,534 +2,42 @@
-from abc import ABC, abstractmethod
-from typing import ClassVar
-import torch.nn.functional as F
-from vllm.compilation.breakable_cudagraph import eager_break_during_capture
-from vllm.distributed import get_dp_group, get_etp_group, get_tp_group
-from vllm.forward_context import DPMetadata, get_forward_context
diff -- tests/models/qwen4_exp/test_ple.py
@@ -13,19 +13,24 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/common/ngram_embedding.py` added +542/-0; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +17/-509; `vllm/models/qwen4_exp/amd/ple_layer.py` modified +90/-4
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +214/-1
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_ple.py`, `tests/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58489 - [Bugfix][Qwen4Exp] Keep pinned PLE prefetch ids out of the CUDA graph pool

- Link: https://github.com/vllm-project/vllm/pull/58489
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`; associated commits `48d8880d098c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +42/-0, 70 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +35/-0 (35 lines); hunks: -35,6 +35,7; -885,6 +886,40 @@ def test_fused_ngram_ids_correctness(; symbols: test_fused_ngram_ids_correctness, test_ngram_prefetch_ids_outlive_start_prefetch, _short_conv_dilated_decode_pytorch, touching `test_fused_ngram_ids_correctness, test_ngram_prefetch_ids_outlive_start_prefetch, _short_conv_dilated_decode_pytorch`; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +7/-0 (7 lines); hunks: -716,6 +716,12 @@ def __init__(; -864,6 +870,7 @@ def start_prefetch(; symbols: __init__, start_prefetch, touching `__init__, start_prefetch`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +35/-0 (35 lines); hunks: -35,6 +35,7; -885,6 +886,40 @@ def test_fused_ngram_ids_correctness(; symbols: test_fused_ngram_ids_correctness, test_ngram_prefetch_ids_outlive_start_prefetch, _short_conv_dilated_decode_pytorch
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +7/-0 (7 lines); hunks: -716,6 +716,12 @@ def __init__(; -864,6 +870,7 @@ def start_prefetch(; symbols: __init__, start_prefetch
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -35,6 +35,7 @@
+from vllm.utils.torch_utils import weak_ref_tensor
@@ -885,6 +886,40 @@ def test_fused_ngram_ids_correctness(
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused PLE needs CUDA")
+def test_ngram_prefetch_ids_outlive_start_prefetch() -> None:
+    """Eager breaks hand the side-stream lookup weak refs, so the ids must stay
+    valid after start_prefetch returns rather than be reused from the pool."""
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -716,6 +716,12 @@ def __init__(
+        if self.ngram_embedding.supports_prefetch:
+            # The side-stream lookup outlives eager-break args, whose
+            # graph-pool storage later segments may reuse.
+            self._prefetch_ids = torch.empty(
+                max_total_tokens, self.ngram_heads, dtype=torch.long
+            )
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +35/-0
  - runtime: `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +7/-0
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57105 - [Qwen3.8-Flash-Next] Avoid memory fragmentation in QSA indexer logits workspace

- Link: https://github.com/vllm-project/vllm/pull/57105
- Status/date: merged / 2026-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`; associated commits `7a877ae34dcf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +13/-2, 47 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +13/-2 (15 lines); hunks: -383,6 +383,7 @@ def _prefill_logits(; -392,10 +393,14 @@ def _prefill_logits(; symbols: _prefill_logits, qsa_select_paged_prefill, touching `_prefill_logits, qsa_select_paged_prefill`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +13/-2 (15 lines); hunks: -383,6 +383,7 @@ def _prefill_logits(; -392,10 +393,14 @@ def _prefill_logits(; symbols: _prefill_logits, qsa_select_paged_prefill
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
@@ -383,6 +383,7 @@ def _prefill_logits(
+    logits_workspace: torch.Tensor,
@@ -392,10 +393,14 @@ def _prefill_logits(
+    assert logits_workspace.is_contiguous()
+    assert logits_workspace.numel() >= num_queries * logits_width
-    logits = torch.empty(
-        (num_queries, logits_width), dtype=torch.float32, device=q.device
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +13/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58957 - [Perf][Qwen4Exp] Fuse HC down projection and SiLU on NVIDIA

- Link: https://github.com/vllm-project/vllm/pull/58957
- Status/date: merged / 2026-09-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/__init__.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py` and 7 files; associated commits `d6cce94fd422`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +1175/-23, 1291 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_mma.py` added +536/-0 (536 lines); hunks: -0,0 +1,536; symbols: set_block_rank, st_shared_remote_f32, _sigmoid_f32, HcDownSiluMma, touching `set_block_rank, st_shared_remote_f32, _sigmoid_f32`; `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py` added +334/-0 (334 lines); hunks: -0,0 +1,334; symbols: _sigmoid_f32, HcDownSiluFma, docstring, __init__, touching `_sigmoid_f32, HcDownSiluFma, docstring`; `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` added +224/-0 (224 lines); hunks: -0,0 +1,224; symbols: HcDownSiluGemm, __init__, dispatch, compile, touching `HcDownSiluGemm, __init__, dispatch`; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +38/-23 (61 lines); hunks: -25,16 +25,19; -58,9 +61,9 @@ class GatedResidual(nn.Module):; symbols: GatedResidual, __init__, _down_and_inject, touching `GatedResidual, __init__, _down_and_inject`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_mma.py` added +536/-0 (536 lines); hunks: -0,0 +1,536; symbols: set_block_rank, st_shared_remote_f32, _sigmoid_f32, HcDownSiluMma
  - `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py` added +334/-0 (334 lines); hunks: -0,0 +1,334; symbols: _sigmoid_f32, HcDownSiluFma, docstring, __init__
  - `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` added +224/-0 (224 lines); hunks: -0,0 +1,224; symbols: HcDownSiluGemm, __init__, dispatch, compile
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +38/-23 (61 lines); hunks: -25,16 +25,19; -58,9 +61,9 @@ class GatedResidual(nn.Module):; symbols: GatedResidual, __init__, _down_and_inject
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +30/-0 (30 lines); hunks: -4,11 +4,13; -22,6 +24,13; symbols: test_grouped_gemma_rmsnorm, test_hc_combine_norm_unit_injection, test_hc_down_silu_fused
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_mma.py
@@ -0,0 +1,536 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Adapted from vllm/model_executor/kernels/linear/cute_dsl/_ll_bf16_splitk.py.
+Fuses the Qwen4Exp mHC SiLU epilogue (SiLU(x/HC) on columns < rank, passthrough
+elsewhere, with the production bf16 rounding boundary) into the split-K kernel,
+applied after the cluster reduction where the final fp32 result materializes.
diff -- vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py
@@ -0,0 +1,334 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Adapted from vllm/model_executor/kernels/linear/cute_dsl/_ll_bf16_dotprod.py.
+Fuses the Qwen4Exp mHC SiLU epilogue (SiLU(x/HC) on columns < rank, passthrough
+elsewhere, with the production bf16 rounding boundary) into the FMA kernel.
+Output is bf16 instead of fp32.
diff -- vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py
@@ -0,0 +1,224 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_mma.py` added +536/-0; `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py` added +334/-0; `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` added +224/-0; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +38/-23; `vllm/models/qwen4_exp/nvidia/model.py` modified +11/-0; `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/__init__.py` added +2/-0
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +30/-0
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58961 - [Bugfix][Qwen4Exp] Release the profiling KV cache held by QSA key views

- Link: https://github.com/vllm-project/vllm/pull/58961
- Status/date: merged / 2026-09-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/common/qsa_cache.py`; associated commits `a2be4d3cc7b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +34/-10, 79 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_reference.py` modified +22/-1 (23 lines); hunks: -17,6 +17,7; -365,7 +366,9 @@ def test_qsa_circular_buffer_survives_one_speculative_step(c...; symbols: test_qsa_circular_buffer_survives_one_speculative_step, _qsa_key_cache, test_qsa_state_caches_adapt_the_unified_logical_layout, touching `test_qsa_circular_buffer_survives_one_speculative_step, _qsa_key_cache, test_qsa_state_caches_adapt_the_unified_logical_layout`; `vllm/models/qwen4_exp/common/qsa_cache.py` modified +12/-9 (21 lines); hunks: -825,15 +825,18 @@ def __init__(self, *, cache_rope_positions: bool = False,...; symbols: __init__, bind_kv_cache, key_cache, rope_position_cache, touching `__init__, bind_kv_cache, key_cache`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +22/-1 (23 lines); hunks: -17,6 +17,7; -365,7 +366,9 @@ def test_qsa_circular_buffer_survives_one_speculative_step(c...; symbols: test_qsa_circular_buffer_survives_one_speculative_step, _qsa_key_cache, test_qsa_state_caches_adapt_the_unified_logical_layout
  - `vllm/models/qwen4_exp/common/qsa_cache.py` modified +12/-9 (21 lines); hunks: -825,15 +825,18 @@ def __init__(self, *, cache_rope_positions: bool = False,...; symbols: __init__, bind_kv_cache, key_cache, rope_position_cache
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -17,6 +17,7 @@
+from vllm.v1.worker.utils import clear_layer_kv_caches
@@ -365,7 +366,9 @@ def test_qsa_circular_buffer_survives_one_speculative_step(chunk_start: int) ->
-def _qsa_key_cache(block_size: int, compress_ratio: int) -> qsa_cache.QSAKeyStateCache:
+def _qsa_key_cache(
+    block_size: int, compress_ratio: int, **kwargs
+) -> qsa_cache.QSAKeyStateCache:
diff -- vllm/models/qwen4_exp/common/qsa_cache.py
@@ -825,15 +825,18 @@ def __init__(self, *, cache_rope_positions: bool = False, **kwargs) -> None:
-    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
-        super().bind_kv_cache(kv_cache)
-        qsa_cache = self.kv_cache
-        self.key_cache = qsa_cache[..., : self.key_head_size]
-        if self.cache_rope_positions:
-            position_tail = qsa_cache[..., self.rope_position_offset :]
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +22/-1
  - runtime: `vllm/models/qwen4_exp/common/qsa_cache.py` modified +12/-9
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51289 - [Model] Extend device-side mm normalization to Qwen3VL/Qwen3.5/Qwen4Next

- Link: https://github.com/vllm-project/vllm/pull/51289
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/nvidia/model.py`; associated commits `491f44adfa42`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +87/-25, 321 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/model.py` modified +2/-0 (2 lines); hunks: -14,6 +14,7; -897,6 +898,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `vllm/models/qwen4_exp/nvidia/model.py` modified +2/-0 (2 lines); hunks: -13,6 +13,7; -939,6 +940,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/model.py` modified +2/-0 (2 lines); hunks: -14,6 +14,7; -897,6 +898,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +2/-0 (2 lines); hunks: -13,6 +13,7; -939,6 +940,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/model.py
@@ -14,6 +14,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -897,6 +898,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
+                    input_norm=build_mm_input_norm(self.model_config),
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -13,6 +13,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -939,6 +940,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
+                    input_norm=build_mm_input_norm(self.model_config),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/model.py` modified +2/-0; `vllm/models/qwen4_exp/nvidia/model.py` modified +2/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation_ppl_test/ppl_utils.py`, `tests/models/multimodal/generation_ppl_test/test_qwen.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57097 - [Qwen3.8-Flash-Next] Fuse main QK-norm/RoPE/gate and KV-cache write into the QSA pre-indexer launch

- Link: https://github.com/vllm-project/vllm/pull/57097
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/indexer_qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `c9578f10ab3e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +325/-47, 654 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` renamed +146/-8 (154 lines); hunks: -1,6 +1,6; -80,6 +80,27 @@ def _norm_rope(; symbols: _norm_rope, _to_dst_dtype, _store_rotated, _qsa_pre_indexer_kernel, touching `_norm_rope, _to_dst_dtype, _store_rotated`; `tests/models/qwen4_exp/test_qsa_prepare.py` renamed +87/-6 (93 lines); hunks: -1,6 +1,6; -15,9 +15,7; symbols: _make_block_table, assert_fp8_within_one_ulp, _make_main_inputs, _check_main_outputs, touching `_make_block_table, assert_fp8_within_one_ulp, _make_main_inputs`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +40/-18 (58 lines); hunks: -407,6 +407,12 @@ def __init__(; -446,12 +452,15 @@ def _run_qsa(; symbols: __init__, _run_qsa, forward, touching `__init__, _run_qsa, forward`; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +36/-10 (46 lines); hunks: -2,7 +2,7; -23,7 +23,10; symbols: apply_qsa_rope, forward, touching `apply_qsa_rope, forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` renamed +146/-8 (154 lines); hunks: -1,6 +1,6; -80,6 +80,27 @@ def _norm_rope(; symbols: _norm_rope, _to_dst_dtype, _store_rotated, _qsa_pre_indexer_kernel
  - `tests/models/qwen4_exp/test_qsa_prepare.py` renamed +87/-6 (93 lines); hunks: -1,6 +1,6; -15,9 +15,7; symbols: _make_block_table, assert_fp8_within_one_ulp, _make_main_inputs, _check_main_outputs
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +40/-18 (58 lines); hunks: -407,6 +407,12 @@ def __init__(; -446,12 +452,15 @@ def _run_qsa(; symbols: __init__, _run_qsa, forward
  - `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +36/-10 (46 lines); hunks: -2,7 +2,7; -23,7 +23,10; symbols: apply_qsa_rope, forward
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +15/-4 (19 lines); hunks: -56,16 +56,24 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; -79,11 +87,14 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_unfused_cache_update_ignores_padded_qk
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py
@@ -1,6 +1,6 @@
-"""Fused QSA pre-indexer kernel for Qwen4Exp."""
+"""Fused QSA prepare kernel for Qwen4Exp."""
@@ -80,6 +80,27 @@ def _norm_rope(
+@triton.jit
+def _to_dst_dtype(x, dst, scale):
+    """Round to BF16 like the unfused path, then scale for an FP8 destination."""
diff -- tests/models/qwen4_exp/test_qsa_prepare.py
@@ -1,6 +1,6 @@
-"""Correctness tests for the fused QSA pre-indexer."""
+"""Correctness tests for the fused QSA prepare kernel."""
@@ -15,9 +15,7 @@
-from vllm.models.qwen4_exp.nvidia.ops.qsa_pre_indexer import (
-    qsa_pre_indexer,
-)
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -407,6 +407,12 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` renamed +146/-8; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +40/-18; `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` modified +36/-10
  - tests: `tests/models/qwen4_exp/test_qsa_prepare.py` renamed +87/-6; `tests/models/qwen4_exp/test_qsa_reference.py` modified +15/-4
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59214 - [Perf][Qwen4Exp] Add SM100 low-latency decode GEMM plans

- Link: https://github.com/vllm-project/vllm/pull/59214
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `4ed438b79cea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +99/-0, 134 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +69/-0 (69 lines); hunks: -144,6 +144,73; -155,6 +222,8 @@ def _is_sm90() -> bool:; symbols: _is_sm100, _is_sm103, _is_sm90, _gemm_plans, touching `_is_sm100, _is_sm103, _is_sm90`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +69/-0 (69 lines); hunks: -144,6 +144,73; -155,6 +222,8 @@ def _is_sm90() -> bool:; symbols: _is_sm100, _is_sm103, _is_sm90, _gemm_plans
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -144,6 +144,73 @@
+# B200 plans; the winning configs differ from the B300 table.
+QWEN4_EXP_SM100_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
+    # GDN fused B/A projection, TP=4.
+    (24, 2560): {
+        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
+        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +69/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/test_bf16_skinny_gemm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57387 - [Model] Use upstream GLM-5.3 and Qwen4-Exp configs and processor

- Link: https://github.com/vllm-project/vllm/pull/57387
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/amd/indexer_qsa.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/amd/mtp.py` and 13 files; associated commits `e3cae8d2ac6b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +365/-2384, 3571 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/model.py` modified +74/-26 (100 lines); hunks: -6,6 +6,7; -83,7 +84,6; symbols: _is_moe, _is_kda_layer, _is_linear_attn, _validate_supported_config, touching `_is_moe, _is_kda_layer, _is_linear_attn`; `vllm/models/qwen4_exp/amd/model.py` modified +10/-37 (47 lines); hunks: -7,6 +7,7; -47,7 +48,6; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/qwen4_exp/nvidia/model.py` modified +10/-37 (47 lines); hunks: -7,6 +7,7; -46,7 +47,6; symbols: __init__, forward, touching `__init__, forward`; `tests/models/qwen4_exp/test_config.py` modified +5/-5 (10 lines); hunks: -7,16 +7,13; -37,7 +34,10 @@ def _text_config(**kwargs) -> Qwen4ExpTextConfig:; symbols: _text_config, touching `_text_config`.
- Code diff details:
  - `vllm/models/glm5next/common/model.py` modified +74/-26 (100 lines); hunks: -6,6 +6,7; -83,7 +84,6; symbols: _is_moe, _is_kda_layer, _is_linear_attn, _validate_supported_config
  - `vllm/models/qwen4_exp/amd/model.py` modified +10/-37 (47 lines); hunks: -7,6 +7,7; -47,7 +48,6; symbols: __init__, forward
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +10/-37 (47 lines); hunks: -7,6 +7,7; -46,7 +47,6; symbols: __init__, forward
  - `tests/models/qwen4_exp/test_config.py` modified +5/-5 (10 lines); hunks: -7,16 +7,13; -37,7 +34,10 @@ def _text_config(**kwargs) -> Qwen4ExpTextConfig:; symbols: _text_config
  - `vllm/models/glm5next/common/mtp.py` modified +4/-4 (8 lines); hunks: -40,7 +40,7 @@ class Glm5NextMultiTokenPredictorLayer(nn.Module):; -114,7 +114,7 @@ def forward(; symbols: Glm5NextMultiTokenPredictorLayer, __init__, forward, Glm5NextMultiTokenPredictor
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -6,6 +6,7 @@
+from transformers import Glm5NextTextConfig
@@ -83,7 +84,6 @@
-from vllm.transformers_utils.configs.glm5_next import Glm5NextConfig
@@ -95,6 +95,57 @@
+_MHC_TAU = 0.05
+"""mHC routing temperature. A GLM-5.3-Flash trained value that neither the
diff -- vllm/models/qwen4_exp/amd/model.py
@@ -7,6 +7,7 @@
+from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
@@ -47,7 +48,6 @@
-    Qwen3NextMLP,
@@ -71,13 +71,9 @@
-from vllm.transformers_utils.configs.qwen4_exp import (
-    Qwen4ExpTextConfig,
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -7,6 +7,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/model.py` modified +74/-26; `vllm/models/qwen4_exp/amd/model.py` modified +10/-37; `vllm/models/qwen4_exp/nvidia/model.py` modified +10/-37; `vllm/models/glm5next/common/mtp.py` modified +4/-4; `vllm/models/qwen4_exp/amd/mtp.py` modified +2/-4; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +2/-4
  - tests: `tests/models/qwen4_exp/test_config.py` modified +5/-5
- Risk and verification: The diff ships test coverage in `tests/models/glm5next/test_sequence_parallel.py`, `tests/models/multimodal/processing/test_glm5next.py`, `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59753 - [Perf][Qwen4Exp] Add SM121 TP=1 skinny-GEMM plans

- Link: https://github.com/vllm-project/vllm/pull/59753
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `f590eb2448a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +136/-0, 171 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +106/-0 (106 lines); hunks: -207,6 +207,110; -226,6 +330,8 @@ def _gemm_plans() -> dict[tuple[int, int], dict[int, SkinnyG...; symbols: _is_sm121, _is_sm100, _gemm_plans, touching `_is_sm121, _is_sm100, _gemm_plans`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +106/-0 (106 lines); hunks: -207,6 +207,110; -226,6 +330,8 @@ def _gemm_plans() -> dict[tuple[int, int], dict[int, SkinnyG...; symbols: _is_sm121, _is_sm100, _gemm_plans
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -207,6 +207,110 @@
+# DGX Spark (GB10) plans, TP=1.
+QWEN4_EXP_SM121_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
+    # Shared-expert gate.
+    (1, 2560): {
+        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, static_k=2560),
+        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +106/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/test_bf16_skinny_gemm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59990 - [Bugfix] Fix Qwen4Exp PLE embedding rejecting INC (AutoRound) checkpoints

- Link: https://github.com/vllm-project/vllm/pull/59990
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`; associated commits `4f52fa35efc7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +25/-0, 53 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +19/-0 (19 lines); hunks: -20,6 +20,7; -566,6 +567,24 @@ def test_ple_embedding_respects_modelopt_exclusion() -> None:; symbols: test_ple_embedding_respects_modelopt_exclusion, test_ple_embedding_respects_inc_layer_config, test_ple_embedding_dtype_overrides_modelopt_exclusion, touching `test_ple_embedding_respects_modelopt_exclusion, test_ple_embedding_respects_inc_layer_config, test_ple_embedding_dtype_overrides_modelopt_exclusion`; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +6/-0 (6 lines); hunks: -27,6 +27,7; -190,6 +191,11 @@ def from_quant_config(; symbols: from_quant_config, touching `from_quant_config`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +19/-0 (19 lines); hunks: -20,6 +20,7; -566,6 +567,24 @@ def test_ple_embedding_respects_modelopt_exclusion() -> None:; symbols: test_ple_embedding_respects_modelopt_exclusion, test_ple_embedding_respects_inc_layer_config, test_ple_embedding_dtype_overrides_modelopt_exclusion
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +6/-0 (6 lines); hunks: -27,6 +27,7; -190,6 +191,11 @@ def from_quant_config(; symbols: from_quant_config
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -20,6 +20,7 @@
+from vllm.model_executor.layers.quantization.inc import INCConfig
@@ -566,6 +567,24 @@ def test_ple_embedding_respects_modelopt_exclusion() -> None:
+def test_ple_embedding_respects_inc_layer_config() -> None:
+    prefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
+    quant_config = INCConfig(
+        weight_bits=4,
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -27,6 +27,7 @@
+from vllm.model_executor.layers.quantization.inc import INCConfig
@@ -190,6 +191,11 @@ def from_quant_config(
+        if (
+            isinstance(quant_config, INCConfig)
+            and not quant_config.config_parser.resolve(None, prefix).quantized
+        ):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +19/-0
  - runtime: `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +6/-0
- Risk and verification: The diff ships test coverage in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59533 - [Perf][Qwen4Exp] Merge QSA QKVG and indexer QK projections

- Link: https://github.com/vllm-project/vllm/pull/59533
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_prepare.py`, `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `042ab0305cc4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +181/-119, 586 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +38/-99 (137 lines); hunks: -23,7 +23,7; -43,18 +43,11; symbols: _is_sm121, _is_sm100, _is_sm103, _is_sm90, touching `_is_sm121, _is_sm100, _is_sm103`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +99/-3 (102 lines); hunks: -4,6 +4,7; -20,10 +21,15; symbols: Qwen4ExpQSAQKVIndexerLinear, __init__, _load_shard, weight_loader, touching `Qwen4ExpQSAQKVIndexerLinear, __init__, _load_shard`; `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` modified +10/-6 (16 lines); hunks: -154,6 +154,7 @@ def _qsa_prepare_kernel(; -178,12 +179,12 @@ def _qsa_prepare_kernel(; symbols: _qsa_prepare_kernel, touching `_qsa_prepare_kernel`; `vllm/models/qwen4_exp/nvidia/model.py` modified +14/-1 (15 lines); hunks: -622,7 +622,7 @@ class Qwen4ExpForCausalLM(; -641,6 +641,12 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM, __init__, Qwen4ExpForConditionalGeneration, get_model_state_cls, touching `Qwen4ExpForCausalLM, __init__, Qwen4ExpForConditionalGeneration`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +38/-99 (137 lines); hunks: -23,7 +23,7; -43,18 +43,11; symbols: _is_sm121, _is_sm100, _is_sm103, _is_sm90
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +99/-3 (102 lines); hunks: -4,6 +4,7; -20,10 +21,15; symbols: Qwen4ExpQSAQKVIndexerLinear, __init__, _load_shard, weight_loader
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` modified +10/-6 (16 lines); hunks: -154,6 +154,7 @@ def _qsa_prepare_kernel(; -178,12 +179,12 @@ def _qsa_prepare_kernel(; symbols: _qsa_prepare_kernel
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +14/-1 (15 lines); hunks: -622,7 +622,7 @@ class Qwen4ExpForCausalLM(; -641,6 +641,12 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM, __init__, Qwen4ExpForConditionalGeneration, get_model_state_cls
  - `tests/models/qwen4_exp/test_qsa_prepare.py` modified +8/-4 (12 lines); hunks: -74,13 +74,14 @@ def _make_main_inputs(num_tokens: int, fp8_cache: bool) -> d...; -316,9 +317,12 @@ def test_qsa_fused_prepare_matches_unfused(; symbols: _make_main_inputs, test_qsa_fused_prepare_matches_unfused
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -23,7 +23,7 @@
-QWEN4_EXP_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
+QWEN4_EXP_SM103_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
@@ -43,18 +43,11 @@
-    # QSA fused QKV/gate projection, TP=4.
-    (3584, 2560): {
-        1: SkinnyGemmConfig(1, 128, 4, k_unroll=4, vector_width=4),
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -4,6 +4,7 @@
+from collections.abc import Callable, Iterable
@@ -20,10 +21,15 @@
-from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
+from vllm.model_executor.layers.linear import (
+    MergedColumnParallelLinear,
+    QKVParallelLinear,
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py
@@ -154,6 +154,7 @@ def _qsa_prepare_kernel(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +38/-99; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +99/-3; `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` modified +10/-6; `vllm/models/qwen4_exp/nvidia/model.py` modified +14/-1
  - tests: `tests/models/qwen4_exp/test_qsa_prepare.py` modified +8/-4
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_prepare.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59443 - [Bugfix][Qwen4Exp] Load PLE tables unquantized under Quark checkpoints

- Link: https://github.com/vllm-project/vllm/pull/59443
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`; associated commits `edca360f13ae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +15/-0, 43 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +11/-0 (11 lines); hunks: -26,6 +26,7; -585,6 +586,16 @@ def test_ple_embedding_respects_inc_layer_config() -> None:; symbols: test_ple_embedding_respects_inc_layer_config, test_ple_embedding_is_unquantized_under_quark, test_ple_embedding_dtype_overrides_modelopt_exclusion, touching `test_ple_embedding_respects_inc_layer_config, test_ple_embedding_is_unquantized_under_quark, test_ple_embedding_dtype_overrides_modelopt_exclusion`; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +4/-0 (4 lines); hunks: -32,6 +32,7; -196,6 +197,9 @@ def from_quant_config(; symbols: from_quant_config, touching `from_quant_config`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +11/-0 (11 lines); hunks: -26,6 +26,7; -585,6 +586,16 @@ def test_ple_embedding_respects_inc_layer_config() -> None:; symbols: test_ple_embedding_respects_inc_layer_config, test_ple_embedding_is_unquantized_under_quark, test_ple_embedding_dtype_overrides_modelopt_exclusion
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +4/-0 (4 lines); hunks: -32,6 +32,7; -196,6 +197,9 @@ def from_quant_config(; symbols: from_quant_config
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -26,6 +26,7 @@
+from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
@@ -585,6 +586,16 @@ def test_ple_embedding_respects_inc_layer_config() -> None:
+def test_ple_embedding_is_unquantized_under_quark() -> None:
+    prefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
+    quant_config = QuarkConfig({"exclude": [], "global_quant_config": {}})
+    assert isinstance(
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -32,6 +32,7 @@
+from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
@@ -196,6 +197,9 @@ def from_quant_config(
+        # Quark quantizes only Linear and MoE layers; PLE tables stay BF16.
+        if isinstance(quant_config, QuarkConfig):
+            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +11/-0
  - runtime: `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60027 - [Perf][Qwen4Exp] Keep the HC up projection on the skinny GEMM path

- Link: https://github.com/vllm-project/vllm/pull/60027
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `55b80221ed57`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +25/-5, 74 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +7/-3 (10 lines); hunks: -13,6 +13,7; -273,10 +274,13 @@ def _is_packed_row_major(tensor: torch.Tensor) -> bool:; symbols: _is_packed_row_major, _runtime_ok, _qwen4_exp_low_latency_gemm, touching `_is_packed_row_major, _runtime_ok, _qwen4_exp_low_latency_gemm`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +7/-3 (10 lines); hunks: -13,6 +13,7; -273,10 +274,13 @@ def _is_packed_row_major(tensor: torch.Tensor) -> bool:; symbols: _is_packed_row_major, _runtime_ok, _qwen4_exp_low_latency_gemm
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -13,6 +13,7 @@
+    row_stride_ok,
@@ -273,10 +274,13 @@ def _is_packed_row_major(tensor: torch.Tensor) -> bool:
-def _runtime_ok(x: torch.Tensor, weight: torch.Tensor) -> bool:
+def _runtime_ok(
+    x: torch.Tensor, weight: torch.Tensor, config: SkinnyGemmConfig
+) -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +7/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60023 - [Bugfix][Qwen4Exp] Honor --kv-cache-dtype-skip-layers in QSA attention

- Link: https://github.com/vllm-project/vllm/pull/60023
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `4ff028d77e06`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +28/-3, 73 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/qsa.py` modified +14/-3 (17 lines); hunks: -13,7 +13,7; -29,7 +29,11; symbols: remap_shards, qsa_kv_cache_dtype, Qwen4ExpQSAMetadataBuilder, __init__, touching `remap_shards, qsa_kv_cache_dtype, Qwen4ExpQSAMetadataBuilder`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +14/-0 (14 lines); hunks: -15,6 +15,7; -448,6 +449,19 @@ def test_qsa_ring_capacity_covers_one_speculative_step(; symbols: test_qsa_ring_capacity_covers_one_speculative_step, test_qsa_kv_cache_dtype_honors_skip_layers, test_qsa_compressed_metadata_keeps_dummy_slots_inert, touching `test_qsa_ring_capacity_covers_one_speculative_step, test_qsa_kv_cache_dtype_honors_skip_layers, test_qsa_compressed_metadata_keeps_dummy_slots_inert`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +14/-3 (17 lines); hunks: -13,7 +13,7; -29,7 +29,11; symbols: remap_shards, qsa_kv_cache_dtype, Qwen4ExpQSAMetadataBuilder, __init__
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +14/-0 (14 lines); hunks: -15,6 +15,7; -448,6 +449,19 @@ def test_qsa_ring_capacity_covers_one_speculative_step(; symbols: test_qsa_ring_capacity_covers_one_speculative_step, test_qsa_kv_cache_dtype_honors_skip_layers, test_qsa_compressed_metadata_keeps_dummy_slots_inert
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -13,7 +13,7 @@
-from vllm.config.cache import CacheDType
+from vllm.config.cache import CacheConfig, CacheDType
@@ -29,7 +29,11 @@
-from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
+from vllm.model_executor.models.utils import (
+    AutoWeightsLoader,
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -15,6 +15,7 @@
+from vllm.models.qwen4_exp.nvidia.qsa import qsa_kv_cache_dtype
@@ -448,6 +449,19 @@ def test_qsa_ring_capacity_covers_one_speculative_step(
+def test_qsa_kv_cache_dtype_honors_skip_layers() -> None:
+    """``--kv-cache-dtype-skip-layers`` keeps the listed QSA layers unquantized.
+    The MTP layer's own attention is the one that matters on Flash-Next: FP8
+    there cuts draft acceptance at depth while the target layers stay FP8.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/qsa.py` modified +14/-3
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +14/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60142 - [Bugfix] Fix Qwen4Exp FP8 PLE pinned lookup kernel failing to compile below SM89

- Link: https://github.com/vllm-project/vllm/pull/60142
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/common/ngram_embedding.py`; associated commits `b0b23a48d466`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +18/-11, 71 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +16/-11 (27 lines); hunks: -373,29 +373,33 @@ def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:; -433,7 +437,8 @@ def __init__(; symbols: forward, _lookup_ple_embedding_from_pinned_kernel, __init__, _lookup, touching `forward, _lookup_ple_embedding_from_pinned_kernel, __init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +16/-11 (27 lines); hunks: -373,29 +373,33 @@ def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:; -433,7 +437,8 @@ def __init__(; symbols: forward, _lookup_ple_embedding_from_pinned_kernel, __init__, _lookup
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -373,29 +373,33 @@ def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
-    weight_ptr,
+    weight_ptr: tl.pointer_type(tl.uint8),  # type: ignore[valid-type]
-    output_ptr,
-    embedding_dim,
+    output_ptr: tl.pointer_type(tl.uint8),  # type: ignore[valid-type]
+    row_bytes,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +16/-11
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/common/ngram_embedding.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59945 - [Bugfix][Qwen4Exp] Derive the QSA head_dim from the unsharded head count

- Link: https://github.com/vllm-project/vllm/pull/59945
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `d9503dc503e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +2/-2, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/qsa.py` modified +1/-1 (2 lines); hunks: -214,7 +214,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +1/-1 (2 lines); hunks: -393,7 +393,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/qsa.py` modified +1/-1 (2 lines); hunks: -214,7 +214,7 @@ def __init__(; symbols: __init__
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +1/-1 (2 lines); hunks: -393,7 +393,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/qsa.py
@@ -214,7 +214,7 @@ def __init__(
-        self.head_dim = int(config.head_dim or self.hidden_size // self.num_heads)
+        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -393,7 +393,7 @@ def __init__(
-        self.head_dim = int(config.head_dim or self.hidden_size // self.num_heads)
+        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/qsa.py` modified +1/-1; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60021 - [ROCm][Qwen4Exp] Use fused PLE Triton kernels on the AMD backend

- Link: https://github.com/vllm-project/vllm/pull/60021
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/amd/ple_layer.py`, `vllm/models/qwen4_exp/common/ops/__init__.py` and 8 files; associated commits `e2414ec1dbb1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +279/-592, 1158 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/ple_layer.py` modified +208/-576 (784 lines); hunks: -2,18 +2,16; -30,13 +28,13; symbols: __init__, _shift_precompute, _shift_apply, forward, touching `__init__, _shift_precompute, _shift_apply`; `tests/models/qwen4_exp/test_ple.py` modified +53/-4 (57 lines); hunks: -45,6 +45,7; -1102,7 +1103,7 @@ def test_fused_ngram_ids_correctness(; symbols: test_fused_ngram_ids_correctness, _make_conv_metadata, test_fused_conv_correctness, test_fused_gate_correctness, touching `test_fused_ngram_ids_correctness, _make_conv_metadata, test_fused_conv_correctness`; `vllm/models/qwen4_exp/amd/model.py` modified +10/-8 (18 lines); hunks: -140,9 +140,9 @@ def _remap_qsa_cache_scale_name(; -152,6 +152,8 @@ def _remap_qsa_cache_scale_name(; symbols: _remap_qsa_cache_scale_name, forward, update_physical_experts_metadata, Qwen4ExpModel, touching `_remap_qsa_cache_scale_name, forward, update_physical_experts_metadata`; `vllm/models/qwen4_exp/amd/mtp.py` modified +2/-2 (4 lines); hunks: -50,7 +50,7; -172,7 +172,7 @@ def _make_draft_vllm_config(; symbols: _make_draft_vllm_config, Qwen4ExpMultiTokenPredictor, __init__, touching `_make_draft_vllm_config, Qwen4ExpMultiTokenPredictor, __init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/ple_layer.py` modified +208/-576 (784 lines); hunks: -2,18 +2,16; -30,13 +28,13; symbols: __init__, _shift_precompute, _shift_apply, forward
  - `tests/models/qwen4_exp/test_ple.py` modified +53/-4 (57 lines); hunks: -45,6 +45,7; -1102,7 +1103,7 @@ def test_fused_ngram_ids_correctness(; symbols: test_fused_ngram_ids_correctness, _make_conv_metadata, test_fused_conv_correctness, test_fused_gate_correctness
  - `vllm/models/qwen4_exp/amd/model.py` modified +10/-8 (18 lines); hunks: -140,9 +140,9 @@ def _remap_qsa_cache_scale_name(; -152,6 +152,8 @@ def _remap_qsa_cache_scale_name(; symbols: _remap_qsa_cache_scale_name, forward, update_physical_experts_metadata, Qwen4ExpModel
  - `vllm/models/qwen4_exp/amd/mtp.py` modified +2/-2 (4 lines); hunks: -50,7 +50,7; -172,7 +172,7 @@ def _make_draft_vllm_config(; symbols: _make_draft_vllm_config, Qwen4ExpMultiTokenPredictor, __init__
  - `vllm/models/qwen4_exp/common/ops/__init__.py` added +4/-0 (4 lines); hunks: -0,0 +1,4
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/ple_layer.py
@@ -2,18 +2,16 @@
-import math
-import torch.nn.functional as F
-from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.linear import MergedColumnParallelLinear
@@ -30,13 +28,13 @@
-from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
diff -- tests/models/qwen4_exp/test_ple.py
@@ -45,6 +45,7 @@
+from vllm.platforms import current_platform
@@ -1102,7 +1103,7 @@ def test_fused_ngram_ids_correctness(
-    from vllm.models.qwen4_exp.nvidia.ops.ple import ple_ngram_ids
+    from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids
@@ -1857,15 +1858,20 @@ def _make_conv_metadata(
+@pytest.mark.parametrize(
diff -- vllm/models/qwen4_exp/amd/model.py
@@ -140,9 +140,9 @@ def _remap_qsa_cache_scale_name(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/ple_layer.py` modified +208/-576; `vllm/models/qwen4_exp/amd/model.py` modified +10/-8; `vllm/models/qwen4_exp/amd/mtp.py` modified +2/-2; `vllm/models/qwen4_exp/common/ops/__init__.py` added +4/-0; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +1/-1; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +1/-1
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +53/-4
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59528 - [Bugfix] Keep the GLM-5.3 kpool tail and Qwen4 QSA ring out of the null block

- Link: https://github.com/vllm-project/vllm/pull/59528
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`; associated commits `240785b82c29`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +45/-24, 183 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_reference.py` modified +11/-7 (18 lines); hunks: -315,7 +315,7 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_reques...; -340,17 +340,21 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_requ...; symbols: test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix, test_qsa_circular_buffer_survives_one_speculative_step, _qsa_key_cache, touching `test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix, test_qsa_circular_buffer_survives_one_speculative_step, _qsa_key_cache`; `vllm/models/qwen4_exp/common/qsa_cache.py` modified +5/-2 (7 lines); hunks: -127,7 +127,9 @@ def circular_qsa_slot_mapping(; -288,7 +290,8 @@ def _build_qsa_metadata_kernel(; symbols: circular_qsa_slot_mapping, _build_qsa_metadata_kernel, touching `circular_qsa_slot_mapping, _build_qsa_metadata_kernel`; `vllm/v1/attention/backends/mla/indexer.py` modified +7/-2 (9 lines); hunks: -702,11 +702,15 @@ def _kpool_tail_slot_mapping_kernel(; -759,7 +763,8 @@ def compute_kpool_tail_slot_mapping(; symbols: _kpool_tail_slot_mapping_kernel, compute_kpool_tail_slot_mapping, touching `_kpool_tail_slot_mapping_kernel, compute_kpool_tail_slot_mapping`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +11/-7 (18 lines); hunks: -315,7 +315,7 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_reques...; -340,17 +340,21 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_requ...; symbols: test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix, test_qsa_circular_buffer_survives_one_speculative_step, _qsa_key_cache
  - `vllm/models/qwen4_exp/common/qsa_cache.py` modified +5/-2 (7 lines); hunks: -127,7 +127,9 @@ def circular_qsa_slot_mapping(; -288,7 +290,8 @@ def _build_qsa_metadata_kernel(; symbols: circular_qsa_slot_mapping, _build_qsa_metadata_kernel
  - `vllm/v1/attention/backends/mla/indexer.py` modified +7/-2 (9 lines); hunks: -702,11 +702,15 @@ def _kpool_tail_slot_mapping_kernel(; -759,7 +763,8 @@ def compute_kpool_tail_slot_mapping(; symbols: _kpool_tail_slot_mapping_kernel, compute_kpool_tail_slot_mapping
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -315,7 +315,7 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix() -> None:
-    block_table = torch.tensor([[1], [0], [2]], dtype=torch.int32, device=device)
+    block_table = torch.tensor([[1], [3], [2]], dtype=torch.int32, device=device)
@@ -340,17 +340,21 @@ def test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix() -> None:
-        3,
-        0,
-        1,
diff -- vllm/models/qwen4_exp/common/qsa_cache.py
@@ -127,7 +127,9 @@ def circular_qsa_slot_mapping(
-        valid &= physical_blocks >= 0
+        # Dummy and padding requests own no ring and sit on the null block,
+        # which must never be written.
+        valid &= physical_blocks > 0
@@ -288,7 +290,8 @@ def _build_qsa_metadata_kernel(
-        valid &= physical_block >= 0
diff -- vllm/v1/attention/backends/mla/indexer.py
@@ -702,11 +702,15 @@ def _kpool_tail_slot_mapping_kernel(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +11/-7
  - runtime: `vllm/models/qwen4_exp/common/qsa_cache.py` modified +5/-2; `vllm/v1/attention/backends/mla/indexer.py` modified +7/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60776 - [Perf][Qwen4Exp] Retune H200 M=4 merged QSA LL-GEMM plan

- Link: https://github.com/vllm-project/vllm/pull/60776
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `82e89e994406`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +1/-1 (2 lines); hunks: -79,7 +79,7.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +1/-1 (2 lines); hunks: -79,7 +79,7
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -79,7 +79,7 @@
-        4: SkinnyGemmConfig(4, 64, 4, k_unroll=2, vector_width=4),
+        4: SkinnyGemmConfig(4, 64, 4, k_unroll=1, vector_width=8),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56322 - [Qwen4Exp] support Sequence Parallelism for Qwen3.8-Flash-Next

- Link: https://github.com/vllm-project/vllm/pull/56322
- Status/date: merged / 2026-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_tpsp.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/common/ops/ple.py` and 9 files; associated commits `c75cb63cd2bb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +871/-179, 1905 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_tpsp.py` added +267/-0 (267 lines); hunks: -0,0 +1,267; symbols: _TPAttentionProjection, __init__, forward, _make_config, touching `_TPAttentionProjection, __init__, forward`; `vllm/models/qwen4_exp/nvidia/model.py` modified +102/-22 (124 lines); hunks: -9,8 +9,10; -36,6 +38,7; symbols: is_hc_sequence_parallel_enabled, without_modelopt_fp4, _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock, touching `is_hc_sequence_parallel_enabled, without_modelopt_fp4, _remap_qsa_cache_scale_name`; `tests/models/qwen4_exp/test_ple.py` modified +63/-40 (103 lines); hunks: -611,46 +611,65 @@ def test_ple_embedding_dtype_overrides_modelopt_exclusion(...; -781,15 +800,10 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_th...; symbols: test_ple_embedding_dtype_overrides_modelopt_exclusion, test_pinned_embedding_forward_finalizes_prefetched_output, test_pinned_embedding_finalize_prefetch_optionally_reduces_output, finalize_prefetched, touching `test_ple_embedding_dtype_overrides_modelopt_exclusion, test_pinned_embedding_forward_finalizes_prefetched_output, test_pinned_embedding_finalize_prefetch_optionally_reduces_output`; `tests/models/qwen4_exp/test_config.py` modified +62/-24 (86 lines); hunks: -9,6 +9,7; -48,48 +49,87 @@ def _text_config(**kwargs) -> Qwen4ExpTextConfig:; symbols: _text_config, test_qwen4_exp_mtp_returns_sample_and_multi_streams, test_moe_sp_rejects_pipeline_parallel, decoder, touching `_text_config, test_qwen4_exp_mtp_returns_sample_and_multi_streams, test_moe_sp_rejects_pipeline_parallel`.
- Code diff details:
  - `tests/models/qwen4_exp/test_tpsp.py` added +267/-0 (267 lines); hunks: -0,0 +1,267; symbols: _TPAttentionProjection, __init__, forward, _make_config
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +102/-22 (124 lines); hunks: -9,8 +9,10; -36,6 +38,7; symbols: is_hc_sequence_parallel_enabled, without_modelopt_fp4, _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock
  - `tests/models/qwen4_exp/test_ple.py` modified +63/-40 (103 lines); hunks: -611,46 +611,65 @@ def test_ple_embedding_dtype_overrides_modelopt_exclusion(...; -781,15 +800,10 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_th...; symbols: test_ple_embedding_dtype_overrides_modelopt_exclusion, test_pinned_embedding_forward_finalizes_prefetched_output, test_pinned_embedding_finalize_prefetch_optionally_reduces_output, finalize_prefetched
  - `tests/models/qwen4_exp/test_config.py` modified +62/-24 (86 lines); hunks: -9,6 +9,7; -48,48 +49,87 @@ def _text_config(**kwargs) -> Qwen4ExpTextConfig:; symbols: _text_config, test_qwen4_exp_mtp_returns_sample_and_multi_streams, test_moe_sp_rejects_pipeline_parallel, decoder
  - `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +38/-22 (60 lines); hunks: -18,6 +18,7; -69,8 +70,10 @@ def __init__(; symbols: __init__, _dequantize_embeddings, start_prefetch, mamba_type
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_tpsp.py
@@ -0,0 +1,267 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Multi-GPU equivalence tests for Qwen4Exp HC and MoE sequence parallelism."""
+from dataclasses import MISSING, fields
+from types import SimpleNamespace
+from unittest.mock import patch
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -9,8 +9,10 @@
+from vllm import envs
+from vllm.forward_context import get_forward_context, is_forward_context_available
@@ -36,6 +38,7 @@
+    SupportsHCSP,
@@ -66,6 +69,12 @@
+from vllm.models.common.ops.sequence_parallel import (
diff -- tests/models/qwen4_exp/test_ple.py
@@ -611,46 +611,65 @@ def test_ple_embedding_dtype_overrides_modelopt_exclusion() -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_tpsp.py` added +267/-0; `tests/models/qwen4_exp/test_ple.py` modified +63/-40; `tests/models/qwen4_exp/test_config.py` modified +62/-24
  - runtime: `vllm/models/qwen4_exp/nvidia/model.py` modified +102/-22; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +38/-22; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +34/-22; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +35/-10; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +42/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_tpsp.py`, `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60602 - [Model][Qwen4Exp] FP8 QSA main KV cache on Ampere (sm_80, sm_86)

- Link: https://github.com/vllm-project/vllm/pull/60602
- Status/date: merged / 2026-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `bc3ddb198a0d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +67/-23, 197 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +52/-17 (69 lines); hunks: -22,6 +22,28 @@ def _is_sm120() -> bool:; -69,7 +91,6 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _is_sm120, _maybe_dequant, _is_sm80, _is_sm90, touching `_is_sm120, _maybe_dequant, _is_sm80`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +15/-6 (21 lines); hunks: -297,17 +297,20 @@ def forward_qsa(; -492,9 +495,15 @@ def __init__(; symbols: forward_qsa, __init__, touching `forward_qsa, __init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +52/-17 (69 lines); hunks: -22,6 +22,28 @@ def _is_sm120() -> bool:; -69,7 +91,6 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _is_sm120, _maybe_dequant, _is_sm80, _is_sm90
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +15/-6 (21 lines); hunks: -297,17 +297,20 @@ def forward_qsa(; -492,9 +495,15 @@ def __init__(; symbols: forward_qsa, __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -22,6 +22,28 @@ def _is_sm120() -> bool:
+@triton.jit
+def _maybe_dequant(tile):
+    if tile.dtype == tl.uint8:
+        # e4m3 bytes below sm_89 (no Triton fp8e4nv pointer type): sign to bit
+        # 15, exp+mantissa to bits 13..7 gives the fp16 of x * 2^-8. Exact for
+        # every finite code; the two NaN codes decode to +-480 after the host
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -297,17 +297,20 @@ def forward_qsa(
-            # The cache is allocated as uint8; reinterpret the e4m3 bytes
-            # (same itemsize, so shape and strides are preserved).
-            key_cache = key_cache.view(torch.float8_e4m3fn)
-            value_cache = value_cache.view(torch.float8_e4m3fn)
+            # The cache is allocated as uint8; on sm_89+ reinterpret the e4m3
+            # bytes (same itemsize, so shape and strides are preserved). Below
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +52/-17; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +15/-6
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61437 - [Perf][Qwen4Exp] Add SM121 TP=2 merged QSA projection plans

- Link: https://github.com/vllm-project/vllm/pull/61437
- Status/date: merged / 2026-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `96fc2da3159b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-1, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +9/-1 (10 lines); hunks: -240,12 +240,20.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +9/-1 (10 lines); hunks: -240,12 +240,20
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -240,12 +240,20 @@
-    # QSA fused QKV/gate projection, TP=2.
+    # QSA fused QKV/gate projection, TP=2 (LoRA keeps the indexer projection separate).
+    # QSA fused QKV/gate + replicated indexer Q/K projection, TP=2.
+    (7296, 2560): {
+        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=2560),
+        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +9/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56273 - [Quantization] Support packed NVFP4 Qwen4Exp PLE embeddings

- Link: https://github.com/vllm-project/vllm/pull/56273
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/amd/ple_layer.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`; associated commits `4e0681ed5654`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +443/-37, 667 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +221/-17 (238 lines); hunks: -36,6 +36,11; -178,13 +183,28 @@ def from_quant_config(; symbols: from_quant_config, apply, embedding, lookup_dtype, touching `from_quant_config, apply, embedding`; `tests/models/qwen4_exp/test_ple.py` modified +163/-6 (169 lines); hunks: -41,6 +41,7; -174,9 +175,10 @@ def _mock_etp_group(; symbols: _mock_etp_group, test_ngram_embedding_loads_fp8_shards_and_global_scale, _make_nvfp4_ngram_embedding, _reference_nvfp4_ple, touching `_mock_etp_group, test_ngram_embedding_loads_fp8_shards_and_global_scale, _make_nvfp4_ngram_embedding`; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +36/-13 (49 lines); hunks: -23,6 +23,7; -35,6 +36,7; symbols: load_weights, touching `load_weights`; `vllm/models/qwen4_exp/amd/ple_layer.py` modified +6/-0 (6 lines); hunks: -32,6 +32,7; -241,6 +242,11 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +221/-17 (238 lines); hunks: -36,6 +36,11; -178,13 +183,28 @@ def from_quant_config(; symbols: from_quant_config, apply, embedding, lookup_dtype
  - `tests/models/qwen4_exp/test_ple.py` modified +163/-6 (169 lines); hunks: -41,6 +41,7; -174,9 +175,10 @@ def _mock_etp_group(; symbols: _mock_etp_group, test_ngram_embedding_loads_fp8_shards_and_global_scale, _make_nvfp4_ngram_embedding, _reference_nvfp4_ple
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +36/-13 (49 lines); hunks: -23,6 +23,7; -35,6 +36,7; symbols: load_weights
  - `vllm/models/qwen4_exp/amd/ple_layer.py` modified +6/-0 (6 lines); hunks: -32,6 +32,7; -241,6 +242,11 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -36,6 +36,11 @@
+from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
+    _e2m1_inline,
+    _e4m3_inline,
+    dequantize_to_dtype,
+)
@@ -178,13 +183,28 @@ def from_quant_config(
diff -- tests/models/qwen4_exp/test_ple.py
@@ -41,6 +41,7 @@
+    Qwen4ExpPLENvFp4EmbeddingMethod,
@@ -174,9 +175,10 @@ def _mock_etp_group(
+    rank: int = 0,
-        rank_in_group=0,
+        rank_in_group=rank,
@@ -325,6 +327,162 @@ def test_ngram_embedding_loads_fp8_shards_and_global_scale() -> None:
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -23,6 +23,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +221/-17; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +36/-13; `vllm/models/qwen4_exp/amd/ple_layer.py` modified +6/-0
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +163/-6
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60992 - [Perf][Model][Qwen4Exp] QSA: decode four FP8 e4m3 bytes per register below sm_89

- Link: https://github.com/vllm-project/vllm/pull/60992
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/ops/qsa.py`; associated commits `77154ca6116a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +24/-4, 35 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +24/-4 (28 lines); hunks: -28,10 +28,30 @@ def _maybe_dequant(tile):; symbols: _maybe_dequant, touching `_maybe_dequant`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +24/-4 (28 lines); hunks: -28,10 +28,30 @@ def _maybe_dequant(tile):; symbols: _maybe_dequant
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -28,10 +28,30 @@ def _maybe_dequant(tile):
-        # scale instead of NaN.
-        code = tile.to(tl.uint16)
-        bits = ((code & 0x80) << 8) | ((code & 0x7F) << 7)
-        return bits.to(tl.float16, bitcast=True)
+        # scale instead of NaN. Decodes four bytes per 32-bit register: the
+        # rotate moves each byte's bits 6..1 to 5..0 and its bit 0 to bit 7 of
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +24/-4
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/ops/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61471 - [ROCm][Qwen4Exp] Support HC and MoE sequence parallelism on ROCm

- Link: https://github.com/vllm-project/vllm/pull/61471
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_tpsp.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/amd/ops/sequence_parallel.py` and 10 files; associated commits `29345f42a6f9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +361/-83, 951 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/ple_layer.py` modified +83/-29 (112 lines); hunks: -9,6 +9,7; -21,7 +22,13; symbols: __init__, _sp_shard_embeddings, touching `__init__, _sp_shard_embeddings`; `vllm/models/qwen4_exp/amd/model.py` modified +78/-13 (91 lines); hunks: -37,6 +37,7; -67,15 +68,18; symbols: _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock, __init__, touching `_remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock, __init__`; `tests/models/qwen4_exp/test_tpsp.py` modified +53/-8 (61 lines); hunks: -14,8 +14,8; -38,14 +38,19; symbols: _TPAttentionProjection, _check_decoder_ple, _check_moe_sp, _run_sp, touching `_TPAttentionProjection, _check_decoder_ple, _check_moe_sp`; `vllm/models/qwen4_exp/amd/ops/sequence_parallel.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: _sp_shard_op, _sp_local_fake, sp_reduce_scatter, sp_shard, touching `_sp_shard_op, _sp_local_fake, sp_reduce_scatter`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/ple_layer.py` modified +83/-29 (112 lines); hunks: -9,6 +9,7; -21,7 +22,13; symbols: __init__, _sp_shard_embeddings
  - `vllm/models/qwen4_exp/amd/model.py` modified +78/-13 (91 lines); hunks: -37,6 +37,7; -67,15 +68,18; symbols: _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock, __init__
  - `tests/models/qwen4_exp/test_tpsp.py` modified +53/-8 (61 lines); hunks: -14,8 +14,8; -38,14 +38,19; symbols: _TPAttentionProjection, _check_decoder_ple, _check_moe_sp, _run_sp
  - `vllm/models/qwen4_exp/amd/ops/sequence_parallel.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: _sp_shard_op, _sp_local_fake, sp_reduce_scatter, sp_shard
  - `tests/models/qwen4_exp/test_config.py` modified +14/-11 (25 lines); hunks: -65,20 +65,21 @@ def test_moe_sp_rejects_pipeline_parallel() -> None:; -93,7 +94,9 @@ def test_qwen4_exp_mtp_returns_sample_and_multi_streams(use_sp...; symbols: test_moe_sp_rejects_pipeline_parallel, test_qwen4_exp_mtp_returns_sample_and_multi_streams, decoder
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/ple_layer.py
@@ -9,6 +9,7 @@
+from vllm.distributed import get_etp_group, get_tp_group
@@ -21,7 +22,13 @@
+from vllm.model_executor.layers.quantization.utils.fp8_utils import is_fp8
+from vllm.models.common.ops.sequence_parallel import (
+    sp_all_gather,
+    sp_reduce_scatter,
diff -- vllm/models/qwen4_exp/amd/model.py
@@ -37,6 +37,7 @@
+    SupportsHCSP,
@@ -67,15 +68,18 @@
+from vllm.models.common.ops.sequence_parallel import sp_all_gather
+from ..common.hyperconnection import is_hc_sequence_parallel_enabled
+from .ops.sequence_parallel import sp_reduce_scatter, sp_shard
@@ -161,13 +165,19 @@ def _remap_qsa_cache_scale_name(
diff -- tests/models/qwen4_exp/test_tpsp.py
@@ -14,8 +14,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/ple_layer.py` modified +83/-29; `vllm/models/qwen4_exp/amd/model.py` modified +78/-13; `vllm/models/qwen4_exp/amd/ops/sequence_parallel.py` added +47/-0; `vllm/models/qwen4_exp/amd/mtp.py` modified +20/-2; `vllm/models/qwen4_exp/common/hyperconnection.py` modified +10/-0; `vllm/models/qwen4_exp/nvidia/model.py` modified +1/-8
  - tests: `tests/models/qwen4_exp/test_tpsp.py` modified +53/-8; `tests/models/qwen4_exp/test_config.py` modified +14/-11
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_tpsp.py`, `tests/models/qwen4_exp/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61454 - [Qwen4Exp] Clean up HC and PLE implementations for Qwen3.8-Flash-Next

- Link: https://github.com/vllm-project/vllm/pull/61454
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/amd/hyperconnection.py`, `vllm/models/qwen4_exp/amd/ple_layer.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/common/ops/ple.py` and 10 files; associated commits `494663940b9b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +262/-311, 1016 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +97/-33 (130 lines); hunks: -1,13 +1,14; -19,6 +20,10; symbols: _make_ngram_embedding_for_load_test, _make_test_ple_embedding, _set_test_embedding_weight_loader, _make_fp8_ngram_embedding_for_load_test, touching `_make_ngram_embedding_for_load_test, _make_test_ple_embedding, _set_test_embedding_weight_loader`; `vllm/models/qwen4_exp/common/ple.py` modified +55/-59 (114 lines); hunks: -20,65 +20,63 @@ class PLEShardOverlap:; -89,10 +87,8 @@ def weight_loader(; symbols: PLEShardOverlap, compute_ple_shard_overlap, PLEVocabParallelEmbedding, copy_ple_embedding_shard_, touching `PLEShardOverlap, compute_ple_shard_overlap, PLEVocabParallelEmbedding`; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +5/-109 (114 lines); hunks: -6,7 +6,6; -52,7 +51,7 @@ def _grouped_gemma_rmsnorm_kernel(; symbols: _grouped_gemma_rmsnorm_kernel, _grouped_gemma_rmsnorm, grouped_gemma_rmsnorm, _hc_silu_kernel, touching `_grouped_gemma_rmsnorm_kernel, _grouped_gemma_rmsnorm, grouped_gemma_rmsnorm`; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +38/-35 (73 lines); hunks: -194,22 +194,21 @@ def from_quant_config(; -223,29 +222,32 @@ def from_quant_config(; symbols: from_quant_config, apply, start_prefetch, touching `from_quant_config, apply, start_prefetch`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +97/-33 (130 lines); hunks: -1,13 +1,14; -19,6 +20,10; symbols: _make_ngram_embedding_for_load_test, _make_test_ple_embedding, _set_test_embedding_weight_loader, _make_fp8_ngram_embedding_for_load_test
  - `vllm/models/qwen4_exp/common/ple.py` modified +55/-59 (114 lines); hunks: -20,65 +20,63 @@ class PLEShardOverlap:; -89,10 +87,8 @@ def weight_loader(; symbols: PLEShardOverlap, compute_ple_shard_overlap, PLEVocabParallelEmbedding, copy_ple_embedding_shard_
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +5/-109 (114 lines); hunks: -6,7 +6,6; -52,7 +51,7 @@ def _grouped_gemma_rmsnorm_kernel(; symbols: _grouped_gemma_rmsnorm_kernel, _grouped_gemma_rmsnorm, grouped_gemma_rmsnorm, _hc_silu_kernel
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +38/-35 (73 lines); hunks: -194,22 +194,21 @@ def from_quant_config(; -223,29 +222,32 @@ def from_quant_config(; symbols: from_quant_config, apply, start_prefetch
  - `vllm/models/qwen4_exp/common/ops/ple.py` modified +1/-36 (37 lines); hunks: -16,7 +16,6; -240,7 +239,7 @@ def _ple_gate_kernel(; symbols: _ple_gate_kernel, _ple_gate, ple_gate, _ple_gate_fake
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -1,13 +1,14 @@
+import logging
-from functools import partial
+from compressed_tensors.quantization import QuantizationArgs
@@ -19,6 +20,10 @@
+from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
+from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
diff -- vllm/models/qwen4_exp/common/ple.py
@@ -20,65 +20,63 @@ class PLEShardOverlap:
-def compute_ple_shard_overlap(
-    *,
-    checkpoint_start: int,
-    checkpoint_rows: int,
-    tp_start: int,
-    tp_end: int,
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -6,7 +6,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +97/-33
  - runtime: `vllm/models/qwen4_exp/common/ple.py` modified +55/-59; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +5/-109; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +38/-35; `vllm/models/qwen4_exp/common/ops/ple.py` modified +1/-36; `vllm/models/qwen4_exp/amd/ple_layer.py` modified +28/-3; `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +15/-15
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61601 - [Perf][Qwen4Exp] Internal prefill checkpoints for the PLE short conv

- Link: https://github.com/vllm-project/vllm/pull/61601
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ple_layer.py`; associated commits `bc01c0692218`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +421/-39, 718 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +120/-0 (120 lines); hunks: -20,6 +20,10; -36,6 +40,7; symbols: _make_conv_metadata, test_fused_conv_correctness, test_prefill_exports_conv_window_at_checkpoint, test_fused_gate_correctness, touching `_make_conv_metadata, test_fused_conv_correctness, test_prefill_exports_conv_window_at_checkpoint`; `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +43/-1 (44 lines); hunks: -3,6 +3,7; -12,7 +13,14; symbols: __init__, get_state_shape, get_prefill_checkpoint_alignment, get_kv_cache_spec, touching `__init__, get_state_shape, get_prefill_checkpoint_alignment`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +120/-0 (120 lines); hunks: -20,6 +20,10; -36,6 +40,7; symbols: _make_conv_metadata, test_fused_conv_correctness, test_prefill_exports_conv_window_at_checkpoint, test_fused_gate_correctness
  - `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +43/-1 (44 lines); hunks: -3,6 +3,7; -12,7 +13,14; symbols: __init__, get_state_shape, get_prefill_checkpoint_alignment, get_kv_cache_spec
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -20,6 +20,10 @@
+from vllm.model_executor.layers.mamba.checkpoint import (
+    MambaPrefillCheckpointExporter,
+    MambaPrefillCheckpointMetadata,
+)
@@ -36,6 +40,7 @@
+from vllm.models.qwen4_exp.common.ops.ple import ple_conv
diff -- vllm/models/qwen4_exp/nvidia/ple_layer.py
@@ -3,6 +3,7 @@
+from dataclasses import replace
@@ -12,7 +13,14 @@
-from vllm.model_executor.layers.mamba.abstract import MambaBase
+from vllm.model_executor.layers.mamba.abstract import (
+    MambaBase,
+    get_mamba_prefill_checkpoint_alignment,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +120/-0
  - runtime: `vllm/models/qwen4_exp/nvidia/ple_layer.py` modified +43/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60234 - [Bugfix] Allow pipeline parallelism for Qwen4Exp PLE models and their MTP drafter

- Link: https://github.com/vllm-project/vllm/pull/60234
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/amd/model_state.py`, `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/model.py` and 7 files; associated commits `5c1eb11cb361`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +78/-70, 254 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_config.py` modified +0/-26 (26 lines); hunks: -12,7 +12,6; -183,31 +182,6 @@ def test_qwen4_exp_mtp_override_sets_draft_config(; symbols: test_qwen4_exp_mtp_override_sets_draft_config, test_qwen4_exp_rejects_pipeline_parallel_only_with_ple, test_qwen4_exp_model_state_prepares_ngram_context, touching `test_qwen4_exp_mtp_override_sets_draft_config, test_qwen4_exp_rejects_pipeline_parallel_only_with_ple, test_qwen4_exp_model_state_prepares_ngram_context`; `vllm/models/qwen4_exp/amd/model.py` modified +17/-6 (23 lines); hunks: -59,6 +59,7; -426,7 +427,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_layer, touching `__init__, get_layer`; `vllm/models/qwen4_exp/nvidia/model.py` modified +17/-6 (23 lines); hunks: -60,6 +60,7; -426,7 +427,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_layer, touching `__init__, get_layer`; `vllm/models/qwen4_exp/amd/model_state.py` modified +0/-8 (8 lines); hunks: -32,14 +32,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/qwen4_exp/test_config.py` modified +0/-26 (26 lines); hunks: -12,7 +12,6; -183,31 +182,6 @@ def test_qwen4_exp_mtp_override_sets_draft_config(; symbols: test_qwen4_exp_mtp_override_sets_draft_config, test_qwen4_exp_rejects_pipeline_parallel_only_with_ple, test_qwen4_exp_model_state_prepares_ngram_context
  - `vllm/models/qwen4_exp/amd/model.py` modified +17/-6 (23 lines); hunks: -59,6 +59,7; -426,7 +427,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_layer
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +17/-6 (23 lines); hunks: -60,6 +60,7; -426,7 +427,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_layer
  - `vllm/models/qwen4_exp/amd/model_state.py` modified +0/-8 (8 lines); hunks: -32,14 +32,6 @@ def __init__(; symbols: __init__
  - `vllm/models/qwen4_exp/nvidia/model_state.py` modified +0/-8 (8 lines); hunks: -32,14 +32,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_config.py
@@ -12,7 +12,6 @@
-    Qwen3_5ForConditionalGenerationConfig,
@@ -183,31 +182,6 @@ def test_qwen4_exp_mtp_override_sets_draft_config(
-@pytest.mark.parametrize("ple_layer_ids", [[1], []])
-def test_qwen4_exp_rejects_pipeline_parallel_only_with_ple(ple_layer_ids) -> None:
-    """PLE needs raw input_ids, which non-first pipeline ranks never see. The
-    rest of the architecture is PP-capable, so the refusal must be conditional
diff -- vllm/models/qwen4_exp/amd/model.py
@@ -59,6 +59,7 @@
+    PPMissingLayer,
@@ -426,7 +427,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)
+        self.embed_tokens: VocabParallelEmbedding | PPMissingLayer
+        if get_pp_group().is_first_rank:
+            self.embed_tokens = VocabParallelEmbedding(
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -60,6 +60,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_config.py` modified +0/-26
  - runtime: `vllm/models/qwen4_exp/amd/model.py` modified +17/-6; `vllm/models/qwen4_exp/nvidia/model.py` modified +17/-6; `vllm/models/qwen4_exp/amd/model_state.py` modified +0/-8; `vllm/models/qwen4_exp/nvidia/model_state.py` modified +0/-8; `vllm/models/qwen4_exp/amd/mtp.py` modified +3/-1; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60490 - [Bugfix][Qwen4Exp] Reserve QSA indexer prefill workspace during memory profiling

- Link: https://github.com/vllm-project/vllm/pull/60490
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `90309f6b742c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +28/-1, 58 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/qsa.py` modified +28/-1 (29 lines); hunks: -11,8 +11,9; -37,6 +38,7; symbols: Qwen4ExpQSAQKVIndexerLinear, _run_qsa, touching `Qwen4ExpQSAQKVIndexerLinear, _run_qsa`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +28/-1 (29 lines); hunks: -11,8 +11,9; -37,6 +38,7; symbols: Qwen4ExpQSAQKVIndexerLinear, _run_qsa
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -11,8 +11,9 @@
+import vllm.envs as envs
-from vllm.config import VllmConfig
+from vllm.config import VllmConfig, get_current_vllm_config_or_none
@@ -37,6 +38,7 @@
+from vllm.utils.math_utils import cdiv
@@ -62,6 +64,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/qsa.py` modified +28/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62318 - [Bugfix][Model] Qwen3.8-Flash-Next: load checkpoints with quantized q/k/v and a BF16 QSA indexer

- Link: https://github.com/vllm-project/vllm/pull/62318
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `a91a1d06b72a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +37/-15, 101 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_config.py` modified +23/-0 (23 lines); hunks: -11,10 +11,17; -287,3 +294,19 @@ def test_qwen4_exp_model_state_prepares_stable_dummy_ngram_...; symbols: test_qwen4_exp_model_state_prepares_stable_dummy_ngram_inputs, test_qkv_proj_mapping_allows_bf16_indexer, touching `test_qwen4_exp_model_state_prepares_stable_dummy_ngram_inputs, test_qkv_proj_mapping_allows_bf16_indexer`; `vllm/models/qwen4_exp/nvidia/model.py` modified +4/-13 (17 lines); hunks: -693,8 +693,11 @@ class Qwen4ExpForCausalLM(; -713,12 +716,6 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM, __init__, get_model_state_cls, touching `Qwen4ExpForCausalLM, __init__, get_model_state_cls`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +10/-2 (12 lines); hunks: -505,13 +505,21 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/qwen4_exp/test_config.py` modified +23/-0 (23 lines); hunks: -11,10 +11,17; -287,3 +294,19 @@ def test_qwen4_exp_model_state_prepares_stable_dummy_ngram_...; symbols: test_qwen4_exp_model_state_prepares_stable_dummy_ngram_inputs, test_qkv_proj_mapping_allows_bf16_indexer
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +4/-13 (17 lines); hunks: -693,8 +693,11 @@ class Qwen4ExpForCausalLM(; -713,12 +716,6 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM, __init__, get_model_state_cls
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +10/-2 (12 lines); hunks: -505,13 +505,21 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_config.py
@@ -11,10 +11,17 @@
+from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
+    should_ignore_layer,
+)
+from vllm.models.qwen4_exp.nvidia.model import (
+    Qwen4ExpForCausalLM,
+    Qwen4ExpForConditionalGeneration,
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -693,8 +693,11 @@ class Qwen4ExpForCausalLM(
+    # The QSA indexer is not listed: quant configs read this mapping before the
+    # model is built, and `Qwen4ExpQSAAttention` fuses `indexer.index_qk_proj`
+    # into `qkv_proj` only when it is quantized like q/k/v.
-        "qkv_proj": ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"],
+        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
@@ -713,12 +716,6 @@ class Qwen4ExpForCausalLM(
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -505,13 +505,21 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_config.py` modified +23/-0
  - runtime: `vllm/models/qwen4_exp/nvidia/model.py` modified +4/-13; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +10/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61529 - [ROCm][Qwen4Exp] Enable fp8 KV and indexer caches on the AMD QSA path

- Link: https://github.com/vllm-project/vllm/pull/61529
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_amd.py`, `tests/models/qwen4_exp/test_qsa_prepare_amd.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`, `vllm/models/qwen4_exp/amd/ops/qsa_prepare.py` and 7 files; associated commits `45fd60d4d556`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +338/-53, 731 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/qsa.py` modified +115/-14 (129 lines); hunks: -25,6 +25,7; -58,7 +59,7; symbols: __init__, Qwen4ExpQSAFlashAttentionBackend, supports_kv_cache_dtype, supports_combination, touching `__init__, Qwen4ExpQSAFlashAttentionBackend, supports_kv_cache_dtype`; `tests/models/qwen4_exp/test_qsa_prepare_amd.py` modified +95/-17 (112 lines); hunks: -77,15 +77,17 @@ def assert_fp8_within_one_ulp(actual: torch.Tensor, expected...; -103,8 +105,8 @@ def _make_main_inputs(num_tokens: int) -> dict:; symbols: assert_fp8_within_one_ulp, _make_main_inputs, _check_main_outputs, touching `assert_fp8_within_one_ulp, _make_main_inputs, _check_main_outputs`; `tests/models/qwen4_exp/test_qsa_amd.py` modified +45/-4 (49 lines); hunks: -132,6 +132,7 @@ def _make_attn(*, use_fused: bool) -> SimpleNamespace:; -154,6 +155,7 @@ def _make_indexer(; symbols: _make_attn, _make_indexer, expand_qsa_block_indices, test_qsa_sparse_paged_attention_matches_reference, touching `_make_attn, _make_indexer, expand_qsa_block_indices`; `vllm/models/qwen4_exp/amd/indexer_qsa.py` modified +30/-3 (33 lines); hunks: -16,6 +16,7; -131,6 +132,19 @@ def __init__(; symbols: __init__, project_qk, normalize_compressed_keys, _fused_prepare, touching `__init__, project_qk, normalize_compressed_keys`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/qsa.py` modified +115/-14 (129 lines); hunks: -25,6 +25,7; -58,7 +59,7; symbols: __init__, Qwen4ExpQSAFlashAttentionBackend, supports_kv_cache_dtype, supports_combination
  - `tests/models/qwen4_exp/test_qsa_prepare_amd.py` modified +95/-17 (112 lines); hunks: -77,15 +77,17 @@ def assert_fp8_within_one_ulp(actual: torch.Tensor, expected...; -103,8 +105,8 @@ def _make_main_inputs(num_tokens: int) -> dict:; symbols: assert_fp8_within_one_ulp, _make_main_inputs, _check_main_outputs
  - `tests/models/qwen4_exp/test_qsa_amd.py` modified +45/-4 (49 lines); hunks: -132,6 +132,7 @@ def _make_attn(*, use_fused: bool) -> SimpleNamespace:; -154,6 +155,7 @@ def _make_indexer(; symbols: _make_attn, _make_indexer, expand_qsa_block_indices, test_qsa_sparse_paged_attention_matches_reference
  - `vllm/models/qwen4_exp/amd/indexer_qsa.py` modified +30/-3 (33 lines); hunks: -16,6 +16,7; -131,6 +132,19 @@ def __init__(; symbols: __init__, project_qk, normalize_compressed_keys, _fused_prepare
  - `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +17/-2 (19 lines); hunks: -220,6 +220,7 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; -292,6 +293,14 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, qsa_sparse_paged_attention
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/qsa.py
@@ -25,6 +25,7 @@
+from vllm.platforms.interface import DeviceCapability
@@ -58,7 +59,7 @@
-from ..common.qsa_cache import QSAForwardMetadata
+from ..common.qsa_cache import QSAForwardMetadata, qsa_kv_cache_dtype
@@ -112,7 +113,13 @@ def __init__(
-_QSA_CACHE_DTYPES: tuple[CacheDType, ...] = ("auto", "bfloat16", *_OCTAVE_CACHE_DTYPES)
diff -- tests/models/qwen4_exp/test_qsa_prepare_amd.py
@@ -77,15 +77,17 @@ def assert_fp8_within_one_ulp(actual: torch.Tensor, expected: torch.Tensor) -> N
-def _make_main_inputs(num_tokens: int) -> dict:
-    """Random main-attention arguments with a paged BF16 cache in vLLM's layout."""
+def _make_main_inputs(num_tokens: int, main_fp8: bool = False) -> dict:
+    """Random main-attention arguments with a paged cache in vLLM's layout."""
+    # FP8 configs store e4m3 codes in the platform's native flavor
+    # (FNUZ on MI300/MI325, OCP elsewhere), matching the production views.
diff -- tests/models/qwen4_exp/test_qsa_amd.py
@@ -132,6 +132,7 @@ def _make_attn(*, use_fused: bool) -> SimpleNamespace:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/qsa.py` modified +115/-14; `vllm/models/qwen4_exp/amd/indexer_qsa.py` modified +30/-3; `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +17/-2; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +2/-10; `vllm/models/qwen4_exp/amd/ops/qsa_prepare.py` modified +1/-1
  - tests: `tests/models/qwen4_exp/test_qsa_prepare_amd.py` modified +95/-17; `tests/models/qwen4_exp/test_qsa_amd.py` modified +45/-4; `tests/models/qwen4_exp/test_qsa_reference.py` modified +4/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_prepare_amd.py`, `tests/models/qwen4_exp/test_qsa_amd.py`, `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64110 - [Qwen4Exp] Remove FlashAttention dependency and standardize QSA naming

- Link: https://github.com/vllm-project/vllm/pull/64110
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_amd.py`, `tests/models/qwen4_exp/test_qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_prepare_amd.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` and 11 files; associated commits `d492ee786266`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +265/-370, 1359 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/qsa.py` modified +54/-133 (187 lines); hunks: -10,6 +10,7; -25,7 +26,6; symbols: _octave_mid_o_capacity, Qwen4ExpQSAMetadataBuilder, Qwen4ExpROCmQSAMetadataBuilder, __init__, touching `_octave_mid_o_capacity, Qwen4ExpQSAMetadataBuilder, Qwen4ExpROCmQSAMetadataBuilder`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +53/-114 (167 lines); hunks: -12,6 +12,7; -36,34 +37,27; symbols: Qwen4ExpQSAQKVIndexerLinear, remap_shards, Qwen4ExpQSAMetadataBuilder, Qwen4ExpQSAFlashAttentionBackend, touching `Qwen4ExpQSAQKVIndexerLinear, remap_shards, Qwen4ExpQSAMetadataBuilder`; `vllm/models/qwen4_exp/common/qsa.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder, __init__, build, touching `Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder, __init__`; `vllm/models/qwen4_exp/common/qsa_indexer.py` renamed +32/-26 (58 lines); hunks: -1,6 +1,6; -399,7 +399,7 @@ def build_qsa_metadata_triton(; symbols: build_qsa_metadata_triton, _build_qsa_metadata_torch, QSAForwardMetadata, QSAIndexerMetadata, touching `build_qsa_metadata_triton, _build_qsa_metadata_torch, QSAForwardMetadata`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/qsa.py` modified +54/-133 (187 lines); hunks: -10,6 +10,7; -25,7 +26,6; symbols: _octave_mid_o_capacity, Qwen4ExpQSAMetadataBuilder, Qwen4ExpROCmQSAMetadataBuilder, __init__
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +53/-114 (167 lines); hunks: -12,6 +12,7; -36,34 +37,27; symbols: Qwen4ExpQSAQKVIndexerLinear, remap_shards, Qwen4ExpQSAMetadataBuilder, Qwen4ExpQSAFlashAttentionBackend
  - `vllm/models/qwen4_exp/common/qsa.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder, __init__, build
  - `vllm/models/qwen4_exp/common/qsa_indexer.py` renamed +32/-26 (58 lines); hunks: -1,6 +1,6; -399,7 +399,7 @@ def build_qsa_metadata_triton(; symbols: build_qsa_metadata_triton, _build_qsa_metadata_torch, QSAForwardMetadata, QSAIndexerMetadata
  - `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` renamed +10/-32 (42 lines); hunks: -15,10 +15,10; -88,7 +88,7 @@ def _supports_fused_pre_indexer(; symbols: _supports_fused_pre_indexer, QSAIndexer, __init__, packed_output_width
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/qsa.py
@@ -10,6 +10,7 @@
+from vllm import _custom_ops as ops
@@ -25,7 +26,6 @@
-from vllm.platforms.interface import DeviceCapability
@@ -36,17 +36,10 @@
-    AttentionCGSupport,
+    AttentionImplBase,
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -12,6 +12,7 @@
+from vllm import _custom_ops as ops
@@ -36,34 +37,27 @@
-from vllm.platforms.interface import DeviceCapability
-    AttentionCGSupport,
+    AttentionImplBase,
-from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available
diff -- vllm/models/qwen4_exp/common/qsa.py
@@ -0,0 +1,67 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/qsa.py` modified +54/-133; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +53/-114; `vllm/models/qwen4_exp/common/qsa.py` added +67/-0; `vllm/models/qwen4_exp/common/qsa_indexer.py` renamed +32/-26; `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` renamed +10/-32; `vllm/models/qwen4_exp/amd/qsa_indexer.py` renamed +13/-19
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +20/-20; `tests/models/qwen4_exp/test_qsa_amd.py` modified +11/-21
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`, `tests/models/qwen4_exp/test_qsa_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59958 - [Qwen4Exp] PLE disk offload

- Link: https://github.com/vllm-project/vllm/pull/59958
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/model_state.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`; associated commits `b44a48cef1c0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +598/-23, 862 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +257/-7 (264 lines); hunks: -1,7 +1,9; -17,6 +19,7; symbols: _maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__, allocate_embedding_weight, touching `_maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__`; `tests/models/qwen4_exp/test_ple.py` modified +190/-0 (190 lines); hunks: -2,20 +2,26; -48,14 +54,17; symbols: test_ple_fp8_embedding_supports_mixed_precision_config, _save_ple_checkpoint, _make_ple_from_checkpoint, test_disk_offload_matches_resident_table_under_graph_replay, touching `test_ple_fp8_embedding_supports_mixed_precision_config, _save_ple_checkpoint, _make_ple_from_checkpoint`; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +43/-13 (56 lines); hunks: -159,6 +159,10 @@ def _select_embeddings(; -282,6 +286,11 @@ def lookup_from_pinned(; symbols: _select_embeddings, bind_file_shards, start_prefetch, lookup_from_pinned, touching `_select_embeddings, bind_file_shards, start_prefetch`; `vllm/models/qwen4_exp/nvidia/model_state.py` modified +21/-1 (22 lines); hunks: -13,6 +13,12; -55,6 +61,12 @@ def __init__(; symbols: Qwen4ExpModelState, __init__, _prepare_ngram_context, prepare_inputs, touching `Qwen4ExpModelState, __init__, _prepare_ngram_context`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +257/-7 (264 lines); hunks: -1,7 +1,9; -17,6 +19,7; symbols: _maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__, allocate_embedding_weight
  - `tests/models/qwen4_exp/test_ple.py` modified +190/-0 (190 lines); hunks: -2,20 +2,26; -48,14 +54,17; symbols: test_ple_fp8_embedding_supports_mixed_precision_config, _save_ple_checkpoint, _make_ple_from_checkpoint, test_disk_offload_matches_resident_table_under_graph_replay
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +43/-13 (56 lines); hunks: -159,6 +159,10 @@ def _select_embeddings(; -282,6 +286,11 @@ def lookup_from_pinned(; symbols: _select_embeddings, bind_file_shards, start_prefetch, lookup_from_pinned
  - `vllm/models/qwen4_exp/nvidia/model_state.py` modified +21/-1 (22 lines); hunks: -13,6 +13,12; -55,6 +61,12 @@ def __init__(; symbols: Qwen4ExpModelState, __init__, _prepare_ngram_context, prepare_inputs
  - `tests/models/qwen4_exp/test_config.py` modified +1/-0 (1 lines); hunks: -197,6 +197,7 @@ def test_qwen4_exp_model_state_prepares_ngram_context() -> N...; symbols: test_qwen4_exp_model_state_prepares_ngram_context
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -1,7 +1,9 @@
-"""Qwen4Exp n-gram embeddings with device and pinned-host storage."""
+"""Qwen4Exp n-gram embeddings with device, pinned-host and disk storage."""
+import mmap
+import os
@@ -17,6 +19,7 @@
+from vllm.utils.gpu_sync_debug import gpu_sync_allowed
diff -- tests/models/qwen4_exp/test_ple.py
@@ -2,20 +2,26 @@
+import os
+from pathlib import Path
+from safetensors import safe_open
+from safetensors.torch import save_file
+import vllm.models.qwen4_exp.nvidia.ngram_embedding as nvidia_ngram_embedding_module
+import vllm.utils.gpu_sync_debug as gpu_sync_debug
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -159,6 +159,10 @@ def _select_embeddings(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +257/-7; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +43/-13; `vllm/models/qwen4_exp/nvidia/model_state.py` modified +21/-1
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +190/-0; `tests/models/qwen4_exp/test_config.py` modified +1/-0; `tests/test_config.py` modified +37/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_config.py`, `tests/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64820 - [Kernel] Qwen4Exp: compute HyperConnection and PLE gate row offsets in int64

- Link: https://github.com/vllm-project/vllm/pull/64820
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/ops/hc.py`, `vllm/models/qwen4_exp/common/ops/ple.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `58f245c69dd3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +11/-11, 99 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/ops/hc.py` modified +5/-5 (10 lines); hunks: -27,7 +27,7 @@ def _grouped_gemma_rmsnorm_kernel(; -90,7 +90,7 @@ def _hc_silu_kernel(; symbols: _grouped_gemma_rmsnorm_kernel, _hc_silu_kernel, _hc_gate_mix_kernel, _hc_combine_kernel, touching `_grouped_gemma_rmsnorm_kernel, _hc_silu_kernel, _hc_gate_mix_kernel`; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +5/-5 (10 lines); hunks: -26,7 +26,7 @@ def _grouped_gemma_rmsnorm_kernel(; -89,7 +89,7 @@ def _hc_silu_kernel(; symbols: _grouped_gemma_rmsnorm_kernel, _hc_silu_kernel, _hc_gate_mix_kernel, _hc_combine_kernel, touching `_grouped_gemma_rmsnorm_kernel, _hc_silu_kernel, _hc_gate_mix_kernel`; `vllm/models/qwen4_exp/common/ops/ple.py` modified +1/-1 (2 lines); hunks: -199,7 +199,7 @@ def _ple_gate_kernel(; symbols: _ple_gate_kernel, touching `_ple_gate_kernel`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/ops/hc.py` modified +5/-5 (10 lines); hunks: -27,7 +27,7 @@ def _grouped_gemma_rmsnorm_kernel(; -90,7 +90,7 @@ def _hc_silu_kernel(; symbols: _grouped_gemma_rmsnorm_kernel, _hc_silu_kernel, _hc_gate_mix_kernel, _hc_combine_kernel
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +5/-5 (10 lines); hunks: -26,7 +26,7 @@ def _grouped_gemma_rmsnorm_kernel(; -89,7 +89,7 @@ def _hc_silu_kernel(; symbols: _grouped_gemma_rmsnorm_kernel, _hc_silu_kernel, _hc_gate_mix_kernel, _hc_combine_kernel
  - `vllm/models/qwen4_exp/common/ops/ple.py` modified +1/-1 (2 lines); hunks: -199,7 +199,7 @@ def _ple_gate_kernel(; symbols: _ple_gate_kernel
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/ops/hc.py
@@ -27,7 +27,7 @@ def _grouped_gemma_rmsnorm_kernel(
-    row = pid // NUM_GROUPS
+    row = (pid // NUM_GROUPS).to(tl.int64)
@@ -90,7 +90,7 @@ def _hc_silu_kernel(
-    row = tl.program_id(0)
+    row = tl.program_id(0).to(tl.int64)
@@ -137,7 +137,7 @@ def _hc_gate_mix_kernel(
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -26,7 +26,7 @@ def _grouped_gemma_rmsnorm_kernel(
-    row = pid // NUM_GROUPS
+    row = (pid // NUM_GROUPS).to(tl.int64)
@@ -89,7 +89,7 @@ def _hc_silu_kernel(
-    row = tl.program_id(0)
+    row = tl.program_id(0).to(tl.int64)
@@ -136,7 +136,7 @@ def _hc_gate_mix_kernel(
diff -- vllm/models/qwen4_exp/common/ops/ple.py
@@ -199,7 +199,7 @@ def _ple_gate_kernel(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/ops/hc.py` modified +5/-5; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +5/-5; `vllm/models/qwen4_exp/common/ops/ple.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/amd/ops/hc.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `vllm/models/qwen4_exp/common/ops/ple.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65619 - [Perf][Qwen4Exp] Share the QSA top-k buffer across layers

- Link: https://github.com/vllm-project/vllm/pull/65619
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `9a56d4fec6b0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +35/-15, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/model.py` modified +21/-0 (21 lines); hunks: -187,12 +187,18 @@ def __init__(; -243,10 +249,13 @@ def __init__(; symbols: __init__, get_qsa_topk_buffer_width, Qwen4ExpDecoderLayer, touching `__init__, get_qsa_topk_buffer_width, Qwen4ExpDecoderLayer`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +4/-15 (19 lines); hunks: -289,6 +289,7 @@ def __init__(; -462,21 +463,9 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +10/-0 (10 lines); hunks: -60,6 +60,7; -195,6 +196,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +21/-0 (21 lines); hunks: -187,12 +187,18 @@ def __init__(; -243,10 +249,13 @@ def __init__(; symbols: __init__, get_qsa_topk_buffer_width, Qwen4ExpDecoderLayer
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +4/-15 (19 lines); hunks: -289,6 +289,7 @@ def __init__(; -462,21 +463,9 @@ def __init__(; symbols: __init__
  - `vllm/models/qwen4_exp/nvidia/mtp.py` modified +10/-0 (10 lines); hunks: -60,6 +60,7; -195,6 +196,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -187,12 +187,18 @@ def __init__(
+def get_qsa_topk_buffer_width(config: Qwen4ExpTextConfig) -> int:
+    """Selected indices, including the open group's tail, plus a valid count."""
+    return config.indexer_budget + config.indexer_compress_ratio
+        topk_indices_buffer: torch.Tensor | None = None,
@@ -243,10 +249,13 @@ def __init__(
+                if topk_indices_buffer is None:
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -289,6 +289,7 @@ def __init__(
+        topk_indices_buffer: torch.Tensor,
@@ -462,21 +463,9 @@ def __init__(
-        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
-        # PACKED selection buffer: the trailing column holds each row's
-        # valid-entry count (written by the expand kernel) — never a token
-        # index; the sparse attention kernel reads it as its loop bound.
diff -- vllm/models/qwen4_exp/nvidia/mtp.py
@@ -60,6 +60,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/model.py` modified +21/-0; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +4/-15; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +10/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61770 - [Bugfix][ROCm][Qwen4Exp] Remap Quark layer names for the MTP draft model

- Link: https://github.com/vllm-project/vllm/pull/61770
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`; associated commits `9b34fec74490`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +72/-0, 121 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_config.py` modified +50/-0 (50 lines); hunks: -163,6 +163,56 @@ def test_qwen4_exp_mtp_remaps_mixed_precision_layer_indices...; symbols: test_qwen4_exp_mtp_remaps_mixed_precision_layer_indices, test_qwen4_exp_mtp_remaps_quark_layer_names, test_qwen4_exp_mtp_override_sets_draft_config, touching `test_qwen4_exp_mtp_remaps_mixed_precision_layer_indices, test_qwen4_exp_mtp_remaps_quark_layer_names, test_qwen4_exp_mtp_override_sets_draft_config`; `vllm/models/qwen4_exp/amd/mtp.py` modified +11/-0 (11 lines); hunks: -119,6 +119,7 @@ def _remap_mtp_weight_name(name: str) -> str | None:; -151,6 +152,15 @@ def _make_draft_vllm_config(; symbols: _remap_mtp_weight_name, _make_draft_vllm_config, __init__, touching `_remap_mtp_weight_name, _make_draft_vllm_config, __init__`; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +11/-0 (11 lines); hunks: -125,6 +125,7 @@ def _remap_mtp_weight_name(name: str) -> str | None:; -157,6 +158,15 @@ def _make_draft_vllm_config(; symbols: _remap_mtp_weight_name, _make_draft_vllm_config, __init__, touching `_remap_mtp_weight_name, _make_draft_vllm_config, __init__`.
- Code diff details:
  - `tests/models/qwen4_exp/test_config.py` modified +50/-0 (50 lines); hunks: -163,6 +163,56 @@ def test_qwen4_exp_mtp_remaps_mixed_precision_layer_indices...; symbols: test_qwen4_exp_mtp_remaps_mixed_precision_layer_indices, test_qwen4_exp_mtp_remaps_quark_layer_names, test_qwen4_exp_mtp_override_sets_draft_config
  - `vllm/models/qwen4_exp/amd/mtp.py` modified +11/-0 (11 lines); hunks: -119,6 +119,7 @@ def _remap_mtp_weight_name(name: str) -> str | None:; -151,6 +152,15 @@ def _make_draft_vllm_config(; symbols: _remap_mtp_weight_name, _make_draft_vllm_config, __init__
  - `vllm/models/qwen4_exp/nvidia/mtp.py` modified +11/-0 (11 lines); hunks: -125,6 +125,7 @@ def _remap_mtp_weight_name(name: str) -> str | None:; -157,6 +158,15 @@ def _make_draft_vllm_config(; symbols: _remap_mtp_weight_name, _make_draft_vllm_config, __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_config.py
@@ -163,6 +163,56 @@ def test_qwen4_exp_mtp_remaps_mixed_precision_layer_indices(backend: str) -> Non
+@spawn_new_process_for_each_test
+@pytest.mark.parametrize("backend", ["amd", "nvidia"])
+def test_qwen4_exp_mtp_remaps_quark_layer_names(backend: str) -> None:
+    from vllm.model_executor.layers.fused_moe import (
+        RoutedExperts,
+        UnquantizedFusedMoEMethod,
diff -- vllm/models/qwen4_exp/amd/mtp.py
@@ -119,6 +119,7 @@ def _remap_mtp_weight_name(name: str) -> str | None:
+    num_mtp_layers: int,
@@ -151,6 +152,15 @@ def _make_draft_vllm_config(
+        if draft_quant_config.get_name() == "quark":
+            draft_quant_config.apply_vllm_mapper(
+                WeightsMapper(
+                    orig_to_new_prefix={
diff -- vllm/models/qwen4_exp/nvidia/mtp.py
@@ -125,6 +125,7 @@ def _remap_mtp_weight_name(name: str) -> str | None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_config.py` modified +50/-0
  - runtime: `vllm/models/qwen4_exp/amd/mtp.py` modified +11/-0; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +11/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65692 - [Perf][Qwen4Exp] Route the PLE shard copy through copy_weight_

- Link: https://github.com/vllm-project/vllm/pull/65692
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/common/ple.py`; associated commits `4d7230955b44`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-1, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/common/ple.py` modified +2/-1 (3 lines); hunks: -9,6 +9,7; -75,7 +76,7 @@ def _copy_embedding_shard_(; symbols: _copy_embedding_shard_, weight_loader, touching `_copy_embedding_shard_, weight_loader`.
- Code diff details:
  - `vllm/models/qwen4_exp/common/ple.py` modified +2/-1 (3 lines); hunks: -9,6 +9,7; -75,7 +76,7 @@ def _copy_embedding_shard_(; symbols: _copy_embedding_shard_, weight_loader
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/common/ple.py
@@ -9,6 +9,7 @@
+from vllm.model_executor.utils import copy_weight_
@@ -75,7 +76,7 @@ def _copy_embedding_shard_(
-            target.copy_(source.to(device=target.device, dtype=target.dtype))
+            copy_weight_(target, source)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/common/ple.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/common/ple.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64898 - [Perf][Qwen4Exp] Fuse HyperConnection up projection and gate mix for long prefills

- Link: https://github.com/vllm-project/vllm/pull/64898
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `83fcf52ec34a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +688/-4, 793 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +31/-0 (31 lines); hunks: -184,6 +184,37 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; symbols: hc_gate_mix, hc_up_gate_mix_supported, hc_up_gate_mix, _hc_combine_kernel, touching `hc_gate_mix, hc_up_gate_mix_supported, hc_up_gate_mix`; `tests/models/qwen4_exp/test_hc_ops.py` modified +25/-0 (25 lines); hunks: -3,6 +3,7; -11,6 +12,7; symbols: test_grouped_gemma_rmsnorm, test_hc_down_silu_fused, test_hc_up_gate_mix, touching `test_grouped_gemma_rmsnorm, test_hc_down_silu_fused, test_hc_up_gate_mix`; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +21/-4 (25 lines); hunks: -39,11 +39,14; -133,6 +136,9 @@ def __init__(; symbols: __init__, _down_and_inject, _up_gate_mix, mix, touching `__init__, _down_and_inject, _up_gate_mix`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +31/-0 (31 lines); hunks: -184,6 +184,37 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; symbols: hc_gate_mix, hc_up_gate_mix_supported, hc_up_gate_mix, _hc_combine_kernel
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +25/-0 (25 lines); hunks: -3,6 +3,7; -11,6 +12,7; symbols: test_grouped_gemma_rmsnorm, test_hc_down_silu_fused, test_hc_up_gate_mix
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +21/-4 (25 lines); hunks: -39,11 +39,14; -133,6 +136,9 @@ def __init__(; symbols: __init__, _down_and_inject, _up_gate_mix, mix
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -184,6 +184,37 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Ten
+# On B300 the fused kernel beats the GEMM + hc_gate_mix chain from M ~ 32.
+# Decode-sized batches keep the unfused path until they are benchmarked
+# end to end with the fused kernel.
+MIN_FUSED_UP_M = 512
+def hc_up_gate_mix_supported(w_up: torch.Tensor, hc_count: int) -> bool:
+    return (
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -3,6 +3,7 @@
+import torch.nn.functional as F
@@ -11,6 +12,7 @@
+    hc_up_gate_mix,
@@ -31,6 +33,11 @@
+requires_hc_up_gate_mix = pytest.mark.skipif(
+    not current_platform.is_device_capability_family(100)
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -39,11 +39,14 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +31/-0; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +21/-4
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +25/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65812 - [Bugfix] Honor checkpoint FP8 KV scales in Qwen4Exp QSA

- Link: https://github.com/vllm-project/vllm/pull/65812
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `c2bc949186b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +8/-0, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/qsa.py` modified +4/-0 (4 lines); hunks: -536,6 +536,10 @@ def __init__(; symbols: __init__, process_weights_after_loading, get_attn_backend, touching `__init__, process_weights_after_loading, get_attn_backend`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +4/-0 (4 lines); hunks: -472,6 +472,10 @@ def __init__(; symbols: __init__, process_weights_after_loading, load_weights, touching `__init__, process_weights_after_loading, load_weights`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/qsa.py` modified +4/-0 (4 lines); hunks: -536,6 +536,10 @@ def __init__(; symbols: __init__, process_weights_after_loading, get_attn_backend
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +4/-0 (4 lines); hunks: -472,6 +472,10 @@ def __init__(; symbols: __init__, process_weights_after_loading, load_weights
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/qsa.py
@@ -536,6 +536,10 @@ def __init__(
+    def process_weights_after_loading(self) -> None:
+        self._k_scale_float = self._k_scale.item()
+        self._v_scale_float = self._v_scale.item()
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -472,6 +472,10 @@ def __init__(
+    def process_weights_after_loading(self) -> None:
+        self._k_scale_float = self._k_scale.item()
+        self._v_scale_float = self._v_scale.item()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/qsa.py` modified +4/-0; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62675 - [Bugfix][ROCm] Pad Qwen4Exp PLE n-gram inputs for piecewise CUDA graph replays

- Link: https://github.com/vllm-project/vllm/pull/62675
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/amd/model_state.py`; associated commits `c6b2d6ecbb0c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +123/-5, 176 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_config.py` modified +111/-0 (111 lines); hunks: -17,6 +17,9; -335,3 +338,111 @@ def test_qkv_proj_mapping_allows_bf16_indexer(model_cls) -...; symbols: test_qkv_proj_mapping_allows_bf16_indexer, test_qwen4_exp_model_state_pads_replayed_request_range, touching `test_qkv_proj_mapping_allows_bf16_indexer, test_qwen4_exp_model_state_pads_replayed_request_range`; `vllm/models/qwen4_exp/amd/model_state.py` modified +12/-5 (17 lines); hunks: -36,6 +36,8 @@ def __init__(; -60,8 +62,7 @@ def _prepare_ngram_context(; symbols: __init__, _prepare_ngram_context, prepare_inputs, prepare_dummy_inputs, touching `__init__, _prepare_ngram_context, prepare_inputs`.
- Code diff details:
  - `tests/models/qwen4_exp/test_config.py` modified +111/-0 (111 lines); hunks: -17,6 +17,9; -335,3 +338,111 @@ def test_qkv_proj_mapping_allows_bf16_indexer(model_cls) -...; symbols: test_qkv_proj_mapping_allows_bf16_indexer, test_qwen4_exp_model_state_pads_replayed_request_range
  - `vllm/models/qwen4_exp/amd/model_state.py` modified +12/-5 (17 lines); hunks: -36,6 +36,8 @@ def __init__(; -60,8 +62,7 @@ def _prepare_ngram_context(; symbols: __init__, _prepare_ngram_context, prepare_inputs, prepare_dummy_inputs
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_config.py
@@ -17,6 +17,9 @@
+from vllm.models.qwen4_exp.amd.model_state import (
+    Qwen4ExpModelState as AmdQwen4ExpModelState,
+)
@@ -335,3 +338,111 @@ def test_qkv_proj_mapping_allows_bf16_indexer(model_cls) -> None:
+@pytest.mark.parametrize(
+    "state_cls",
diff -- vllm/models/qwen4_exp/amd/model_state.py
@@ -36,6 +36,8 @@ def __init__(
+        # PLE runs inside captured regions, so these buffers keep a fixed shape
+        # and address as the active request count changes between replays.
@@ -60,8 +62,7 @@ def _prepare_ngram_context(
-        num_reqs_padded = input_batch.num_reqs_after_padding
-        context = self.ngram_context[:num_reqs_padded]
+        context = self.ngram_context
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_config.py` modified +111/-0
  - runtime: `vllm/models/qwen4_exp/amd/model_state.py` modified +12/-5
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66461 - [Bugfix][Qwen4Exp] Exclude the HC padding shard from the loaded-shard check

- Link: https://github.com/vllm-project/vllm/pull/66461
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; associated commits `000a53c272eb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +17/-0, 28 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_hc_ops.py` modified +15/-0 (15 lines); hunks: -180,3 +180,18 @@ def test_hc_up_gate_mix(num_tokens: int) -> None:; symbols: test_hc_up_gate_mix, test_hc_padding_shard_is_not_expected_from_checkpoints, touching `test_hc_up_gate_mix, test_hc_padding_shard_is_not_expected_from_checkpoints`; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +2/-0 (2 lines); hunks: -111,6 +111,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +15/-0 (15 lines); hunks: -180,3 +180,18 @@ def test_hc_up_gate_mix(num_tokens: int) -> None:; symbols: test_hc_up_gate_mix, test_hc_padding_shard_is_not_expected_from_checkpoints
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +2/-0 (2 lines); hunks: -111,6 +111,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -180,3 +180,18 @@ def test_hc_up_gate_mix(num_tokens: int) -> None:
+def test_hc_padding_shard_is_not_expected_from_checkpoints(dist_init) -> None:
+    """Checkpoints carry only the down and block-inject rows, not the padding."""
+    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
+    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
+    hc = GatedResidual(HyperConnectionConfig())
+    assert hc.pad_size > 0
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -111,6 +111,8 @@ def __init__(
+            # Checkpoints carry no padding rows, and their output is discarded.
+            self.input_mix_weight_down_block_inject.shard_ids = (0, 1)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +15/-0
  - runtime: `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64315 - [Model][Qwen4Exp] Run routed experts on DeepGEMM MegaMoE (MXFP8 or MXFP4)

- Link: https://github.com/vllm-project/vllm/pull/64315
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_mega_moe.py`, `vllm/models/qwen4_exp/nvidia/mega_moe.py`, `vllm/models/qwen4_exp/nvidia/model.py`; associated commits `5ea76f99bbff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +722/-11, 822 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/mega_moe.py` added +417/-0 (417 lines); hunks: -0,0 +1,417; symbols: _requantize, _checkpoint_expert_format, mega_moe_expert_formats, _CheckLoaded, touching `_requantize, _checkpoint_expert_format, mega_moe_expert_formats`; `tests/models/qwen4_exp/test_mega_moe.py` added +277/-0 (277 lines); hunks: -0,0 +1,277; symbols: _checkpoint, _names, _experts, _expected, touching `_checkpoint, _names, _experts`; `vllm/models/qwen4_exp/nvidia/model.py` modified +12/-6 (18 lines); hunks: -11,6 +11,7; -84,6 +85,7; symbols: __init__, set_moe_parameters, touching `__init__, set_moe_parameters`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/mega_moe.py` added +417/-0 (417 lines); hunks: -0,0 +1,417; symbols: _requantize, _checkpoint_expert_format, mega_moe_expert_formats, _CheckLoaded
  - `tests/models/qwen4_exp/test_mega_moe.py` added +277/-0 (277 lines); hunks: -0,0 +1,277; symbols: _checkpoint, _names, _experts, _expected
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +12/-6 (18 lines); hunks: -11,6 +11,7; -84,6 +85,7; symbols: __init__, set_moe_parameters
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/mega_moe.py
@@ -0,0 +1,417 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Qwen4Exp routed experts on DeepGEMM MegaMoE.
+Routed experts stored as MXFP8, MXFP4 or BF16 load straight into the kernel
+layout. `--quantization` / `--quantization-config` can force another MegaMoE
+format, and the experts are then requantized as they load. Block-FP8 experts,
diff -- tests/models/qwen4_exp/test_mega_moe.py
@@ -0,0 +1,277 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Correctness tests for Qwen4Exp routed experts loaded for MegaMoE."""
+from types import SimpleNamespace
+import pytest
+import torch
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -11,6 +11,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/mega_moe.py` added +417/-0; `vllm/models/qwen4_exp/nvidia/model.py` modified +12/-6
  - tests: `tests/models/qwen4_exp/test_mega_moe.py` added +277/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60390 - [Model][Core] Share the CPU-offloaded Qwen4Exp PLE table across co-located DP replicas

- Link: https://github.com/vllm-project/vllm/pull/60390
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`; associated commits `931a0d5ba4d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +129/-11, 248 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +60/-1 (61 lines); hunks: -16,7 +16,12; -49,6 +54,7; symbols: forward, Qwen4ExpPLESharedHostEmbedding, __init__, allocate_embedding_weight, touching `forward, Qwen4ExpPLESharedHostEmbedding, __init__`; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +6/-1 (7 lines); hunks: -11,7 +11,7; -29,6 +29,7; symbols: __init__, touching `__init__`; `tests/models/qwen4_exp/test_ple.py` modified +3/-1 (4 lines); hunks: -1163,7 +1163,9 @@ def _make_ple_from_checkpoint(; symbols: _make_ple_from_checkpoint, touching `_make_ple_from_checkpoint`.
- Code diff details:
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +60/-1 (61 lines); hunks: -16,7 +16,12; -49,6 +54,7; symbols: forward, Qwen4ExpPLESharedHostEmbedding, __init__, allocate_embedding_weight
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +6/-1 (7 lines); hunks: -11,7 +11,7; -29,6 +29,7; symbols: __init__
  - `tests/models/qwen4_exp/test_ple.py` modified +3/-1 (4 lines); hunks: -1163,7 +1163,9 @@ def _make_ple_from_checkpoint(; symbols: _make_ple_from_checkpoint
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -16,7 +16,12 @@
-from vllm.distributed import get_dp_group, get_etp_group, get_tp_group
+from vllm.distributed import (
+    get_dp_group,
+    get_engram_dp_group,
+    get_etp_group,
+    get_tp_group,
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -11,7 +11,7 @@
-from vllm.distributed import get_etp_group, get_tp_group
+from vllm.distributed import get_engram_dp_group, get_etp_group, get_tp_group
@@ -29,6 +29,7 @@
+    Qwen4ExpPLESharedHostEmbedding,
@@ -434,6 +435,10 @@ def __init__(
+            else Qwen4ExpPLESharedHostEmbedding
diff -- tests/models/qwen4_exp/test_ple.py
@@ -1163,7 +1163,9 @@ def _make_ple_from_checkpoint(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +60/-1; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +6/-1
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66307 - [CI][ROCm] Add AMD HC kernel tests for Qwen4 Exp and mirror the B200 HC step

- Link: https://github.com/vllm-project/vllm/pull/66307
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops_amd.py`; associated commits `e090987a3baa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +145/-0, 153 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_hc_ops_amd.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: _randn, _ref_grouped_gemma_rmsnorm, _ref_hc_combine, test_grouped_gemma_rmsnorm, touching `_randn, _ref_grouped_gemma_rmsnorm, _ref_hc_combine`.
- Code diff details:
  - `tests/models/qwen4_exp/test_hc_ops_amd.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: _randn, _ref_grouped_gemma_rmsnorm, _ref_hc_combine, test_grouped_gemma_rmsnorm
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_hc_ops_amd.py
@@ -0,0 +1,131 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Correctness tests for the AMD Qwen4Exp hyper-connection kernels."""
+import pytest
+import torch
+import torch.nn.functional as F
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_hc_ops_amd.py` added +131/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66512 - [Perf][Qwen4Exp] Faster QSA kernel for large fp8 batches on Blackwell

- Link: https://github.com/vllm-project/vllm/pull/66512
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py`; associated commits `8f2ba935a5cb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +673/-6, 762 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` added +500/-0 (500 lines); hunks: -0,0 +1,500; symbols: _is_sm100_family, _qsa_physical_slots_kernel, _e4m3_pairs_to_fp16, _qsa_sparse_paged_decode_kernel, touching `_is_sm100_family, _qsa_physical_slots_kernel, _e4m3_pairs_to_fp16`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +110/-0 (110 lines); hunks: -1,6 +1,7; -18,6 +19,7; symbols: test_qsa_sparse_paged_attention_correctness, test_qsa_fp8_kernel_correctness, test_qsa_split_selection_correctness, touching `test_qsa_sparse_paged_attention_correctness, test_qsa_fp8_kernel_correctness, test_qsa_split_selection_correctness`; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +58/-5 (63 lines); hunks: -12,6 +12,7; -660,8 +661,9 @@ def qsa_sparse_paged_attention(; symbols: qsa_sparse_paged_attention, _qsa_sparse_paged_splitk, warmup_qsa_sparse_paged_attention, touching `qsa_sparse_paged_attention, _qsa_sparse_paged_splitk, warmup_qsa_sparse_paged_attention`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` added +500/-0 (500 lines); hunks: -0,0 +1,500; symbols: _is_sm100_family, _qsa_physical_slots_kernel, _e4m3_pairs_to_fp16, _qsa_sparse_paged_decode_kernel
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +110/-0 (110 lines); hunks: -1,6 +1,7; -18,6 +19,7; symbols: test_qsa_sparse_paged_attention_correctness, test_qsa_fp8_kernel_correctness, test_qsa_split_selection_correctness
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +58/-5 (63 lines); hunks: -12,6 +12,7; -660,8 +661,9 @@ def qsa_sparse_paged_attention(; symbols: qsa_sparse_paged_attention, _qsa_sparse_paged_splitk, warmup_qsa_sparse_paged_attention
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py
@@ -0,0 +1,500 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Blackwell (sm_100/sm_103) fp8 path for large QSA sparse-attention batches.
+A slot pass translates each row's logical tokens through the page table once
+for all KV heads, then a single-pass kernel attends over the selected tokens,
+gathering K/V as int16 pairs of e4m3 codes that feed the MMAs without
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -1,6 +1,7 @@
+import itertools
@@ -18,6 +19,7 @@
+from vllm.models.qwen4_exp.nvidia.ops import qsa_fp8 as qsa_fp8_ops
@@ -1134,6 +1136,114 @@ def test_qsa_sparse_paged_attention_correctness(
+@requires_qsa_kernels
+@pytest.mark.skipif(
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -12,6 +12,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` added +500/-0; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +58/-5
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +110/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66784 - [Bugfix][Model Loader] Handle merged-linear padding for Qwen4Exp and Kimi KDA

- Link: https://github.com/vllm-project/vllm/pull/66784
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/amd/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; associated commits `f745eec5e2d9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +155/-71, 474 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_hc_ops.py` modified +5/-1 (6 lines); hunks: -190,8 +190,12 @@ def test_hc_padding_shard_is_not_expected_from_checkpoints(...; symbols: test_hc_padding_shard_is_not_expected_from_checkpoints, touching `test_hc_padding_shard_is_not_expected_from_checkpoints`; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +2/-4 (6 lines); hunks: -102,17 +102,15 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +2/-2 (4 lines); hunks: -95,8 +95,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +5/-1 (6 lines); hunks: -190,8 +190,12 @@ def test_hc_padding_shard_is_not_expected_from_checkpoints(...; symbols: test_hc_padding_shard_is_not_expected_from_checkpoints
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +2/-4 (6 lines); hunks: -102,17 +102,15 @@ def __init__(; symbols: __init__
  - `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +2/-2 (4 lines); hunks: -95,8 +95,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -190,8 +190,12 @@ def test_hc_padding_shard_is_not_expected_from_checkpoints(dist_init) -> None:
+    with torch.no_grad():
+        linear.weight.fill_(1.0)
-        weight = torch.ones(rows, hc.hyper_hidden_size)
+        weight = torch.full((rows, hc.hyper_hidden_size), 2.0)
+    assert (linear.weight[: hc.hc_lowrank + hc.hc_count] == 2).all()
+    assert not linear.weight[hc.hc_lowrank + hc.hc_count :].any()
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -102,17 +102,15 @@ def __init__(
-                [self.hc_lowrank, self.hc_count]
-                + ([self.pad_size] if self.pad_size else []),
+                [self.hc_lowrank, self.hc_count],
+                padding_size=self.pad_size,
-            # Checkpoints carry no padding rows, and their output is discarded.
-            self.input_mix_weight_down_block_inject.shard_ids = (0, 1)
diff -- vllm/models/qwen4_exp/amd/hyperconnection.py
@@ -95,8 +95,8 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +5/-1
  - runtime: `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +2/-4; `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67728 - [Perf][Qwen4Exp] Drop the defensive zero fill from the QSA output path

- Link: https://github.com/vllm-project/vllm/pull/67728
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `7a558a78654f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +8/-2, 31 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_reference.py` modified +5/-1 (6 lines); hunks: -1108,14 +1108,18 @@ def test_qsa_sparse_paged_attention_correctness(; symbols: test_qsa_sparse_paged_attention_correctness, touching `test_qsa_sparse_paged_attention_correctness`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +3/-1 (4 lines); hunks: -230,7 +230,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +5/-1 (6 lines); hunks: -1108,14 +1108,18 @@ def test_qsa_sparse_paged_attention_correctness(; symbols: test_qsa_sparse_paged_attention_correctness
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +3/-1 (4 lines); hunks: -230,7 +230,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -1108,14 +1108,18 @@ def test_qsa_sparse_paged_attention_correctness(
-    actual = qsa_ops.qsa_sparse_paged_attention(
+    actual = torch.full_like(q, torch.nan)
+    # Poisoned out buffer: the assert below fails if any actual row is left
+    # unwritten, which is what lets the caller skip zero-filling it.
+    qsa_ops.qsa_sparse_paged_attention(
+        out=actual,
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -230,7 +230,9 @@ def forward(
-        output.zero_()
+        # No zero fill: the kernel writes every actual row (empty selections
+        # included), and padding rows only feed row-wise ops, never sampled
+        # outputs — same contract as the other attention backends.
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +5/-1
  - runtime: `vllm/models/qwen4_exp/nvidia/qsa.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67725 - [Perf][Qwen4Exp] Fuse the MTP drafter's pre-FC Gemma RMSNorms into one Triton launch

- Link: https://github.com/vllm-project/vllm/pull/67725
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`; associated commits `b73354205964`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +178/-12, 260 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_config.py` modified +24/-2 (26 lines); hunks: -1,6 +1,7; -95,8 +96,20 @@ def test_qwen4_exp_mtp_returns_sample_and_multi_streams(; symbols: test_qwen4_exp_mtp_returns_sample_and_multi_streams, NormStub, __init__, gather, touching `test_qwen4_exp_mtp_returns_sample_and_multi_streams, NormStub, __init__`; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +11/-5 (16 lines); hunks: -23,6 +23,7; -317,19 +318,24 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tests/models/qwen4_exp/test_config.py` modified +24/-2 (26 lines); hunks: -1,6 +1,7; -95,8 +96,20 @@ def test_qwen4_exp_mtp_returns_sample_and_multi_streams(; symbols: test_qwen4_exp_mtp_returns_sample_and_multi_streams, NormStub, __init__, gather
  - `vllm/models/qwen4_exp/nvidia/mtp.py` modified +11/-5 (16 lines); hunks: -23,6 +23,7; -317,19 +318,24 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_config.py
@@ -1,6 +1,7 @@
+from contextlib import nullcontext
@@ -95,8 +96,20 @@ def test_qwen4_exp_mtp_returns_sample_and_multi_streams(
-    model.pre_fc_norm_embedding = torch.nn.Identity()
-    model.pre_fc_norm_hidden = torch.nn.Identity()
+    if backend == "nvidia":
+        # The nvidia forward passes the norm weights to the fused Triton
diff -- vllm/models/qwen4_exp/nvidia/mtp.py
@@ -23,6 +23,7 @@
+from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms_split
@@ -317,19 +318,24 @@ def forward(
+        # Both pre-FC norms in one launch; the hidden norm is independent of
+        # fc_embedding, so it can be hoisted above it.
+        num_tokens = hidden_states.shape[0]
+        inputs_embeds, hidden_states = fused_pre_fc_norms_split(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_config.py` modified +24/-2
  - runtime: `vllm/models/qwen4_exp/nvidia/mtp.py` modified +11/-5
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62590 - [ROCm][Perf][Qwen4Exp] Tune sparse GQA prefill profile on gfx942 and gfx950

- Link: https://github.com/vllm-project/vllm/pull/62590
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`; associated commits `c4183d9a81e6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +15/-0, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +10/-0 (10 lines); hunks: -891,6 +891,16 @@ def qsa_sparse_paged_attention(; symbols: qsa_sparse_paged_attention, touching `qsa_sparse_paged_attention`; `tests/models/qwen4_exp/test_qsa_amd.py` modified +5/-0 (5 lines); hunks: -403,11 +403,16 @@ def expand_qsa_block_indices(*args) -> None:; symbols: expand_qsa_block_indices, test_qsa_sparse_paged_attention_matches_reference, touching `expand_qsa_block_indices, test_qsa_sparse_paged_attention_matches_reference`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +10/-0 (10 lines); hunks: -891,6 +891,16 @@ def qsa_sparse_paged_attention(; symbols: qsa_sparse_paged_attention
  - `tests/models/qwen4_exp/test_qsa_amd.py` modified +5/-0 (5 lines); hunks: -403,11 +403,16 @@ def expand_qsa_block_indices(*args) -> None:; symbols: expand_qsa_block_indices, test_qsa_sparse_paged_attention_matches_reference
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/ops/qsa.py
@@ -891,6 +891,16 @@ def qsa_sparse_paged_attention(
+        from vllm.platforms.rocm import get_cdna_version
+        # One warp per program is faster on CDNA3 and CDNA4, except BF16
+        # K/V with BLOCK_M >= 16 on CDNA3, where BLOCK_N=32 is faster
+        # (BLOCK_N=32 with one warp faults there).
+        cdna_version = get_cdna_version()
+        if cdna_version == 3 and block_m >= 16 and not is_fp8:
diff -- tests/models/qwen4_exp/test_qsa_amd.py
@@ -403,11 +403,16 @@ def expand_qsa_block_indices(*args) -> None:
+        # The _split1 cases exceed 512 programs (rows x KV heads) and run the
+        # per-CDNA-version profile.
+        pytest.param(257, 24, 2, 1792, id="tp1_split1"),
+        pytest.param(513, 12, 1, 1792, id="tp2_split1"),
+        pytest.param(513, 3, 1, 1024, id="tp8_split1"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +10/-0
  - tests: `tests/models/qwen4_exp/test_qsa_amd.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67741 - [Perf][Qwen4Exp] QSA top-k: default to FlashInfer gvr_2 on SM100

- Link: https://github.com/vllm-project/vllm/pull/67741
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`, `vllm/models/qwen4_exp/nvidia/qsa_indexer.py`; associated commits `c2d218ee3057`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +209/-15, 392 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +133/-7 (140 lines); hunks: -10,6 +10,7; -474,23 +475,142 @@ def expand_qsa_block_indices(; symbols: expand_qsa_block_indices, qsa_prefill_logits_width, use_gvr2_topk, warmup_gvr2_topk, touching `expand_qsa_block_indices, qsa_prefill_logits_width, use_gvr2_topk`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +28/-8 (36 lines); hunks: -835,35 +835,52 @@ def test_qsa_decode_selection_correctness(; -881,6 +898,7 @@ def test_qsa_prefill_selection_correctness(; symbols: test_qsa_decode_selection_correctness, test_qsa_prefill_selection_correctness, test_qsa_split_selection_correctness, test_qsa_selection_handles_no_complete_compressed_blocks, touching `test_qsa_decode_selection_correctness, test_qsa_prefill_selection_correctness, test_qsa_split_selection_correctness`; `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +30/-0 (30 lines); hunks: -43,6 +43,9 @@ def block_table_for(prefix: str) -> torch.Tensor:; -59,6 +62,33 @@ def block_table_for(prefix: str) -> torch.Tensor:; symbols: block_table_for, touching `block_table_for`; `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +17/-0 (17 lines); hunks: -117,6 +117,21 @@ def __init__(; -416,6 +431,7 @@ def forward(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +133/-7 (140 lines); hunks: -10,6 +10,7; -474,23 +475,142 @@ def expand_qsa_block_indices(; symbols: expand_qsa_block_indices, qsa_prefill_logits_width, use_gvr2_topk, warmup_gvr2_topk
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +28/-8 (36 lines); hunks: -835,35 +835,52 @@ def test_qsa_decode_selection_correctness(; -881,6 +898,7 @@ def test_qsa_prefill_selection_correctness(; symbols: test_qsa_decode_selection_correctness, test_qsa_prefill_selection_correctness, test_qsa_split_selection_correctness, test_qsa_selection_handles_no_complete_compressed_blocks
  - `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +30/-0 (30 lines); hunks: -43,6 +43,9 @@ def block_table_for(prefix: str) -> torch.Tensor:; -59,6 +62,33 @@ def block_table_for(prefix: str) -> torch.Tensor:; symbols: block_table_for
  - `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +17/-0 (17 lines); hunks: -117,6 +117,21 @@ def __init__(; -416,6 +431,7 @@ def forward(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
@@ -10,6 +10,7 @@
+from vllm.utils.flashinfer import has_flashinfer_topk_varlen_gvr2
@@ -474,23 +475,142 @@ def expand_qsa_block_indices(
+def qsa_prefill_logits_width(
+    max_seq_len: int, compress_ratio: int, max_columns: int
+) -> int:
+    """Compressed columns any prefill row can score, rounded up to 64 for
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -835,35 +835,52 @@ def test_qsa_decode_selection_correctness(
+@pytest.mark.parametrize(
+    ("query_lens", "sequence_lens"),
+    [
+        ([3, 33], [5120, 4224]),
+        ([1030, 64], [5120, 4224]),
+        ([1030, 64], [140_000, 139_264]),
diff -- vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py
@@ -43,6 +43,9 @@ def block_table_for(prefix: str) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +133/-7; `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +30/-0; `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +17/-0
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +28/-8
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68154 - [Perf][Qwen4Exp] Raster the fused HC up+gate mix tiles N-fastest

- Link: https://github.com/vllm-project/vllm/pull/68154
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`; associated commits `22e08e286468`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +14/-13, 74 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_hc_ops.py` modified +2/-2 (4 lines); hunks: -165,8 +165,8 @@ def test_hc_down_silu_fused(num_tokens: int) -> None:; symbols: test_hc_down_silu_fused, test_hc_up_gate_mix, touching `test_hc_down_silu_fused, test_hc_up_gate_mix`.
- Code diff details:
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +2/-2 (4 lines); hunks: -165,8 +165,8 @@ def test_hc_down_silu_fused(num_tokens: int) -> None:; symbols: test_hc_down_silu_fused, test_hc_up_gate_mix
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -165,8 +165,8 @@ def test_hc_down_silu_fused(num_tokens: int) -> None:
-# 1 and 1023 use the single-CTA configuration, 4097 the CTA-pair one.
-@pytest.mark.parametrize("num_tokens", [1, 1023, 4097])
+# 1, 1023 and 1599 use the single-CTA configuration, 1600 and 4097 the pair.
+@pytest.mark.parametrize("num_tokens", [1, 1023, 1599, 1600, 4097])
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66791 - [Perf][Qwen4Exp] Fuse HyperConnection up projection and gate mix on SM90

- Link: https://github.com/vllm-project/vllm/pull/66791
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `e1dceabda959`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +121/-12, 165 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +111/-7 (118 lines); hunks: -190,10 +190,92 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_co...; -203,13 +285,35 @@ def hc_up_gate_mix_supported(w_up: torch.Tensor, hc_count:...; symbols: hc_gate_mix, _hc_up_gate_mix_sm90_kernel, hc_up_gate_mix_supported, hc_up_gate_mix, touching `hc_gate_mix, _hc_up_gate_mix_sm90_kernel, hc_up_gate_mix_supported`; `tests/models/qwen4_exp/test_hc_ops.py` modified +10/-5 (15 lines); hunks: -34,9 +34,14; -165,8 +170,8 @@ def test_hc_down_silu_fused(num_tokens: int) -> None:; symbols: test_hc_down_silu_fused, test_hc_up_gate_mix, touching `test_hc_down_silu_fused, test_hc_up_gate_mix`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +111/-7 (118 lines); hunks: -190,10 +190,92 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_co...; -203,13 +285,35 @@ def hc_up_gate_mix_supported(w_up: torch.Tensor, hc_count:...; symbols: hc_gate_mix, _hc_up_gate_mix_sm90_kernel, hc_up_gate_mix_supported, hc_up_gate_mix
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +10/-5 (15 lines); hunks: -34,9 +34,14; -165,8 +170,8 @@ def test_hc_down_silu_fused(num_tokens: int) -> None:; symbols: test_hc_down_silu_fused, test_hc_up_gate_mix
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -190,10 +190,92 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Ten
+@triton.jit(do_not_specialize=["num_tokens"])
+def _hc_up_gate_mix_sm90_kernel(
+    lowrank,
+    weight,
+    xn,
+    output,
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -34,9 +34,14 @@
-    not current_platform.is_device_capability_family(100)
-    or not hasattr(torch.ops._C, "qwen4_exp_hc_up_gate_mix"),
-    reason="fused HC up+gate mix requires an SM100-family build",
+    not (
+        current_platform.is_device_capability(90)
+        or (
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +111/-7
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +10/-5
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68574 - [ROCm][Perf][Qwen4Exp] Export PLE short-conv prefill checkpoints on ROCm

- Link: https://github.com/vllm-project/vllm/pull/68574
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/amd/ple_layer.py`; associated commits `309ef692859a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +46/-3, 92 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/ple_layer.py` modified +37/-1 (38 lines); hunks: -13,7 +13,14; -443,6 +450,10 @@ def __init__(; symbols: __init__, get_state_shape, get_prefill_checkpoint_alignment, get_kv_cache_checkpoint_alignment, touching `__init__, get_state_shape, get_prefill_checkpoint_alignment`; `tests/models/qwen4_exp/test_ple.py` modified +9/-2 (11 lines); hunks: -2405,8 +2405,15 @@ def test_fused_conv_correctness(; -2416,7 +2423,7 @@ def test_prefill_exports_conv_window_at_checkpoint(; symbols: test_fused_conv_correctness, test_prefill_exports_conv_window_at_checkpoint, touching `test_fused_conv_correctness, test_prefill_exports_conv_window_at_checkpoint`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/ple_layer.py` modified +37/-1 (38 lines); hunks: -13,7 +13,14; -443,6 +450,10 @@ def __init__(; symbols: __init__, get_state_shape, get_prefill_checkpoint_alignment, get_kv_cache_checkpoint_alignment
  - `tests/models/qwen4_exp/test_ple.py` modified +9/-2 (11 lines); hunks: -2405,8 +2405,15 @@ def test_fused_conv_correctness(; -2416,7 +2423,7 @@ def test_prefill_exports_conv_window_at_checkpoint(; symbols: test_fused_conv_correctness, test_prefill_exports_conv_window_at_checkpoint
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/ple_layer.py
@@ -13,7 +13,14 @@
-from vllm.model_executor.layers.mamba.abstract import MambaBase
+from vllm.model_executor.layers.mamba.abstract import (
+    MambaBase,
+    get_mamba_prefill_checkpoint_alignment,
+    get_mamba_prefill_checkpoint_grid,
+)
diff -- tests/models/qwen4_exp/test_ple.py
@@ -2405,8 +2405,15 @@ def test_fused_conv_correctness(
+@pytest.mark.parametrize(
+    "layer_cls",
+    [
+        pytest.param(Qwen4ExpPLELayer, id="nvidia"),
+        pytest.param(Qwen4ExpPLELayerAMD, id="amd"),
+    ],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/ple_layer.py` modified +37/-1
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +9/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62589 - [ROCm][Perf][Qwen4Exp] Tile QSA indexer scoring and skip invisible columns

- Link: https://github.com/vllm-project/vllm/pull/62589
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`, `vllm/models/qwen4_exp/amd/qsa_indexer.py`; associated commits `9b088c6667cb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +313/-8, 423 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +199/-8 (207 lines); hunks: -10,10 +10,14; -44,6 +48,134 @@ def _qsa_mqa_paged_kernel(; symbols: _qsa_mqa_paged_kernel, _qsa_mqa_paged_rows_kernel, qsa_mqa_paged, touching `_qsa_mqa_paged_kernel, _qsa_mqa_paged_rows_kernel, qsa_mqa_paged`; `tests/models/qwen4_exp/test_qsa_amd.py` modified +111/-0 (111 lines); hunks: -398,6 +398,117 @@ def expand_qsa_block_indices(*args) -> None:; symbols: expand_qsa_block_indices, _qsa_mqa_paged_reference, _indexer_tensor, _KernelSpy, touching `expand_qsa_block_indices, _qsa_mqa_paged_reference, _indexer_tensor`; `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +3/-0 (3 lines); hunks: -367,6 +367,9 @@ def _select(; symbols: _select, forward, touching `_select, forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +199/-8 (207 lines); hunks: -10,10 +10,14; -44,6 +48,134 @@ def _qsa_mqa_paged_kernel(; symbols: _qsa_mqa_paged_kernel, _qsa_mqa_paged_rows_kernel, qsa_mqa_paged
  - `tests/models/qwen4_exp/test_qsa_amd.py` modified +111/-0 (111 lines); hunks: -398,6 +398,117 @@ def expand_qsa_block_indices(*args) -> None:; symbols: expand_qsa_block_indices, _qsa_mqa_paged_reference, _indexer_tensor, _KernelSpy
  - `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +3/-0 (3 lines); hunks: -367,6 +367,9 @@ def _select(; symbols: _select, forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/ops/qsa.py
@@ -10,10 +10,14 @@
+from vllm.platforms.rocm import get_cdna_version
+# Up to this many single-row decode requests, scoring row by row beats the
+# tiled kernel on gfx942. Measured against the tiled kernel on MI325X.
+_QSA_ROWS_KERNEL_MAX_ROWS = 32
@@ -44,6 +48,134 @@ def _qsa_mqa_paged_kernel(
+    BLOCK_M: tl.constexpr,
diff -- tests/models/qwen4_exp/test_qsa_amd.py
@@ -398,6 +398,117 @@ def expand_qsa_block_indices(*args) -> None:
+def _qsa_mqa_paged_reference(
+    q: torch.Tensor,
+    k_cache: torch.Tensor,
+    page_table: torch.Tensor,
+    token_to_req: torch.Tensor,
+    visible_lengths: torch.Tensor,
diff -- vllm/models/qwen4_exp/amd/qsa_indexer.py
@@ -367,6 +367,9 @@ def _select(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +199/-8; `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +3/-0
  - tests: `tests/models/qwen4_exp/test_qsa_amd.py` modified +111/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68842 - [Perf][Qwen4Exp] QSA: sm_100 split-K launch configs for small batches

- Link: https://github.com/vllm-project/vllm/pull/68842
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/ops/qsa.py`; associated commits `efffc2a0bccb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +38/-1, 67 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +38/-1 (39 lines); hunks: -70,6 +70,12 @@ def _is_sm90() -> bool:; -583,6 +589,32 @@ def _select_sm90_config(; symbols: _is_sm90, _is_sm100, _qsa_sparse_paged_gqa_splitk_kernel, _select_sm90_config, touching `_is_sm90, _is_sm100, _qsa_sparse_paged_gqa_splitk_kernel`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +38/-1 (39 lines); hunks: -70,6 +70,12 @@ def _is_sm90() -> bool:; -583,6 +589,32 @@ def _select_sm90_config(; symbols: _is_sm90, _is_sm100, _qsa_sparse_paged_gqa_splitk_kernel, _select_sm90_config
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -70,6 +70,12 @@ def _is_sm90() -> bool:
+@lru_cache(maxsize=1)
+def _is_sm100() -> bool:
+    """True on sm_100 (B200/GB200): selects the sm_100 tuning table."""
+    return current_platform.get_device_capability() == (10, 0)
@@ -583,6 +589,32 @@ def _select_sm90_config(
+def _select_sm100_config(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +38/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/ops/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59442 - [ROCm][Perf][Qwen4Exp] Dispatch HC combine_and_mix to the AITER FlyDSL two-stage kernel on gfx942 and gfx950

- Link: https://github.com/vllm-project/vllm/pull/59442
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops_amd.py`, `vllm/models/qwen4_exp/amd/hyperconnection.py`; associated commits `4d92bb632424`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +427/-0, 512 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_hc_ops_amd.py` modified +186/-0 (186 lines); hunks: -6,6 +6,9; -129,3 +132,186 @@ def test_hc_combine_norm(num_tokens: int, norm_size: int)...; symbols: test_hc_combine_norm, aiter_enabled, _assert_combine_and_mix_close, test_hc_two_stage_combine_and_mix, touching `test_hc_combine_norm, aiter_enabled, _assert_combine_and_mix_close`; `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +158/-0 (158 lines); hunks: -25,24 +25,104; -62,6 +142,8 @@ class GatedResidual(nn.Module):; symbols: _hc_two_stage_combine_and_mix, _hc_two_stage_combine_and_mix_fake, GatedResidual, __init__, touching `_hc_two_stage_combine_and_mix, _hc_two_stage_combine_and_mix_fake, GatedResidual`.
- Code diff details:
  - `tests/models/qwen4_exp/test_hc_ops_amd.py` modified +186/-0 (186 lines); hunks: -6,6 +6,9; -129,3 +132,186 @@ def test_hc_combine_norm(num_tokens: int, norm_size: int)...; symbols: test_hc_combine_norm, aiter_enabled, _assert_combine_and_mix_close, test_hc_two_stage_combine_and_mix
  - `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +158/-0 (158 lines); hunks: -25,24 +25,104; -62,6 +142,8 @@ class GatedResidual(nn.Module):; symbols: _hc_two_stage_combine_and_mix, _hc_two_stage_combine_and_mix_fake, GatedResidual, __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_hc_ops_amd.py
@@ -6,6 +6,9 @@
+from tests.kernels.utils import opcheck
+from vllm._aiter_ops import rocm_aiter_ops
+from vllm.models.qwen4_exp.amd import hyperconnection  # noqa: F401
@@ -129,3 +132,186 @@ def test_hc_combine_norm(num_tokens: int, norm_size: int) -> None:
+@pytest.fixture
+def aiter_enabled(monkeypatch: pytest.MonkeyPatch):
diff -- vllm/models/qwen4_exp/amd/hyperconnection.py
@@ -25,24 +25,104 @@
+import vllm.envs as envs
+from vllm._aiter_ops import rocm_aiter_ops
+from vllm.config import get_current_vllm_config
+from vllm.logger import init_logger
+from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
+from vllm.utils.torch_utils import direct_register_custom_op
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_hc_ops_amd.py` modified +186/-0
  - runtime: `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +158/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68684 - [Qwen4Exp] Share FP8 PLE tables over NVLink and RDMA

- Link: https://github.com/vllm-project/vllm/pull/68684
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`; associated commits `842f74fa8dff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +458/-27, 727 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_ple.py` modified +231/-6 (237 lines); hunks: -7,6 +7,7; -15,17 +16,29; symbols: test_ngram_embedding_loads_shards_and_ignores_legacy_token_lookup, test_pool_ple_requires_complete_unique_local_rows, test_ple_pool_blocks_weight_reload_before_mutation, test_ngram_embedding_loads_fp8_shards_and_global_scale, touching `test_ngram_embedding_loads_shards_and_ignores_legacy_token_lookup, test_pool_ple_requires_complete_unique_local_rows, test_ple_pool_blocks_weight_reload_before_mutation`; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +83/-2 (85 lines); hunks: -1,6 +1,6; -12,11 +12,13; symbols: finalize_prefetch, Qwen4ExpPLEPoolEmbedding, validate_weight_reload, __init__, touching `finalize_prefetch, Qwen4ExpPLEPoolEmbedding, validate_weight_reload`.
- Code diff details:
  - `tests/models/qwen4_exp/test_ple.py` modified +231/-6 (237 lines); hunks: -7,6 +7,7; -15,17 +16,29; symbols: test_ngram_embedding_loads_shards_and_ignores_legacy_token_lookup, test_pool_ple_requires_complete_unique_local_rows, test_ple_pool_blocks_weight_reload_before_mutation, test_ngram_embedding_loads_fp8_shards_and_global_scale
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +83/-2 (85 lines); hunks: -1,6 +1,6; -12,11 +12,13; symbols: finalize_prefetch, Qwen4ExpPLEPoolEmbedding, validate_weight_reload, __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -7,6 +7,7 @@
+from typing import cast
@@ -15,17 +16,29 @@
-from transformers import Qwen4ExpTextConfig
+from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
-from vllm.config import SpeculativeConfig, VllmConfig
+from vllm.config import (
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -1,6 +1,6 @@
-"""Qwen4Exp n-gram embeddings with device, pinned-host and disk storage."""
+"""Qwen4Exp n-gram embeddings with device, host, disk and peer storage."""
@@ -12,11 +12,13 @@
+from vllm.distributed.engram_pool import EngramTable, get_engram_pool
+from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
@@ -262,6 +264,75 @@ def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +231/-6
  - runtime: `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +83/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65474 - [ROCm][Perf][Qwen4Exp] Tune QSA sparse GQA and indexer on gfx942 and gfx950

- Link: https://github.com/vllm-project/vllm/pull/65474
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`, `vllm/models/qwen4_exp/amd/qsa_indexer.py`; associated commits `ce2668a3df8b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +168/-51, 372 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_amd.py` modified +127/-29 (156 lines); hunks: -27,6 +27,7; -413,15 +414,13 @@ def _qsa_mqa_paged_reference(; symbols: _qsa_mqa_paged_reference, _indexer_tensor, _KernelSpy, __getitem__, touching `_qsa_mqa_paged_reference, _indexer_tensor, _KernelSpy`; `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +40/-22 (62 lines); hunks: -15,9 +15,10; -745,7 +746,7 @@ def qsa_mqa_paged(; symbols: qsa_mqa_paged, qsa_select_paged_tokens, touching `qsa_mqa_paged, qsa_select_paged_tokens`; `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +1/-0 (1 lines); hunks: -370,6 +370,7 @@ def _select(; symbols: _select, forward, touching `_select, forward`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_amd.py` modified +127/-29 (156 lines); hunks: -27,6 +27,7; -413,15 +414,13 @@ def _qsa_mqa_paged_reference(; symbols: _qsa_mqa_paged_reference, _indexer_tensor, _KernelSpy, __getitem__
  - `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +40/-22 (62 lines); hunks: -15,9 +15,10; -745,7 +746,7 @@ def qsa_mqa_paged(; symbols: qsa_mqa_paged, qsa_select_paged_tokens
  - `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +1/-0 (1 lines); hunks: -370,6 +370,7 @@ def _select(; symbols: _select, forward
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_amd.py
@@ -27,6 +27,7 @@
+from vllm.utils.torch_utils import set_random_seed
@@ -413,15 +414,13 @@ def _qsa_mqa_paged_reference(
-def _indexer_tensor(
-    shape: tuple[int, ...], dtype: str, generator: torch.Generator
-) -> torch.Tensor:
+def _indexer_tensor(shape: tuple[int, ...], dtype: str) -> torch.Tensor:
diff -- vllm/models/qwen4_exp/amd/ops/qsa.py
@@ -15,9 +15,10 @@
-# Up to this many single-row decode requests, scoring row by row beats the
-# tiled kernel on gfx942. Measured against the tiled kernel on MI325X.
-_QSA_ROWS_KERNEL_MAX_ROWS = 32
+# CDNA version -> (max rows, BLOCK_N, warps) for scoring single-row decode
+# row by row. Up to max rows this beats the tiled kernel; measured with the
+# 168-page decode table on MI300X and MI325X (CDNA3) and MI355X (CDNA4).
diff -- vllm/models/qwen4_exp/amd/qsa_indexer.py
@@ -370,6 +370,7 @@ def _select(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_amd.py` modified +127/-29
  - runtime: `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +40/-22; `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69122 - [Perf][Qwen4Exp] Small NVIDIA-path wins: HC expand via cat, GDN ba overlap, fused HC mix from M=48

- Link: https://github.com/vllm-project/vllm/pull/69122
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `e0aa7eeb0c68`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +7/-6, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +3/-4 (7 lines); hunks: -184,10 +184,9 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; symbols: hc_gate_mix, touching `hc_gate_mix`; `vllm/models/qwen4_exp/nvidia/model.py` modified +4/-2 (6 lines); hunks: -238,6 +238,7 @@ def __init__(; -565,8 +566,9 @@ def forward(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +3/-4 (7 lines); hunks: -184,10 +184,9 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; symbols: hc_gate_mix
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +4/-2 (6 lines); hunks: -238,6 +238,7 @@ def __init__(; -565,8 +566,9 @@ def forward(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -184,10 +184,9 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Ten
-# On B300 the fused kernel beats the GEMM + hc_gate_mix chain from M ~ 32.
-# Decode-sized batches keep the unfused path until they are benchmarked
-# end to end with the fused kernel.
-MIN_FUSED_UP_M = 512
+# On B300 the fused kernel beats the GEMM + hc_gate_mix chain from M ~ 32
+# on (CUPTI, cold L2): 5.5x at M=32, ~5x at M=192.
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -238,6 +238,7 @@ def __init__(
+                overlap_ba_proj=True,
@@ -565,8 +566,9 @@ def forward(
-            # Expand only the local token rows when SP is enabled.
-            hidden_states = hidden_states.repeat(1, self.config.hc_count)
+            # Expand only the local token rows when SP is enabled. cat hits a
+            # vectorized copy path; repeat lowers to a slow broadcast copy.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +3/-4; `vllm/models/qwen4_exp/nvidia/model.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `vllm/models/qwen4_exp/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69529 - [Perf][Qwen4Exp] Add SM100 TP=2 and TP=8 skinny GEMM plans

- Link: https://github.com/vllm-project/vllm/pull/69529
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `f2f9edcac30d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +73/-0, 87 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +73/-0 (73 lines); hunks: -197,6 +197,44; -219,6 +257,41.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +73/-0 (73 lines); hunks: -197,6 +197,44; -219,6 +257,41
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -197,6 +197,44 @@
+    # GDN fused B/A projection, TP=8.
+    (12, 2560): {
+        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
+        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
+        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
+        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +73/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62847 - [Model] Qwen4Exp: stage CPU-offloaded PLE rows on the host when UVA is unavailable

- Link: https://github.com/vllm-project/vllm/pull/62847
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/nvidia/host_staged_embedding.py`, `vllm/models/qwen4_exp/nvidia/model_state.py` and 6 files; associated commits `93873e7aca87`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +353/-143, 701 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/host_staged_embedding.py` added +169/-0 (169 lines); hunks: -0,0 +1,169; symbols: Qwen4ExpPLEHostStagedEmbedding, __init__, _copy, copy_ids_to_host, touching `Qwen4ExpPLEHostStagedEmbedding, __init__, _copy`; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +42/-103 (145 lines); hunks: -23,6 +23,7; -35,6 +36,10; symbols: _maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__, touching `_maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__`; `tests/models/qwen4_exp/test_ple.py` modified +117/-20 (137 lines); hunks: -72,11 +72,12; -1245,24 +1246,32 @@ def _make_ple_from_checkpoint(; symbols: _make_ple_from_checkpoint, test_ple_pool_checkpoint_shards_and_cuda_graph, test_disk_offload_matches_resident_table_under_graph_replay, test_host_staged_ple_matches_resident_table_under_graph_replay, touching `_make_ple_from_checkpoint, test_ple_pool_checkpoint_shards_and_cuda_graph, test_disk_offload_matches_resident_table_under_graph_replay`; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +11/-11 (22 lines); hunks: -169,6 +169,17 @@ def bind_file_shards(self) -> None:; -760,17 +771,6 @@ def sync_lookup(self, ngram_ids: torch.Tensor) -> torch.Ten...; symbols: bind_file_shards, _reduce_etp_embeddings, start_prefetch, sync_lookup, touching `bind_file_shards, _reduce_etp_embeddings, start_prefetch`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/host_staged_embedding.py` added +169/-0 (169 lines); hunks: -0,0 +1,169; symbols: Qwen4ExpPLEHostStagedEmbedding, __init__, _copy, copy_ids_to_host
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +42/-103 (145 lines); hunks: -23,6 +23,7; -35,6 +36,10; symbols: _maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__
  - `tests/models/qwen4_exp/test_ple.py` modified +117/-20 (137 lines); hunks: -72,11 +72,12; -1245,24 +1246,32 @@ def _make_ple_from_checkpoint(; symbols: _make_ple_from_checkpoint, test_ple_pool_checkpoint_shards_and_cuda_graph, test_disk_offload_matches_resident_table_under_graph_replay, test_host_staged_ple_matches_resident_table_under_graph_replay
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +11/-11 (22 lines); hunks: -169,6 +169,17 @@ def bind_file_shards(self) -> None:; -760,17 +771,6 @@ def sync_lookup(self, ngram_ids: torch.Tensor) -> torch.Ten...; symbols: bind_file_shards, _reduce_etp_embeddings, start_prefetch, sync_lookup
  - `vllm/models/qwen4_exp/nvidia/model_state.py` modified +7/-7 (14 lines); hunks: -15,8 +15,8; -61,11 +61,11 @@ def __init__(; symbols: __init__, _prepare_ngram_context, prepare_inputs
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/host_staged_embedding.py
@@ -0,0 +1,169 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Host-side PLE row staging for NVIDIA Qwen4Exp.
+When unified virtual addressing (UVA) is unavailable, CPU offload gathers the
+requested rows from host RAM and copies them to the GPU before each forward.
+Disk offload uses the same staging buffers for rows read from checkpoint files.
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -23,6 +23,7 @@
+from vllm.utils.platform_utils import is_uva_available
@@ -35,6 +36,10 @@
+from .host_staged_embedding import (
+    Qwen4ExpPLEHostMemoryEmbedding,
+    Qwen4ExpPLEHostStagedEmbedding,
+)
diff -- tests/models/qwen4_exp/test_ple.py
@@ -72,11 +72,12 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/host_staged_embedding.py` added +169/-0; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +42/-103; `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +11/-11; `vllm/models/qwen4_exp/nvidia/model_state.py` modified +7/-7
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +117/-20; `tests/models/qwen4_exp/test_config.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69882 - [Qwen4Exp] Keep QSA cache layouts consistent across prefill and decode

- Link: https://github.com/vllm-project/vllm/pull/69882
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `87ccca3d364c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +65/-45, 160 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_reference.py` modified +56/-0 (56 lines); hunks: -109,6 +109,62 @@ def test_qsa_hisparse_starts_with_automatic_cache_layout(; symbols: test_qsa_hisparse_starts_with_automatic_cache_layout, test_qsa_kv_cache_spec_ignores_language_model_only, test_qsa_mtp_index_share_updates_cache_but_skips_selection, touching `test_qsa_hisparse_starts_with_automatic_cache_layout, test_qsa_kv_cache_spec_ignores_language_model_only, test_qsa_mtp_index_share_updates_cache_but_skips_selection`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +1/-3 (4 lines); hunks: -573,8 +573,6 @@ def __init__(; -592,7 +590,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +56/-0 (56 lines); hunks: -109,6 +109,62 @@ def test_qsa_hisparse_starts_with_automatic_cache_layout(; symbols: test_qsa_hisparse_starts_with_automatic_cache_layout, test_qsa_kv_cache_spec_ignores_language_model_only, test_qsa_mtp_index_share_updates_cache_but_skips_selection
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +1/-3 (4 lines); hunks: -573,8 +573,6 @@ def __init__(; -592,7 +590,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -109,6 +109,62 @@ def test_qsa_hisparse_starts_with_automatic_cache_layout(
+@requires_qsa_kernels
+def test_qsa_kv_cache_spec_ignores_language_model_only(
+    tmp_path, vllm_runner, enable_pickle
+):
+    """A text-only decode must accept KV from a multimodal prefill."""
+    from transformers import Qwen4ExpConfig
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -573,8 +573,6 @@ def __init__(
-        mm_config = model_config.multimodal_config
-        text_only = mm_config is None or mm_config.language_model_only
@@ -592,7 +590,7 @@ def __init__(
-            and (text_only or supports_mrope)
+            and (not mrope_section or supports_mrope)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +56/-0
  - runtime: `vllm/models/qwen4_exp/nvidia/qsa.py` modified +1/-3
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69735 - [Perf][Qwen4Exp] Run QSA prefill steps with FlashInfer on Blackwell

- Link: https://github.com/vllm-project/vllm/pull/69735
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/nvidia/qsa_indexer.py`; associated commits `6710264625be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +628/-31, 821 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/qsa.py` modified +243/-18 (261 lines); hunks: -5,7 +5,7; -44,7 +44,10; symbols: build, Qwen4ExpQSAFlashInferPrefillMetadata, Qwen4ExpQSANvidiaMetadata, Qwen4ExpQSANvidiaMetadataBuilder, touching `build, Qwen4ExpQSAFlashInferPrefillMetadata, Qwen4ExpQSANvidiaMetadata`; `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py` added +231/-0 (231 lines); hunks: -0,0 +1,231; symbols: is_flashinfer_qsa_supported, get_workspace_size, _zero_partial_tail_kernel, _sigmoid_gate_mul_kernel, touching `is_flashinfer_qsa_supported, get_workspace_size, _zero_partial_tail_kernel`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +146/-0 (146 lines); hunks: -23,6 +23,7; -236,6 +237,7 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_unfused_cache_update_ignores_padded_qk, test_qsa_sparse_paged_attention_correctness, test_qsa_flashinfer_prefill_correctness, touching `test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_unfused_cache_update_ignores_padded_qk, test_qsa_sparse_paged_attention_correctness`; `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +6/-7 (13 lines); hunks: -234,6 +234,7 @@ def forward(; -248,6 +249,11 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +243/-18 (261 lines); hunks: -5,7 +5,7; -44,7 +44,10; symbols: build, Qwen4ExpQSAFlashInferPrefillMetadata, Qwen4ExpQSANvidiaMetadata, Qwen4ExpQSANvidiaMetadataBuilder
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py` added +231/-0 (231 lines); hunks: -0,0 +1,231; symbols: is_flashinfer_qsa_supported, get_workspace_size, _zero_partial_tail_kernel, _sigmoid_gate_mul_kernel
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +146/-0 (146 lines); hunks: -23,6 +23,7; -236,6 +237,7 @@ def test_qsa_mtp_index_share_updates_cache_but_skips_selection(; symbols: test_qsa_mtp_index_share_updates_cache_but_skips_selection, test_qsa_unfused_cache_update_ignores_padded_qk, test_qsa_sparse_paged_attention_correctness, test_qsa_flashinfer_prefill_correctness
  - `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +6/-7 (13 lines); hunks: -234,6 +234,7 @@ def forward(; -248,6 +249,11 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -5,7 +5,7 @@
-from dataclasses import dataclass
+from dataclasses import dataclass, replace
@@ -44,7 +44,10 @@
+    AttentionCGSupport,
+    AttentionMetadata,
+    AttentionMetadataBuilder,
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py
@@ -0,0 +1,231 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""QSA prefill attention with FlashInfer's QToken-KvBlock-Sparse kernel.
+It attends GROUP_SIZE rows of a request as one tile over the union of their
+selected blocks, so each K/V block is read once per group rather than per row.
+"""
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -23,6 +23,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/qsa.py` modified +243/-18; `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py` added +231/-0; `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +6/-7
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +146/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70214 - [Model][Qwen4Exp] Apply an online quantization target to the lm_head

- Link: https://github.com/vllm-project/vllm/pull/70214
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`, `vllm/models/qwen4_exp/nvidia/model.py`; associated commits `cb9022f806a3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +5/-3, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +4/-3 (7 lines); hunks: -528,9 +528,10 @@ def enable_qwen4_exp_low_latency_gemm(; symbols: enable_qwen4_exp_low_latency_gemm, touching `enable_qwen4_exp_low_latency_gemm`; `vllm/models/qwen4_exp/nvidia/model.py` modified +1/-0 (1 lines); hunks: -780,6 +780,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +4/-3 (7 lines); hunks: -528,9 +528,10 @@ def enable_qwen4_exp_low_latency_gemm(; symbols: enable_qwen4_exp_low_latency_gemm
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +1/-0 (1 lines); hunks: -780,6 +780,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -528,9 +528,10 @@ def enable_qwen4_exp_low_latency_gemm(
-        is_head = (
-            isinstance(child, ParallelLMHead)
-            and type(child.quant_method) is UnquantizedEmbeddingMethod
+        # ModelOpt gives an excluded head UnquantizedLinearMethod.
+        is_head = isinstance(child, ParallelLMHead) and type(child.quant_method) in (
+            UnquantizedEmbeddingMethod,
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -780,6 +780,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+                quant_config=self.quant_config,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +4/-3; `vllm/models/qwen4_exp/nvidia/model.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`, `vllm/models/qwen4_exp/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70187 - [Perf][Qwen4Exp] Split-K, fused tiny-M slots, PDL, and cvt.rn.bf16x2.e4m3x2 for Blackwell FP8 QSA

- Link: https://github.com/vllm-project/vllm/pull/70187
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py`; associated commits `8c5ffad660f8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +536/-193, 1053 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` modified +500/-175 (675 lines); hunks: -1,15 +1,19; -25,7 +29,7 @@ def _is_sm100_family() -> bool:; symbols: _is_sm100_family, _qsa_physical_slots_kernel, _ptxas_has_bf16x2_e4m3, touching `_is_sm100_family, _qsa_physical_slots_kernel, _ptxas_has_bf16x2_e4m3`; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +34/-16 (50 lines); hunks: -120,10 +120,13 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; -133,6 +136,7 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel, touching `_qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +2/-2 (4 lines); hunks: -1492,7 +1492,7 @@ def test_qsa_flashinfer_prefill_correctness(heads: int, kv...; -1592,7 +1592,7 @@ def test_qsa_fp8_kernel_correctness(; symbols: test_qsa_flashinfer_prefill_correctness, test_qsa_fp8_kernel_correctness, test_qsa_attention_consumes_hisparse_physical_indices, touching `test_qsa_flashinfer_prefill_correctness, test_qsa_fp8_kernel_correctness, test_qsa_attention_consumes_hisparse_physical_indices`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` modified +500/-175 (675 lines); hunks: -1,15 +1,19; -25,7 +29,7 @@ def _is_sm100_family() -> bool:; symbols: _is_sm100_family, _qsa_physical_slots_kernel, _ptxas_has_bf16x2_e4m3
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +34/-16 (50 lines); hunks: -120,10 +120,13 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; -133,6 +136,7 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +2/-2 (4 lines); hunks: -1492,7 +1492,7 @@ def test_qsa_flashinfer_prefill_correctness(heads: int, kv...; -1592,7 +1592,7 @@ def test_qsa_fp8_kernel_correctness(; symbols: test_qsa_flashinfer_prefill_correctness, test_qsa_fp8_kernel_correctness, test_qsa_attention_consumes_hisparse_physical_indices
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py
@@ -1,15 +1,19 @@
-"""Blackwell (sm_100/sm_103) fp8 path for large QSA sparse-attention batches.
+"""Blackwell (sm_100/sm_103) fp8 path for QSA sparse attention.
-for all KV heads, then a single-pass kernel attends over the selected tokens,
-gathering K/V as int16 pairs of e4m3 codes that feed the MMAs without
-byte-wise shared-memory loads. qsa.py's qsa_sparse_paged_attention dispatches
-here via use_fp8_decode_kernel; every QK/PV product is the split-K kernel's
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -120,10 +120,13 @@ def _qsa_sparse_paged_gqa_splitk_kernel(
+    launch_pdl: tl.constexpr = False,
+    if launch_pdl:
+        tl.extra.cuda.gdc_wait()
@@ -133,6 +136,7 @@ def _qsa_sparse_paged_gqa_splitk_kernel(
@@ -277,6 +281,8 @@ def _qsa_sparse_paged_gqa_splitk_kernel(
+        if launch_pdl:
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -1492,7 +1492,7 @@ def test_qsa_flashinfer_prefill_correctness(heads: int, kv_heads: int) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` modified +500/-175; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +34/-16
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70160 - [Perf][Qwen4Exp] Add SM100 tcgen05 fused HC down+inject+SiLU kernel

- Link: https://github.com/vllm-project/vllm/pull/70160
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `4b70a4a659f8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +1018/-8, 1114 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_hc_ops.py` modified +35/-0 (35 lines); hunks: -10,6 +10,7; -45,6 +46,13; symbols: test_grouped_gemma_rmsnorm, test_hc_down_silu_fused, test_hc_down_silu_sm100, touching `test_grouped_gemma_rmsnorm, test_hc_down_silu_fused, test_hc_down_silu_sm100`; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +33/-0 (33 lines); hunks: -189,6 +189,37 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; -529,6 +560,8 @@ def hc_combine_norm(; symbols: hc_gate_mix, hc_down_silu_sm100_supported, hc_down_silu_sm100, _hc_up_gate_mix_sm90_kernel, touching `hc_gate_mix, hc_down_silu_sm100_supported, hc_down_silu_sm100`; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +21/-4 (25 lines); hunks: -43,6 +43,8; -117,7 +119,12 @@ def __init__(; symbols: __init__, _down_and_inject, touching `__init__, _down_and_inject`; `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +2/-1 (3 lines); hunks: -9,7 +9,8.
- Code diff details:
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +35/-0 (35 lines); hunks: -10,6 +10,7; -45,6 +46,13; symbols: test_grouped_gemma_rmsnorm, test_hc_down_silu_fused, test_hc_down_silu_sm100
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +33/-0 (33 lines); hunks: -189,6 +189,37 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; -529,6 +560,8 @@ def hc_combine_norm(; symbols: hc_gate_mix, hc_down_silu_sm100_supported, hc_down_silu_sm100, _hc_up_gate_mix_sm90_kernel
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +21/-4 (25 lines); hunks: -43,6 +43,8; -117,7 +119,12 @@ def __init__(; symbols: __init__, _down_and_inject
  - `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +2/-1 (3 lines); hunks: -9,7 +9,8
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -10,6 +10,7 @@
+    hc_down_silu_sm100,
@@ -45,6 +46,13 @@
+requires_hc_down_silu_sm100 = pytest.mark.skipif(
+    not current_platform.is_device_capability_family(100)
+    or not hasattr(torch.ops._C, "qwen4_exp_hc_down_silu"),
+    reason="fused HC down+SiLU SM100 requires an SM100-family build",
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -189,6 +189,37 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Ten
+def hc_down_silu_sm100_supported(
+    w_down: torch.Tensor, rank: int, hc_count: int
+) -> bool:
+    return (
+        hasattr(torch.ops._C, "qwen4_exp_hc_down_silu")
+        and current_platform.is_device_capability_family(100)
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -43,6 +43,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +35/-0
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +33/-0; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +21/-4; `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70329 - [Perf][Qwen4Exp] HC up-gate kernel restructure, early PDL trigger, SM100 down from M = 9

- Link: https://github.com/vllm-project/vllm/pull/70329
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `c6dbe55260ba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +161/-112, 448 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +7/-8 (15 lines); hunks: -40,6 +40,7; -155,20 +156,18 @@ def _down_and_inject(; symbols: _down_and_inject, touching `_down_and_inject`; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +10/-3 (13 lines); hunks: -189,6 +189,11 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; -318,6 +323,9 @@ def hc_up_gate_mix(; symbols: hc_gate_mix, hc_down_silu_sm100_supported, hc_up_gate_mix, _hc_combine_norm_kernel, touching `hc_gate_mix, hc_down_silu_sm100_supported, hc_up_gate_mix`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +7/-8 (15 lines); hunks: -40,6 +40,7; -155,20 +156,18 @@ def _down_and_inject(; symbols: _down_and_inject
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +10/-3 (13 lines); hunks: -189,6 +189,11 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; -318,6 +323,9 @@ def hc_up_gate_mix(; symbols: hc_gate_mix, hc_down_silu_sm100_supported, hc_up_gate_mix, _hc_combine_norm_kernel
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -40,6 +40,7 @@
+    SM100_DOWN_MIN_M,
@@ -155,20 +156,18 @@ def _down_and_inject(
-        if (
-            self._use_hc_down_silu_sm100
-            and num_tokens > MAX_FUSED_M
-            and isinstance(
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -189,6 +189,11 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Ten
+# Benchmarked on the full PDL chain (not isolated kernels), so the crossover
+# includes the early-trigger overlap.
+SM100_DOWN_MIN_M = 9
@@ -318,6 +323,9 @@ def hc_up_gate_mix(
+    `w_up` must be a static weight: the kernel loads it before its PDL wait,
+    so it must not be written by the kernel launched just before.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +7/-8; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +10/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70349 - [Perf][Qwen4Exp] Use FP8 Q for QSA attention with an FP8 KV cache

- Link: https://github.com/vllm-project/vllm/pull/70349
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` and 7 files; associated commits `12aa0b19f8a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +224/-168, 901 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_reference.py` modified +101/-41 (142 lines); hunks: -366,7 +366,8 @@ def _qsa_sparse_paged_attention_reference(; -385,7 +386,7 @@ def _qsa_sparse_paged_attention_reference(; symbols: _qsa_sparse_paged_attention_reference, make_buffers, test_qsa_sparse_attention_warmup_covers_different_cache_pools, touching `_qsa_sparse_paged_attention_reference, make_buffers, test_qsa_sparse_attention_warmup_covers_different_cache_pools`; `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` modified +31/-90 (121 lines); hunks: -5,15 +5,11; -90,62 +86,6 @@ def _qsa_physical_slots_kernel(; symbols: _qsa_physical_slots_kernel, _ptxas_has_bf16x2_e4m3, _e4m3_pairs_to_bf16, _e4m3_pairs_to_fp16, touching `_qsa_physical_slots_kernel, _ptxas_has_bf16x2_e4m3, _e4m3_pairs_to_bf16`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +39/-15 (54 lines); hunks: -300,6 +300,7 @@ def __init__(; -500,18 +501,17 @@ def forward(; symbols: __init__, forward, attend, touching `__init__, forward, attend`; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +21/-10 (31 lines); hunks: -145,6 +145,9 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; -193,9 +196,12 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, qsa_sparse_paged_attention, touching `_qsa_sparse_paged_gqa_splitk_kernel, qsa_sparse_paged_attention`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +101/-41 (142 lines); hunks: -366,7 +366,8 @@ def _qsa_sparse_paged_attention_reference(; -385,7 +386,7 @@ def _qsa_sparse_paged_attention_reference(; symbols: _qsa_sparse_paged_attention_reference, make_buffers, test_qsa_sparse_attention_warmup_covers_different_cache_pools
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` modified +31/-90 (121 lines); hunks: -5,15 +5,11; -90,62 +86,6 @@ def _qsa_physical_slots_kernel(; symbols: _qsa_physical_slots_kernel, _ptxas_has_bf16x2_e4m3, _e4m3_pairs_to_bf16, _e4m3_pairs_to_fp16
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +39/-15 (54 lines); hunks: -300,6 +300,7 @@ def __init__(; -500,18 +501,17 @@ def forward(; symbols: __init__, forward, attend
  - `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +21/-10 (31 lines); hunks: -145,6 +145,9 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; -193,9 +196,12 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel, qsa_sparse_paged_attention
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py` modified +23/-6 (29 lines); hunks: -28,7 +28,8 @@ def is_flashinfer_qsa_supported(; -48,6 +49,7 @@ def get_workspace_size(; symbols: is_flashinfer_qsa_supported, get_workspace_size, qsa_sparse_paged_prefill
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -366,7 +366,8 @@ def _qsa_sparse_paged_attention_reference(
-    output = torch.zeros_like(q)
+    out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
+    output = torch.zeros(q.shape, dtype=out_dtype, device=q.device)
@@ -385,7 +386,7 @@ def _qsa_sparse_paged_attention_reference(
-        output[row] = torch.einsum("hk,khd->hd", probabilities, values).to(q.dtype)
+        output[row] = torch.einsum("hk,khd->hd", probabilities, values).to(out_dtype)
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py
@@ -5,15 +5,11 @@
-split-K and gated PDL overlap. Gathering K/V as int16 pairs of e4m3
-codes feeds the MMAs without byte-wise shared-memory loads. qsa.py's
-qsa_sparse_paged_attention dispatches here via use_fp8_decode_kernel; every
-QK/PV product matches the split-K kernel's (QK in bf16, PV in fp16, both
-exact) -- only fp32 summation grouping differs.
+split-K and gated PDL overlap. Q, K and V are gathered as int16 pairs of e4m3
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -300,6 +300,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +101/-41; `tests/models/qwen4_exp/test_qsa_prepare.py` modified +4/-2
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` modified +31/-90; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +39/-15; `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +21/-10; `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py` modified +23/-6; `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` modified +5/-4
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`, `tests/models/qwen4_exp/test_qsa_prepare.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70786 - [Fast Start] Support DP-shared pinned Qwen4Exp PLE tables in preload daemon

- Link: https://github.com/vllm-project/vllm/pull/70786
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/common/ple.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`; associated commits `b11d81e1eb9d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +328/-132, 720 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +27/-20 (47 lines); hunks: -344,17 +344,15 @@ def create_weights(; -381,17 +379,18 @@ def create_weights(; symbols: create_weights, dequantize, process_weights_after_loading, touching `create_weights, dequantize, process_weights_after_loading`; `vllm/models/qwen4_exp/common/ple.py` modified +12/-1 (13 lines); hunks: -5,11 +5,12; -24,6 +25,16 @@ class PLEShardOverlap:; symbols: PLEShardOverlap, PLEVocabParallelEmbedding, register_embedding_weight, _compute_shard_overlap, touching `PLEShardOverlap, PLEVocabParallelEmbedding, register_embedding_weight`; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +1/-2 (3 lines); hunks: -455,11 +455,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +27/-20 (47 lines); hunks: -344,17 +344,15 @@ def create_weights(; -381,17 +379,18 @@ def create_weights(; symbols: create_weights, dequantize, process_weights_after_loading
  - `vllm/models/qwen4_exp/common/ple.py` modified +12/-1 (13 lines); hunks: -5,11 +5,12; -24,6 +25,16 @@ class PLEShardOverlap:; symbols: PLEShardOverlap, PLEVocabParallelEmbedding, register_embedding_weight, _compute_shard_overlap
  - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +1/-2 (3 lines); hunks: -455,11 +455,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -344,17 +344,15 @@ def create_weights(
-        weight = nn.Parameter(
-            layer.allocate_embedding_weight(
-                sum(output_partition_sizes),
-                input_size_per_partition,
-                params_dtype,
-            ),
diff -- vllm/models/qwen4_exp/common/ple.py
@@ -5,11 +5,12 @@
+from torch import nn
-from vllm.model_executor.utils import copy_weight_
+from vllm.model_executor.utils import copy_weight_, set_weight_attrs
@@ -24,6 +25,16 @@ class PLEShardOverlap:
+    def register_embedding_weight(
+        self,
diff -- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
@@ -455,11 +455,10 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +27/-20; `vllm/models/qwen4_exp/common/ple.py` modified +12/-1; `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/common/ngram_embedding.py`, `vllm/models/qwen4_exp/common/ple.py`, `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70750 - [Perf][Qwen4Exp] Fuse small-M HC up-projection and gate mix in CuTe-DSL

- Link: https://github.com/vllm-project/vllm/pull/70750
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `55298a8a22e6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +461/-83, 660 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py` added +290/-0 (290 lines); hunks: -0,0 +1,290; symbols: HcUpGateMixSmallM, __init__, __call__, kernel, touching `HcUpGateMixSmallM, __init__, __call__`; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +68/-49 (117 lines); hunks: -184,11 +184,6 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; -226,7 +221,7 @@ def hc_down_silu_sm100(; symbols: hc_gate_mix, hc_down_silu_sm100, _hc_up_gate_mix_sm90_kernel, _hc_up_gate_mix_triton_kernel, touching `hc_gate_mix, hc_down_silu_sm100, _hc_up_gate_mix_sm90_kernel`; `tests/models/qwen4_exp/test_hc_ops.py` modified +49/-21 (70 lines); hunks: -6,14 +6,18; -34,15 +38,10; symbols: test_hc_down_silu_sm100, test_hc_up_gate_mix, touching `test_hc_down_silu_sm100, test_hc_up_gate_mix`; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +54/-13 (67 lines); hunks: -39,7 +39,6; -48,8 +47,11; symbols: __init__, _down_and_inject, _up_gate_mix, touching `__init__, _down_and_inject, _up_gate_mix`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py` added +290/-0 (290 lines); hunks: -0,0 +1,290; symbols: HcUpGateMixSmallM, __init__, __call__, kernel
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +68/-49 (117 lines); hunks: -184,11 +184,6 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_cou...; -226,7 +221,7 @@ def hc_down_silu_sm100(; symbols: hc_gate_mix, hc_down_silu_sm100, _hc_up_gate_mix_sm90_kernel, _hc_up_gate_mix_triton_kernel
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +49/-21 (70 lines); hunks: -6,14 +6,18; -34,15 +38,10; symbols: test_hc_down_silu_sm100, test_hc_up_gate_mix
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +54/-13 (67 lines); hunks: -39,7 +39,6; -48,8 +47,11; symbols: __init__, _down_and_inject, _up_gate_mix
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py
@@ -0,0 +1,290 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Fused small-M HyperConnection up-projection + sigmoid + 4-stream mean in CuTe DSL.
+Each CTA covers 16 hidden columns of all 4 streams (one warp per stream) and
+`ceil(M / 16)` groups of eight token rows, so M is split over at most two CTAs.
+Each warp preloads its weight rows into registers before the PDL wait.
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -184,11 +184,6 @@ def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Ten
-# On B300 the fused kernel beats the GEMM + hc_gate_mix chain from M ~ 32
-# on (CUPTI, cold L2): 5.5x at M=32, ~5x at M=192.
-MIN_FUSED_UP_M = 48
@@ -226,7 +221,7 @@ def hc_down_silu_sm100(
-def _hc_up_gate_mix_sm90_kernel(
+def _hc_up_gate_mix_triton_kernel(
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -6,14 +6,18 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py` added +290/-0; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +68/-49; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +54/-13
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +49/-21
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71242 - [Bugfix][Qwen4Exp] Align QSA raw-key ring capacity to a power of two

- Link: https://github.com/vllm-project/vllm/pull/71242
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/common/qsa_indexer.py`; associated commits `44693d5111df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +83/-13, 169 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_reference.py` modified +45/-7 (52 lines); hunks: -9,6 +9,7; -115,6 +116,41 @@ def test_qsa_hisparse_starts_with_automatic_cache_layout(; symbols: test_qsa_hisparse_starts_with_automatic_cache_layout, test_qsa_speculative_ring_divides_hybrid_block, test_qsa_kv_cache_spec_ignores_language_model_only, test_clearing_qsa_key_cache_releases_its_storage, touching `test_qsa_hisparse_starts_with_automatic_cache_layout, test_qsa_speculative_ring_divides_hybrid_block, test_qsa_kv_cache_spec_ignores_language_model_only`; `vllm/models/qwen4_exp/common/qsa_indexer.py` modified +38/-6 (44 lines); hunks: -19,18 +19,24; -44,6 +50,7; symbols: get_impl_cls, get_builder_cls, get_supported_kernel_block_sizes, supported_kv_cache_layouts, touching `get_impl_cls, get_builder_cls, get_supported_kernel_block_sizes`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +45/-7 (52 lines); hunks: -9,6 +9,7; -115,6 +116,41 @@ def test_qsa_hisparse_starts_with_automatic_cache_layout(; symbols: test_qsa_hisparse_starts_with_automatic_cache_layout, test_qsa_speculative_ring_divides_hybrid_block, test_qsa_kv_cache_spec_ignores_language_model_only, test_clearing_qsa_key_cache_releases_its_storage
  - `vllm/models/qwen4_exp/common/qsa_indexer.py` modified +38/-6 (44 lines); hunks: -19,18 +19,24; -44,6 +50,7; symbols: get_impl_cls, get_builder_cls, get_supported_kernel_block_sizes, supported_kv_cache_layouts
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -9,6 +9,7 @@
+from vllm.config import SpeculativeConfig, VllmConfig
@@ -115,6 +116,41 @@ def test_qsa_hisparse_starts_with_automatic_cache_layout(
+@requires_qsa_kernels
+def test_qsa_speculative_ring_divides_hybrid_block(tmp_path, vllm_runner):
+    """Hybrid block sizing must preserve the 32-row ring for 16 draft tokens."""
+    from transformers import Qwen4ExpTextConfig
diff -- vllm/models/qwen4_exp/common/qsa_indexer.py
@@ -19,18 +19,24 @@
-from vllm.config import CacheConfig, VllmConfig
+from vllm.config import (
+    CacheConfig,
+    VllmConfig,
+    get_current_vllm_config_or_none,
+    get_layers_from_vllm_config,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +45/-7
  - runtime: `vllm/models/qwen4_exp/common/qsa_indexer.py` modified +38/-6
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70114 - [ROCm][Qwen4Exp] Declare and test UMBP KV offloading support for Qwen3.8-Flash-Next

- Link: https://github.com/vllm-project/vllm/pull/70114
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/qsa.py`; associated commits `653a5d1dbb87`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +62/-4, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/qsa.py` modified +3/-1 (4 lines); hunks: -212,7 +212,9 @@ def is_sparse(cls) -> bool:; symbols: is_sparse, supports_kv_connector, Qwen4ExpQSAImpl, touching `is_sparse, supports_kv_connector, Qwen4ExpQSAImpl`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/qsa.py` modified +3/-1 (4 lines); hunks: -212,7 +212,9 @@ def is_sparse(cls) -> bool:; symbols: is_sparse, supports_kv_connector, Qwen4ExpQSAImpl
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/qsa.py
@@ -212,7 +212,9 @@ def is_sparse(cls) -> bool:
-        return False
+        # Whole-block restore through a KV connector (UMBPStoreConnector)
+        # matches the GPU prefix cache; see test_gsm8k_offloading.py.
+        return True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/qsa.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/amd/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71748 - [Bugfix][Qwen4Exp] Reject the FP8 QSA indexer cache below SM89

- Link: https://github.com/vllm-project/vllm/pull/71748
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/qsa_indexer.py`; associated commits `c1c04896c1aa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +7/-0, 21 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +7/-0 (7 lines); hunks: -14,6 +14,7; -168,6 +169,12 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +7/-0 (7 lines); hunks: -14,6 +14,7; -168,6 +169,12 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/qsa_indexer.py
@@ -14,6 +14,7 @@
+from vllm.platforms import current_platform
@@ -168,6 +169,12 @@ def __init__(
+            # The indexer's Triton kernels use e4m3 (fp8e4nv), which needs SM89+.
+            if not current_platform.supports_fp8():
+                raise ValueError(
+                    "indexer_kv_dtype='fp8' requires SM89+ for the Qwen4Exp QSA "
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/qsa_indexer.py` modified +7/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/qsa_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71659 - [Model] Add Qwen4 MoE

- Link: https://github.com/vllm-project/vllm/pull/71659
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_hc_ops.py`, `tests/models/qwen4_exp/test_hc_ops_amd.py`, `tests/models/qwen4_exp/test_qsa_amd.py`, `tests/models/qwen4_exp/test_qsa_prepare.py` and 23 files; associated commits `937ab3837e9b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +5437/-836, 9526 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_reference.py` modified +727/-70 (797 lines); hunks: -4,6 +4,7; -19,10 +20,11; symbols: test_qsa_kv_cache_spec_ignores_language_model_only, test_qsa_mtp_index_share_updates_cache_but_skips_selection, _qsa_sparse_paged_attention_reference, touching `test_qsa_kv_cache_spec_ignores_language_model_only, test_qsa_mtp_index_share_updates_cache_but_skips_selection, _qsa_sparse_paged_attention_reference`; `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0 (561 lines); hunks: -0,0 +1,561; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache, QSAPrimTSMetadata, touching `_store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192 (432 lines); hunks: -1,6 +1,6; -38,9 +38,11; symbols: Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear, remap_shards, touching `Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear`; `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: _expand_qsa_indices_kernel, expand_qsa_block_indices, build_qsa_hisparse_index_group, Qwen4ExpQSAHiSparsePrefillMetadata, touching `_expand_qsa_indices_kernel, expand_qsa_block_indices, build_qsa_hisparse_index_group`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +727/-70 (797 lines); hunks: -4,6 +4,7; -19,10 +20,11; symbols: test_qsa_kv_cache_spec_ignores_language_model_only, test_qsa_mtp_index_share_updates_cache_but_skips_selection, _qsa_sparse_paged_attention_reference
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0 (561 lines); hunks: -0,0 +1,561; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache, QSAPrimTSMetadata
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192 (432 lines); hunks: -1,6 +1,6; -38,9 +38,11; symbols: Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear, remap_shards
  - `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: _expand_qsa_indices_kernel, expand_qsa_block_indices, build_qsa_hisparse_index_group, Qwen4ExpQSAHiSparsePrefillMetadata
  - `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +176/-12 (188 lines); hunks: -4,11 +4,14; -924,6 +927,126 @@ def expand_qsa_block_indices_cuda(; symbols: expand_qsa_block_indices_cuda, _flydsl_scorer, _flydsl_layout, _unit_scale_plane
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -4,6 +4,7 @@
+from dataclasses import replace
@@ -19,10 +20,11 @@
-from vllm.models.qwen4_exp.nvidia import qsa_indexer
+from vllm.models.qwen4_exp.nvidia import qsa_hisparse, qsa_indexer
+from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4 as qsa_nvfp4_ops
@@ -43,6 +45,14 @@
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py
@@ -0,0 +1,561 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""NVFP4 KV cache store and FlashInfer PrimTS attention for Qwen4Exp QSA."""
+from collections import OrderedDict
+from dataclasses import dataclass
+from functools import lru_cache
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -1,6 +1,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +727/-70; `tests/models/qwen4_exp/test_qsa_amd.py` modified +171/-0; `tests/models/qwen4_exp/test_hc_ops_amd.py` modified +87/-55
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192; `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py` added +303/-0; `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +176/-12; `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +76/-85
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`, `tests/models/qwen4_exp/test_qsa_amd.py`, `tests/models/qwen4_exp/test_hc_ops_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71783 - [Perf][Qwen4Exp] Use the small-M HC up/gate/mix kernel on SM120

- Link: https://github.com/vllm-project/vllm/pull/71783
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; associated commits `7c3d2cdbb90b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +7/-0, 28 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +7/-0 (7 lines); hunks: -160,6 +160,7 @@ def __init__(; -214,6 +215,7 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tens...; symbols: __init__, _up_gate_mix, touching `__init__, _up_gate_mix`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +7/-0 (7 lines); hunks: -160,6 +160,7 @@ def __init__(; -214,6 +215,7 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tens...; symbols: __init__, _up_gate_mix
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -160,6 +160,7 @@ def __init__(
+            or current_platform.is_device_capability_family(120)
@@ -214,6 +215,7 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
+        sm120 = current_platform.is_device_capability_family(120)
@@ -222,6 +224,11 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
+        if not lora and sm120 and self._use_hc_up_gate_mix_small_m and num_tokens <= 32:
+            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +7/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71974 - [Perf][Qwen4Exp] Add SM121 TP=1 and TP=2 skinny GEMM plans for Qwen4-35B-A3B

- Link: https://github.com/vllm-project/vllm/pull/71974
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `0ee888df366c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +225/-0, 232 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +225/-0 (225 lines); hunks: -418,6 +418,231.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +225/-0 (225 lines); hunks: -418,6 +418,231
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -418,6 +418,231 @@
+    # --- Qwen4-35B-A3B (hidden_size=2048) TP=1 and TP=2 shapes ---
+    # shared_expert.down_proj (TP=2).
+    (2048, 256): {
+        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=256),
+        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=256),
+        3: SkinnyGemmConfig(3, 64, 1, vector_width=2, static_k=256),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +225/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71906 - [Perf][Qwen4Exp] Use the Triton HC up+gate-mix kernel on SM8x from 32 tokens

- Link: https://github.com/vllm-project/vllm/pull/71906
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; associated commits `943e6dd49315`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-0, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +4/-0 (4 lines); hunks: -221,6 +221,7 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tens...; -243,6 +244,9 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tens...; symbols: _up_gate_mix, touching `_up_gate_mix`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +4/-0 (4 lines); hunks: -221,6 +221,7 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tens...; -243,6 +244,9 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tens...; symbols: _up_gate_mix
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -221,6 +221,7 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
+        sm80 = current_platform.is_device_capability_family(80)
@@ -243,6 +244,9 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
+        if not lora and sm80 and self._use_hc_up_gate_mix_triton and num_tokens >= 32:
+            return hc_up_gate_mix_triton(lowrank, xn, w_up)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72079 - [Perf][Qwen4Exp] One tile per stream and scalar injection in hc_combine_norm

- Link: https://github.com/vllm-project/vllm/pull/72079
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `f2799125246c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +44/-22, 142 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_hc_ops.py` modified +32/-8 (40 lines); hunks: -109,24 +109,28 @@ def test_hc_combine_unit_injection() -> None:; -135,6 +139,26 @@ def test_hc_combine_norm() -> None:; symbols: test_hc_combine_unit_injection, test_hc_combine_norm, test_hc_combine_norm_batch_invariant, touching `test_hc_combine_unit_injection, test_hc_combine_norm, test_hc_combine_norm_batch_invariant`; `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +12/-14 (26 lines); hunks: -7,6 +7,7; -537,17 +538,10 @@ def _hc_combine_norm_kernel(; symbols: _hc_combine_norm_kernel, hc_combine_norm, touching `_hc_combine_norm_kernel, hc_combine_norm`.
- Code diff details:
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +32/-8 (40 lines); hunks: -109,24 +109,28 @@ def test_hc_combine_unit_injection() -> None:; -135,6 +139,26 @@ def test_hc_combine_norm() -> None:; symbols: test_hc_combine_unit_injection, test_hc_combine_norm, test_hc_combine_norm_batch_invariant
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +12/-14 (26 lines); hunks: -7,6 +7,7; -537,17 +538,10 @@ def _hc_combine_norm_kernel(; symbols: _hc_combine_norm_kernel, hc_combine_norm
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -109,24 +109,28 @@ def test_hc_combine_unit_injection() -> None:
-def test_hc_combine_norm() -> None:
-    torch.manual_seed(0)
-    block_output = torch.randn(2, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
-    residual = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
-    injection = torch.randn(2, HC, dtype=torch.bfloat16, device="cuda")
-    weight = torch.randn(HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -7,6 +7,7 @@
+import vllm.envs as envs
@@ -537,17 +538,10 @@ def _hc_combine_norm_kernel(
-    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
-    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
-    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
-    offs_hc = tl.arange(0, HC_PAD)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +32/-8
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +12/-14
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71866 - [Qwen4][XPU] Enable Qwen4 MoE

- Link: https://github.com/vllm-project/vllm/pull/71866
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_model_xpu.py`, `tests/models/qwen4_exp/test_qsa_xpu.py`, `vllm/models/qwen4_exp/__init__.py`, `vllm/models/qwen4_exp/xpu/__init__.py`, `vllm/models/qwen4_exp/xpu/host_staged_embedding.py` and 17 files; associated commits `f3698f2ce752`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +6951/-4, 7000 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/xpu/model.py` added +1270/-0 (1270 lines); hunks: -0,0 +1,1270; symbols: without_modelopt_fp4, _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock, __init__, touching `without_modelopt_fp4, _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock`; `vllm/models/qwen4_exp/xpu/ops/qsa.py` added +1090/-0 (1090 lines); hunks: -0,0 +1,1090; symbols: _maybe_dequant, _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel, _store_qsa_rows_kernel, touching `_maybe_dequant, _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel`; `vllm/models/qwen4_exp/xpu/ngram_embedding.py` added +789/-0 (789 lines); hunks: -0,0 +1,789; symbols: _maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__, allocate_embedding_weight, touching `_maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__`; `vllm/models/qwen4_exp/xpu/qsa.py` added +687/-0 (687 lines); hunks: -0,0 +1,687; symbols: Qwen4ExpQSAQKVIndexerLinear, __init__, _load_shard, weight_loader, touching `Qwen4ExpQSAQKVIndexerLinear, __init__, _load_shard`.
- Code diff details:
  - `vllm/models/qwen4_exp/xpu/model.py` added +1270/-0 (1270 lines); hunks: -0,0 +1,1270; symbols: without_modelopt_fp4, _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock, __init__
  - `vllm/models/qwen4_exp/xpu/ops/qsa.py` added +1090/-0 (1090 lines); hunks: -0,0 +1,1090; symbols: _maybe_dequant, _qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel, _store_qsa_rows_kernel
  - `vllm/models/qwen4_exp/xpu/ngram_embedding.py` added +789/-0 (789 lines); hunks: -0,0 +1,789; symbols: _maps_entry, Qwen4ExpPLEDiskOffloadEmbedding, __init__, allocate_embedding_weight
  - `vllm/models/qwen4_exp/xpu/qsa.py` added +687/-0 (687 lines); hunks: -0,0 +1,687; symbols: Qwen4ExpQSAQKVIndexerLinear, __init__, _load_shard, weight_loader
  - `vllm/models/qwen4_exp/xpu/ops/qsa_indexer.py` added +637/-0 (637 lines); hunks: -0,0 +1,637; symbols: _qsa_mqa_paged_uniform_kernel, _qsa_mqa_paged_prefill_kernel, qsa_selection_count, qsa_selected_tokens
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/xpu/model.py
@@ -0,0 +1,1270 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Qwen4Exp model for Intel XPU."""
+from collections.abc import Iterable
+from itertools import islice
+import torch
diff -- vllm/models/qwen4_exp/xpu/ops/qsa.py
@@ -0,0 +1,1090 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Qwen4Exp QSA sparse attention and cache updates."""
+import torch
+from vllm.model_executor.warmup.jit_warmup_triton_helper import (
+    TritonWarmupTensor,
diff -- vllm/models/qwen4_exp/xpu/ngram_embedding.py
@@ -0,0 +1,789 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/xpu/model.py` added +1270/-0; `vllm/models/qwen4_exp/xpu/ops/qsa.py` added +1090/-0; `vllm/models/qwen4_exp/xpu/ngram_embedding.py` added +789/-0; `vllm/models/qwen4_exp/xpu/qsa.py` added +687/-0; `vllm/models/qwen4_exp/xpu/ops/qsa_indexer.py` added +637/-0; `vllm/models/qwen4_exp/xpu/mtp.py` added +519/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/xpu/model.py`, `vllm/models/qwen4_exp/xpu/ops/qsa.py`, `vllm/models/qwen4_exp/xpu/ngram_embedding.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71999 - [Bugfix][Qwen4Exp] Pass quant_config to the MTP lm_head

- Status/date: merged / 2026-12-05T02:46:28Z
- Manual diff review of all 3 changed files, +3/−0, 36 diff lines. [Upstream PR](https://github.com/vllm-project/vllm/pull/71999)

When the output projection is targeted by quantization, constructing its head without the quantization config can give the target and MTP drafter different projection behavior.

The change passes self.quant_config to ParallelLMHead at three sites: the AMD target model, AMD MTP and NVIDIA MTP. The NVIDIA target already supplied it. The quantization configuration decides whether the head is quantized. [Source at the reviewed revision](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/qwen4_exp/nvidia/mtp.py#L467)

```python
quant_config=self.quant_config,
```

The three runtime files are qwen4_exp/amd/model.py, amd/mtp.py and nvidia/mtp.py. The patch includes no regression test. Compare target and MTP head methods and logits on each platform with an lm_head-targeted config, and repeat with the head excluded.

### PR #71869 - [Perf][Qwen4Exp] Add SM120 low-latency skinny GEMM plans and lm_head padding

- Link: https://github.com/vllm-project/vllm/pull/71869
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `fd1976522821`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +186/-1, 242 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +150/-0 (150 lines); hunks: -7,6 +7,8; -654,12 +656,139; symbols: Qwen4ExpLowLatencyEmbeddingMethod, _zero_bias, _qwen4_exp_low_latency_gemm, touching `Qwen4ExpLowLatencyEmbeddingMethod, _zero_bias, _qwen4_exp_low_latency_gemm`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +150/-0 (150 lines); hunks: -7,6 +7,8; -654,12 +656,139; symbols: Qwen4ExpLowLatencyEmbeddingMethod, _zero_bias, _qwen4_exp_low_latency_gemm
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -7,6 +7,8 @@
+import functools
@@ -654,12 +656,139 @@
+QWEN4_EXP_SM120_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
+    # --- TP=1 shapes on SM120 (RTX PRO 6000 Blackwell) ---
+    # GDN fused B/A projection (avoids SM80 cutlass_80_wmma grid=[4,1,1] fallback).
+    (64, 2048): {
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +150/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72087 - [Qwen4Exp] Support the NVFP4 KV cache for QSA on SM11x-12x

- Link: https://github.com/vllm-project/vllm/pull/72087
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `4f086f584f27`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +599/-24, 739 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` added +460/-0 (460 lines); hunks: -0,0 +1,460; symbols: _e2m1_to_fp16, _load_qat_rows, _qsa_nvfp4_splitk_kernel, _launch_config, touching `_e2m1_to_fp16, _load_qat_rows, _qsa_nvfp4_splitk_kernel`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +81/-15 (96 lines); hunks: -25,6 +25,7; -53,6 +54,10; symbols: test_qsa_nvfp4_paged_cache_matches_reference, _dequantize_nvfp4, nvfp4_reader_inputs, dequantize, touching `test_qsa_nvfp4_paged_cache_matches_reference, _dequantize_nvfp4, nvfp4_reader_inputs`; `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +22/-7 (29 lines); hunks: -8,6 +8,7; -23,16 +24,13 @@ def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:; symbols: qwen4_exp_qsa_triton_warmup, block_table_for, touching `qwen4_exp_qsa_triton_warmup, block_table_for`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +18/-2 (20 lines); hunks: -83,6 +83,7; -298,7 +299,8 @@ def build(; symbols: build, __init__, forward, touching `build, __init__, forward`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` added +460/-0 (460 lines); hunks: -0,0 +1,460; symbols: _e2m1_to_fp16, _load_qat_rows, _qsa_nvfp4_splitk_kernel, _launch_config
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +81/-15 (96 lines); hunks: -25,6 +25,7; -53,6 +54,10; symbols: test_qsa_nvfp4_paged_cache_matches_reference, _dequantize_nvfp4, nvfp4_reader_inputs, dequantize
  - `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +22/-7 (29 lines); hunks: -8,6 +8,7; -23,16 +24,13 @@ def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:; symbols: qwen4_exp_qsa_triton_warmup, block_table_for
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +18/-2 (20 lines); hunks: -83,6 +83,7; -298,7 +299,8 @@ def build(; symbols: build, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py
@@ -0,0 +1,460 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Triton QSA attention with the NVFP4 KV cache, used on SM11x-12x. The cache
+layout is from `qsa_nvfp4._store_qat_row`: packed E2M1, then one E4M3 scale
+per 16 values."""
+import functools
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -25,6 +25,7 @@
+from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import qsa_nvfp4_triton
@@ -53,6 +54,10 @@
+requires_triton_nvfp4 = pytest.mark.skipif(
+    not current_platform.has_device_capability(110),
+    reason="QSA uses the Triton NVFP4 kernel on SM11x-12x only",
+)
diff -- vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py
@@ -8,6 +8,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` added +460/-0; `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +22/-7; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +18/-2
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +81/-15
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71992 - [Perf][ROCm][Qwen4Exp][3/N] No Triton JIT during serving for GDN state gather/scatter and QSA index expand

- Link: https://github.com/vllm-project/vllm/pull/71992
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/ops/qsa.py`; associated commits `698c955d19de`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +81/-28, 185 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +10/-1 (11 lines); hunks: -250,7 +250,16 @@ def _qsa_mqa_paged_rows_kernel(; symbols: _qsa_mqa_paged_rows_kernel, _expand_qsa_indices_kernel, touching `_qsa_mqa_paged_rows_kernel, _expand_qsa_indices_kernel`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +10/-1 (11 lines); hunks: -250,7 +250,16 @@ def _qsa_mqa_paged_rows_kernel(; symbols: _qsa_mqa_paged_rows_kernel, _expand_qsa_indices_kernel
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/ops/qsa.py
@@ -250,7 +250,16 @@ def _qsa_mqa_paged_rows_kernel(
-@triton.jit
+# Counts and slice offsets follow the batch; one variant serves every shape.
+@triton.jit(
+    do_not_specialize=["rows", "num_requests"],
+    do_not_specialize_on_alignment=[
+        "block_indices_ptr",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +10/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/amd/ops/qsa.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71973 - [Perf][ROCm][Qwen4Exp][2/N] --monokernel: Qwen4-35B-A3B decode and MTP verify steps as persistent FlyDSL launches

- Link: https://github.com/vllm-project/vllm/pull/71973
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/amd_specialized_decode/test_mono_forward_dispatch.py`, `tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py`, `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/amd/mtp.py` and 22 files; associated commits `69e537313b17`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +9869/-26, 5305 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/specialized_decode/mono/kernel.py` added +4690/-0 (4690 lines); `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py` added +1511/-0 (1511 lines); hunks: -0,0 +1,1511; symbols: _mono, gdn_groups, unsupported, Step, touching `_mono, gdn_groups, unsupported`; `tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py` added +731/-0 (731 lines); hunks: -0,0 +1,731; symbols: _bf, _cos, _gemm, att_layer, touching `_bf, _cos, _gemm`; `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py` added +508/-0 (508 lines); hunks: -0,0 +1,508; symbols: gen, rnd, _hc, _moe, touching `gen, rnd, _hc`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/specialized_decode/mono/kernel.py` added +4690/-0 (4690 lines)
  - `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py` added +1511/-0 (1511 lines); hunks: -0,0 +1,1511; symbols: _mono, gdn_groups, unsupported, Step
  - `tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py` added +731/-0 (731 lines); hunks: -0,0 +1,731; symbols: _bf, _cos, _gemm, att_layer
  - `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py` added +508/-0 (508 lines); hunks: -0,0 +1,508; symbols: gen, rnd, _hc, _moe
  - `vllm/models/qwen4_exp/amd/specialized_decode/mono/packing.py` added +434/-0 (434 lines); hunks: -0,0 +1,434; symbols: pack_bf16, unpack_bf16, check_moe_params, pack_hc_down
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/specialized_decode/runtime.py
@@ -0,0 +1,1511 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""vLLM side of the Qwen4-35B monokernel (`--monokernel`): the refusals, the
+weight views, the launch plan and the forward of a planned step.
+A step takes the kernels when it is a pure uniform MTP verify (R requests x
+num_speculative_tokens + 1 rows) or a pure decode step (R x 1) of at most
diff -- tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py
@@ -0,0 +1,731 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The Qwen4-35B monokernel's full mode on one gfx950 GPU, on random weights:
+- a launch of a GDN layer, a whole QSA layer (`att`) and the model-level mixer
+  on vLLM's QSA caches (fp8 paged KV, the raw index-key ring with its RoPE
+  positions, fp8 compressed index keys) holding contexts of 60 to 140k tokens.
diff -- tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py
@@ -0,0 +1,508 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/specialized_decode/mono/kernel.py` added +4690/-0; `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py` added +1511/-0; `vllm/models/qwen4_exp/amd/specialized_decode/mono/packing.py` added +434/-0; `vllm/models/qwen4_exp/amd/specialized_decode/mono/layout.py` added +394/-0; `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/ops.py` added +257/-0; `vllm/models/qwen4_exp/amd/specialized_decode/mono/common/guard.py` added +230/-0
  - tests: `tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py` added +731/-0; `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py` added +508/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py`, `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60650 - [ROCm][Model] Qwen4Exp: serve the AMD path in fp16

- Link: https://github.com/vllm-project/vllm/pull/60650
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`, `vllm/models/qwen4_exp/amd/qsa.py` and 7 files; associated commits `f41d5445e102`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +30/-27, 189 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/qsa.py` modified +10/-8 (18 lines); hunks: -157,9 +157,11 @@ def __init__(; -174,7 +176,7 @@ class Qwen4ExpQSABackend(AttentionBackend):; symbols: __init__, Qwen4ExpQSABackend, forward, touching `__init__, Qwen4ExpQSABackend, forward`; `tests/models/qwen4_exp/test_qsa_amd.py` modified +6/-7 (13 lines); hunks: -766,7 +766,7 @@ def top_block_selected(selection: torch.Tensor) -> bool:; -798,7 +798,7 @@ def test_qsa_sparse_paged_attention_matches_reference(; symbols: top_block_selected, test_qsa_sparse_paged_attention_matches_reference, touching `top_block_selected, test_qsa_sparse_paged_attention_matches_reference`; `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +6/-4 (10 lines); hunks: -93,8 +93,9 @@ def __init__(; -138,7 +139,8 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +4/-4 (8 lines); hunks: -1107,7 +1107,7 @@ def qsa_select_paged_tokens(; -1217,10 +1217,10 @@ def qsa_sparse_paged_attention(; symbols: qsa_select_paged_tokens, qsa_sparse_paged_attention, touching `qsa_select_paged_tokens, qsa_sparse_paged_attention`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/qsa.py` modified +10/-8 (18 lines); hunks: -157,9 +157,11 @@ def __init__(; -174,7 +176,7 @@ class Qwen4ExpQSABackend(AttentionBackend):; symbols: __init__, Qwen4ExpQSABackend, forward
  - `tests/models/qwen4_exp/test_qsa_amd.py` modified +6/-7 (13 lines); hunks: -766,7 +766,7 @@ def top_block_selected(selection: torch.Tensor) -> bool:; -798,7 +798,7 @@ def test_qsa_sparse_paged_attention_matches_reference(; symbols: top_block_selected, test_qsa_sparse_paged_attention_matches_reference
  - `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +6/-4 (10 lines); hunks: -93,8 +93,9 @@ def __init__(; -138,7 +139,8 @@ def __init__(; symbols: __init__
  - `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +4/-4 (8 lines); hunks: -1107,7 +1107,7 @@ def qsa_select_paged_tokens(; -1217,10 +1217,10 @@ def qsa_sparse_paged_attention(; symbols: qsa_select_paged_tokens, qsa_sparse_paged_attention
  - `vllm/models/qwen4_exp/amd/model.py` modified +2/-2 (4 lines); hunks: -259,7 +259,7 @@ def __init__(; -461,7 +461,7 @@ def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:; symbols: __init__, get_layer
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/qsa.py
@@ -157,9 +157,11 @@ def __init__(
+_QSA_DTYPES = (torch.bfloat16, torch.float16)
+    "float16",
@@ -174,7 +176,7 @@ class Qwen4ExpQSABackend(AttentionBackend):
-    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
+    supported_dtypes: ClassVar[list[torch.dtype]] = list(_QSA_DTYPES)
@@ -488,9 +490,9 @@ def forward(
diff -- tests/models/qwen4_exp/test_qsa_amd.py
@@ -766,7 +766,7 @@ def top_block_selected(selection: torch.Tensor) -> bool:
-@pytest.mark.parametrize("use_fp8", [False, True])
+@pytest.mark.parametrize("kv_dtype", ["bf16", "fp16", "fp8"])
@@ -798,7 +798,7 @@ def test_qsa_sparse_paged_attention_matches_reference(
-    use_fp8: bool,
+    kv_dtype: str,
@@ -811,18 +811,17 @@ def test_qsa_sparse_paged_attention_matches_reference(
diff -- vllm/models/qwen4_exp/amd/qsa_indexer.py
@@ -93,8 +93,9 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/qsa.py` modified +10/-8; `vllm/models/qwen4_exp/amd/qsa_indexer.py` modified +6/-4; `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +4/-4; `vllm/models/qwen4_exp/amd/model.py` modified +2/-2; `vllm/models/qwen4_exp/amd/mtp.py` modified +1/-1; `vllm/models/qwen4_exp/common/qsa_indexer.py` modified +1/-1
  - tests: `tests/models/qwen4_exp/test_qsa_amd.py` modified +6/-7
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71876 - [Perf][Qwen4Exp] Optimize SM100 decode hc_down_silu PDL prefetch and H=2048 skinny GEMM plans

- Link: https://github.com/vllm-project/vllm/pull/71876
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py`; associated commits `7f302bd2a97b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +29/-8, 95 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +5/-4 (9 lines); hunks: -192,7 +192,7 @@ def hc_down_silu(; -213,9 +213,10 @@ def request_hc_down_silu_warmup(; symbols: hc_down_silu, request_hc_down_silu_warmup, touching `hc_down_silu, request_hc_down_silu_warmup`; `tests/models/qwen4_exp/test_hc_ops.py` modified +1/-1 (2 lines); hunks: -211,7 +211,7 @@ def test_hc_combine_gated_shared(; symbols: test_hc_combine_gated_shared, test_hc_down_silu_fused, touching `test_hc_combine_gated_shared, test_hc_down_silu_fused`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +5/-4 (9 lines); hunks: -192,7 +192,7 @@ def hc_down_silu(; -213,9 +213,10 @@ def request_hc_down_silu_warmup(; symbols: hc_down_silu, request_hc_down_silu_warmup
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +1/-1 (2 lines); hunks: -211,7 +211,7 @@ def test_hc_combine_gated_shared(; symbols: test_hc_combine_gated_shared, test_hc_down_silu_fused
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py
@@ -192,7 +192,7 @@ def hc_down_silu(
-    kernel = _get_kernel(rank, hc, weight.shape[1], x.shape[0] == 1)
+    kernel = _get_kernel(rank, hc, weight.shape[1], x.shape[0] <= 3)
@@ -213,9 +213,10 @@ def request_hc_down_silu_warmup(
-    # M=1 dispatches to the weight-prefetching PDL variant.
-    _get_kernel(rank, hc, k, True).request_warmup(m_set & {1})
-    _get_kernel(rank, hc, k).request_warmup(m_set - {1})
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -211,7 +211,7 @@ def test_hc_combine_gated_shared(
-@pytest.mark.parametrize("num_tokens", [1, 3, 5, 17, 48])
+@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 17, 48])
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +5/-4
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72187 - [Perf][Qwen4Exp] Add SM90 TP=1 skinny GEMM plans for Qwen4-35B-A3B

- Link: https://github.com/vllm-project/vllm/pull/72187
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `8a2b2f0de14c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +92/-6, 122 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +87/-0 (87 lines); hunks: -149,6 +149,93.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +87/-0 (87 lines); hunks: -149,6 +149,93
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -149,6 +149,93 @@
+    # Qwen4-35B-A3B TP=1. Shared-expert GEMMs overlap the routed experts on the
+    # aux stream, so they only win at small M (down_proj never does).
+    # linear_attn.in_proj_ba.
+    (64, 2048): {
+        1: SkinnyGemmConfig(1, 256, 1),
+        2: SkinnyGemmConfig(2, 256, 1),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +87/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72080 - [Perf][Qwen4Exp] Split-K Triton HC down+SiLU for decode batches on SM8x

- Link: https://github.com/vllm-project/vllm/pull/72080
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`; associated commits `88d02a4aaace`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +160/-0, 209 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +122/-0 (122 lines); hunks: -10,6 +10,7; -241,6 +242,127 @@ def hc_down_silu_sm100(; symbols: hc_down_silu_sm100, _hc_down_config, _hc_down_partial_kernel, _hc_down_silu_epilogue_kernel, touching `hc_down_silu_sm100, _hc_down_config, _hc_down_partial_kernel`; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +20/-0 (20 lines); hunks: -47,6 +47,7; -128,6 +129,15 @@ def __init__(; symbols: __init__, _down_and_inject, touching `__init__, _down_and_inject`; `tests/models/qwen4_exp/test_hc_ops.py` modified +18/-0 (18 lines); hunks: -15,6 +15,7; -261,6 +262,23 @@ def test_hc_down_silu_sm100(hidden: int, rank: int, num_tok...; symbols: test_hc_down_silu_sm100, test_hc_down_silu_triton, touching `test_hc_down_silu_sm100, test_hc_down_silu_triton`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +122/-0 (122 lines); hunks: -10,6 +10,7; -241,6 +242,127 @@ def hc_down_silu_sm100(; symbols: hc_down_silu_sm100, _hc_down_config, _hc_down_partial_kernel, _hc_down_silu_epilogue_kernel
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +20/-0 (20 lines); hunks: -47,6 +47,7; -128,6 +129,15 @@ def __init__(; symbols: __init__, _down_and_inject
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +18/-0 (18 lines); hunks: -15,6 +15,7; -261,6 +262,23 @@ def test_hc_down_silu_sm100(hidden: int, rank: int, num_tok...; symbols: test_hc_down_silu_sm100, test_hc_down_silu_triton
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/hc.py
@@ -10,6 +10,7 @@
+from vllm.utils.platform_utils import num_compute_units
@@ -241,6 +242,127 @@ def hc_down_silu_sm100(
+def _hc_down_config(num_tokens: int, n: int, k: int, num_sms: int) -> tuple[int, ...]:
+    """(SPLIT_K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages).
+    Tiles by M bucket (RTX 3080 sweep); SPLIT_K is the smallest power of two
+    that gives at least 2 programs per SM, so the weight read uses every SM.
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -47,6 +47,7 @@
+    hc_down_silu_triton,
@@ -128,6 +129,15 @@ def __init__(
+            self._use_hc_down_silu_triton = (
+                not envs.VLLM_BATCH_INVARIANT
+                and current_platform.is_device_capability_family(80)
+                and weight.shape[1] % 1024 == 0  # BLOCK_K 128 x split-K 8
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -15,6 +15,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/hc.py` modified +122/-0; `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +20/-0
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +18/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72560 - [Perf][Qwen4Exp] SM120 split-K plans for the fused HC down+SiLU kernel

- Link: https://github.com/vllm-project/vllm/pull/72560
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py`; associated commits `f3f8f016d7b1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +13/-2, 43 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +12/-1 (13 lines); hunks: -34,6 +34,12; -48,14 +54,19 @@ def __init__(; symbols: __init__, dispatch, compile, touching `__init__, dispatch, compile`; `tests/models/qwen4_exp/test_hc_ops.py` modified +1/-1 (2 lines); hunks: -211,7 +211,7 @@ def test_hc_combine_gated_shared(; symbols: test_hc_combine_gated_shared, test_hc_down_silu_fused, touching `test_hc_combine_gated_shared, test_hc_down_silu_fused`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +12/-1 (13 lines); hunks: -34,6 +34,12; -48,14 +54,19 @@ def __init__(; symbols: __init__, dispatch, compile
  - `tests/models/qwen4_exp/test_hc_ops.py` modified +1/-1 (2 lines); hunks: -211,7 +211,7 @@ def test_hc_combine_gated_shared(; symbols: test_hc_combine_gated_shared, test_hc_down_silu_fused
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py
@@ -34,6 +34,12 @@
+# Split-K configs for SM12x, measured on SM120 and SM121 (K = 8192, 10240).
+_SM120F_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {
+    **{m: (2, 5, 8) for m in range(5, 17)},
+    **{m: (2, 4, 16) for m in range(17, MAX_FUSED_M + 1)},
+}
@@ -48,14 +54,19 @@ def __init__(
diff -- tests/models/qwen4_exp/test_hc_ops.py
@@ -211,7 +211,7 @@ def test_hc_combine_gated_shared(
-@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 17, 48])
+@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 16, 17, 32, 33, 48])
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` modified +12/-1
  - tests: `tests/models/qwen4_exp/test_hc_ops.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_hc_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71939 - [XPU][Qwen4] NVFP4 KV cache, BLOCK_N 8 QSA launch config, pinned PLE and bf16 KV fixes, kernel tests

- Link: https://github.com/vllm-project/vllm/pull/71939
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_model_xpu.py`, `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_ple_xpu.py`, `tests/models/qwen4_exp/test_qsa_xpu.py`, `vllm/models/qwen4_exp/xpu/ngram_embedding.py` and 8 files; associated commits `eb9504410e3e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +996/-121, 1556 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/test_qsa_xpu.py` modified +344/-1 (345 lines); hunks: -1,15 +1,358; symbols: _nvfp4_quantize_reference, _nvfp4_dequant_reference, _attention_metadata, test_qsa_sparse_paged_attention_correctness, touching `_nvfp4_quantize_reference, _nvfp4_dequant_reference, _attention_metadata`; `vllm/models/qwen4_exp/xpu/ops/qsa.py` modified +260/-77 (337 lines); hunks: -2,13 +2,16; -25,6 +28,68 @@ def _maybe_dequant(tile):; symbols: _maybe_dequant, _e2m1_to_f32, _e4m3fn_to_f32, _nvfp4_rows, touching `_maybe_dequant, _e2m1_to_f32, _e4m3fn_to_f32`; `tests/models/qwen4_exp/test_ple_xpu.py` added +129/-0 (129 lines); hunks: -0,0 +1,129; symbols: _build_ngram_embedding, test_ngram_embedding_returns_loaded_rows, _build_host_table_and_check_allocator_settings, test_host_table_allocates_pinned_blocks_at_exact_size, touching `_build_ngram_embedding, test_ngram_embedding_returns_loaded_rows, _build_host_table_and_check_allocator_settings`; `vllm/models/qwen4_exp/xpu/ops/qsa_nvfp4.py` added +97/-0 (97 lines); hunks: -0,0 +1,97; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache, touching `_store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache`.
- Code diff details:
  - `tests/models/qwen4_exp/test_qsa_xpu.py` modified +344/-1 (345 lines); hunks: -1,15 +1,358; symbols: _nvfp4_quantize_reference, _nvfp4_dequant_reference, _attention_metadata, test_qsa_sparse_paged_attention_correctness
  - `vllm/models/qwen4_exp/xpu/ops/qsa.py` modified +260/-77 (337 lines); hunks: -2,13 +2,16; -25,6 +28,68 @@ def _maybe_dequant(tile):; symbols: _maybe_dequant, _e2m1_to_f32, _e4m3fn_to_f32, _nvfp4_rows
  - `tests/models/qwen4_exp/test_ple_xpu.py` added +129/-0 (129 lines); hunks: -0,0 +1,129; symbols: _build_ngram_embedding, test_ngram_embedding_returns_loaded_rows, _build_host_table_and_check_allocator_settings, test_host_table_allocates_pinned_blocks_at_exact_size
  - `vllm/models/qwen4_exp/xpu/ops/qsa_nvfp4.py` added +97/-0 (97 lines); hunks: -0,0 +1,97; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache
  - `vllm/models/qwen4_exp/xpu/qsa.py` modified +65/-19 (84 lines); hunks: -38,7 +38,10; -54,11 +57,13; symbols: Qwen4ExpQSABackend, __init__, do_kv_cache_update, forward
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/test_qsa_xpu.py
@@ -1,15 +1,358 @@
+"""Correctness tests for the XPU Qwen4Exp QSA kernels.
+The dense references come from `test_qsa_reference.py`.
+"""
+import math
+from tests.models.qwen4_exp.test_qsa_reference import (
+    _expand_qsa_indices_reference,
diff -- vllm/models/qwen4_exp/xpu/ops/qsa.py
@@ -2,13 +2,16 @@
+import math
+from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim
@@ -25,6 +28,68 @@ def _maybe_dequant(tile):
+@triton.jit
+def _e2m1_to_f32(code):
+    """E2M1 code (bit 3 = sign) to fp32, built from the IEEE bits.
diff -- tests/models/qwen4_exp/test_ple_xpu.py
@@ -0,0 +1,129 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/test_qsa_xpu.py` modified +344/-1; `tests/models/qwen4_exp/test_ple_xpu.py` added +129/-0; `tests/models/qwen4_exp/test_model_xpu.py` modified +38/-4; `tests/models/qwen4_exp/test_ple.py` modified +5/-2
  - runtime: `vllm/models/qwen4_exp/xpu/ops/qsa.py` modified +260/-77; `vllm/models/qwen4_exp/xpu/ops/qsa_nvfp4.py` added +97/-0; `vllm/models/qwen4_exp/xpu/qsa.py` modified +65/-19; `vllm/models/qwen4_exp/xpu/ngram_embedding.py` modified +40/-13
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_xpu.py`, `tests/models/qwen4_exp/test_ple_xpu.py`, `tests/models/qwen4_exp/test_model_xpu.py`, `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72846 - [Bugfix][Spec Decode][Qwen4Exp] Avoid temporary MTP vocab allocations

- Link: https://github.com/vllm-project/vllm/pull/72846
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`, `vllm/models/qwen4_exp/xpu/model.py` and 6 files; associated commits `2ef14f90f01f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +54/-36, 255 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/mtp.py` modified +16/-11 (27 lines); hunks: -207,7 +207,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -298,6 +299,9 @@ def compact_topk_indices(self, row_indices: torch.Tensor) ->...; symbols: __init__, compact_topk_indices, embed_input_ids, forward, touching `__init__, compact_topk_indices, embed_input_ids`; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +16/-11 (27 lines); hunks: -200,7 +200,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -327,6 +328,9 @@ def process_weights_after_loading(self) -> None:; symbols: __init__, process_weights_after_loading, embed_input_ids, forward, touching `__init__, process_weights_after_loading, embed_input_ids`; `vllm/models/qwen4_exp/xpu/mtp.py` modified +16/-11 (27 lines); hunks: -199,7 +199,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -326,6 +327,9 @@ def process_weights_after_loading(self) -> None:; symbols: __init__, process_weights_after_loading, embed_input_ids, forward, touching `__init__, process_weights_after_loading, embed_input_ids`; `vllm/models/qwen4_exp/amd/model.py` modified +2/-1 (3 lines); hunks: -68,6 +68,7; -425,7 +426,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/mtp.py` modified +16/-11 (27 lines); hunks: -207,7 +207,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -298,6 +299,9 @@ def compact_topk_indices(self, row_indices: torch.Tensor) ->...; symbols: __init__, compact_topk_indices, embed_input_ids, forward
  - `vllm/models/qwen4_exp/nvidia/mtp.py` modified +16/-11 (27 lines); hunks: -200,7 +200,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -327,6 +328,9 @@ def process_weights_after_loading(self) -> None:; symbols: __init__, process_weights_after_loading, embed_input_ids, forward
  - `vllm/models/qwen4_exp/xpu/mtp.py` modified +16/-11 (27 lines); hunks: -199,7 +199,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -326,6 +327,9 @@ def process_weights_after_loading(self) -> None:; symbols: __init__, process_weights_after_loading, embed_input_ids, forward
  - `vllm/models/qwen4_exp/amd/model.py` modified +2/-1 (3 lines); hunks: -68,6 +68,7; -425,7 +426,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +2/-1 (3 lines); hunks: -71,6 +71,7; -521,7 +522,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/mtp.py
@@ -207,7 +207,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, self.hidden_size)
+        # Installed from the target by `load_eagle_model`.
+        self.embed_tokens: VocabParallelEmbedding | None = None
@@ -298,6 +299,9 @@ def compact_topk_indices(self, row_indices: torch.Tensor) -> None:
+        assert self.embed_tokens is not None, (
+            "embed_tokens must be shared from the target model before inference"
diff -- vllm/models/qwen4_exp/nvidia/mtp.py
@@ -200,7 +200,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, self.hidden_size)
+        # Installed from the target by `load_eagle_model`.
+        self.embed_tokens: VocabParallelEmbedding | None = None
@@ -327,6 +328,9 @@ def process_weights_after_loading(self) -> None:
+        assert self.embed_tokens is not None, (
+            "embed_tokens must be shared from the target model before inference"
diff -- vllm/models/qwen4_exp/xpu/mtp.py
@@ -199,7 +199,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/mtp.py` modified +16/-11; `vllm/models/qwen4_exp/nvidia/mtp.py` modified +16/-11; `vllm/models/qwen4_exp/xpu/mtp.py` modified +16/-11; `vllm/models/qwen4_exp/amd/model.py` modified +2/-1; `vllm/models/qwen4_exp/nvidia/model.py` modified +2/-1; `vllm/models/qwen4_exp/xpu/model.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`, `vllm/models/qwen4_exp/xpu/mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72822 - [Perf][Qwen4Exp] Enable fused hc_up_gate_mix_small_m on SM80

- Link: https://github.com/vllm-project/vllm/pull/72822
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; associated commits `a1f96766bec3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +8/-2, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +8/-2 (10 lines); hunks: -176,6 +176,7 @@ def __init__(; -264,8 +265,13 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Ten...; symbols: __init__, _up_gate_mix, touching `__init__, _up_gate_mix`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +8/-2 (10 lines); hunks: -176,6 +176,7 @@ def __init__(; -264,8 +265,13 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Ten...; symbols: __init__, _up_gate_mix
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -176,6 +176,7 @@ def __init__(
+            or current_platform.is_device_capability_family(80)
@@ -264,8 +265,13 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
-        if not lora and sm80 and self._use_hc_up_gate_mix_triton and num_tokens >= 32:
-            return hc_up_gate_mix_triton(lowrank, xn, w_up)
+        if not lora and sm80:
+            if self._use_hc_up_gate_mix_small_m and num_tokens < 32:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +8/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72507 - [ROCm][CI] Run the Qwen4Exp monokernel tests on a whole MI355 GPU

- Link: https://github.com/vllm-project/vllm/pull/72507
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py`, `vllm/models/qwen4_exp/amd/specialized_decode/README.md`, `vllm/models/qwen4_exp/amd/specialized_decode/mono/runner.py`, `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py`; associated commits `4e02c02907d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +48/-3, 107 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py` modified +8/-0 (8 lines); hunks: -17,6 +17,14; `vllm/models/qwen4_exp/amd/specialized_decode/mono/runner.py` modified +8/-0 (8 lines); hunks: -14,6 +14,7; -80,6 +81,13 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py` modified +4/-0 (4 lines); hunks: -86,6 +86,7 @@ def unsupported(vllm_config: VllmConfig) -> list[str]:; -99,6 +100,9 @@ def unsupported(vllm_config: VllmConfig) -> list[str]:; symbols: unsupported, touching `unsupported`; `vllm/models/qwen4_exp/amd/specialized_decode/README.md` modified +2/-1 (3 lines); hunks: -46,7 +46,8 @@ Unsupported deployments fail at startup and list every reason....
- Code diff details:
  - `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py` modified +8/-0 (8 lines); hunks: -17,6 +17,14
  - `vllm/models/qwen4_exp/amd/specialized_decode/mono/runner.py` modified +8/-0 (8 lines); hunks: -14,6 +14,7; -80,6 +81,13 @@ def __init__(; symbols: __init__
  - `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py` modified +4/-0 (4 lines); hunks: -86,6 +86,7 @@ def unsupported(vllm_config: VllmConfig) -> list[str]:; -99,6 +100,9 @@ def unsupported(vllm_config: VllmConfig) -> list[str]:; symbols: unsupported
  - `vllm/models/qwen4_exp/amd/specialized_decode/README.md` modified +2/-1 (3 lines); hunks: -46,7 +46,8 @@ Unsupported deployments fail at startup and list every reason...
- Key code excerpts:

```diff
diff -- tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py
@@ -17,6 +17,14 @@
+from vllm.models.qwen4_exp.amd.specialized_decode.mono.common.plan import (  # noqa: E402
+    BLOCKS,
+)
+_cus = torch.cuda.get_device_properties(0).multi_processor_count
+if _cus < BLOCKS:
+    pytest.fail(f"{_cus} CUs (a launch needs {BLOCKS}, a whole GPU)", pytrace=False)
diff -- vllm/models/qwen4_exp/amd/specialized_decode/mono/runner.py
@@ -14,6 +14,7 @@
+from .common.plan import BLOCKS
@@ -80,6 +81,13 @@ def __init__(
+        # every workgroup of a launch waits on the others, so all BLOCKS must be
+        # resident (one a CU); with fewer CUs a launch would only end at its deadline
+        cus = torch.cuda.get_device_properties(self.device).multi_processor_count
+        if cus < BLOCKS:
diff -- vllm/models/qwen4_exp/amd/specialized_decode/runtime.py
@@ -86,6 +86,7 @@ def unsupported(vllm_config: VllmConfig) -> list[str]:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py` modified +8/-0
  - runtime: `vllm/models/qwen4_exp/amd/specialized_decode/mono/runner.py` modified +8/-0; `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py` modified +4/-0; `vllm/models/qwen4_exp/amd/specialized_decode/README.md` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73162 - [Qwen4][ROCm] Remove torch.compile

- Link: https://github.com/vllm-project/vllm/pull/73162
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_hc_ops_amd.py`, `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_qsa_amd.py`, `tests/models/qwen4_exp/test_tpsp.py`, `vllm/models/qwen4_exp/amd/hyperconnection.py` and 12 files; associated commits `e3fd93ca1731`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +82/-658, 1203 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/ple_layer.py` modified +19/-169 (188 lines); hunks: -8,6 +8,7; -33,7 +34,6; symbols: __init__, forward, _short_conv_dilated_dispatch, touching `__init__, forward, _short_conv_dilated_dispatch`; `vllm/models/qwen4_exp/amd/qsa.py` modified +14/-110 (124 lines); hunks: -11,6 +11,7; -27,11 +28,7; symbols: get_kv_cache_config, _run_qsa, attend_gated, forward, touching `get_kv_cache_config, _run_qsa, attend_gated`; `vllm/models/qwen4_exp/amd/ops/hc.py` modified +5/-109 (114 lines); hunks: -6,7 +6,6; -52,7 +51,7 @@ def _grouped_gemma_rmsnorm_kernel(; symbols: _grouped_gemma_rmsnorm_kernel, _grouped_gemma_rmsnorm, grouped_gemma_rmsnorm, _hc_silu_kernel, touching `_grouped_gemma_rmsnorm_kernel, _grouped_gemma_rmsnorm, grouped_gemma_rmsnorm`; `tests/models/qwen4_exp/test_ple.py` modified +7/-63 (70 lines); hunks: -2938,23 +2938,11 @@ def _build_amd_ngram_embedding(; -3025,7 +3013,7 @@ def test_amd_pinned_embedding_prefetch_machinery_is_lazy(; symbols: _build_amd_ngram_embedding, test_amd_pinned_embedding_prefetch_machinery_is_lazy, test_amd_pinned_embedding_output_written_under_compile, lookup, touching `_build_amd_ngram_embedding, test_amd_pinned_embedding_prefetch_machinery_is_lazy, test_amd_pinned_embedding_output_written_under_compile`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/ple_layer.py` modified +19/-169 (188 lines); hunks: -8,6 +8,7; -33,7 +34,6; symbols: __init__, forward, _short_conv_dilated_dispatch
  - `vllm/models/qwen4_exp/amd/qsa.py` modified +14/-110 (124 lines); hunks: -11,6 +11,7; -27,11 +28,7; symbols: get_kv_cache_config, _run_qsa, attend_gated, forward
  - `vllm/models/qwen4_exp/amd/ops/hc.py` modified +5/-109 (114 lines); hunks: -6,7 +6,6; -52,7 +51,7 @@ def _grouped_gemma_rmsnorm_kernel(; symbols: _grouped_gemma_rmsnorm_kernel, _grouped_gemma_rmsnorm, grouped_gemma_rmsnorm, _hc_silu_kernel
  - `tests/models/qwen4_exp/test_ple.py` modified +7/-63 (70 lines); hunks: -2938,23 +2938,11 @@ def _build_amd_ngram_embedding(; -3025,7 +3013,7 @@ def test_amd_pinned_embedding_prefetch_machinery_is_lazy(; symbols: _build_amd_ngram_embedding, test_amd_pinned_embedding_prefetch_machinery_is_lazy, test_amd_pinned_embedding_output_written_under_compile, lookup
  - `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +4/-41 (45 lines); hunks: -35,16 +35,12; -68,8 +64,6 @@ def _hc_two_stage_combine_and_mix(; symbols: _hc_two_stage_combine_and_mix, _hc_two_stage_combine_and_mix_fake, combine_and_mix
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/ple_layer.py
@@ -8,6 +8,7 @@
+from vllm.compilation.breakable_cudagraph import eager_break_during_capture
@@ -33,7 +34,6 @@
-from vllm.utils.torch_utils import direct_register_custom_op
@@ -188,7 +188,6 @@ def __init__(
-        layer_name: str,
@@ -198,7 +197,6 @@ def __init__(
diff -- vllm/models/qwen4_exp/amd/qsa.py
@@ -11,6 +11,7 @@
+from vllm.compilation.breakable_cudagraph import eager_break_during_capture
@@ -27,11 +28,7 @@
-    LayerNameType,
-    _encode_layer_name,
-    _resolve_layer_name,
-    direct_register_custom_op,
diff -- vllm/models/qwen4_exp/amd/ops/hc.py
@@ -6,7 +6,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/ple_layer.py` modified +19/-169; `vllm/models/qwen4_exp/amd/qsa.py` modified +14/-110; `vllm/models/qwen4_exp/amd/ops/hc.py` modified +5/-109; `vllm/models/qwen4_exp/amd/hyperconnection.py` modified +4/-41; `vllm/models/qwen4_exp/amd/mtp.py` modified +6/-25
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +7/-63; `tests/models/qwen4_exp/test_tpsp.py` modified +1/-37; `tests/models/qwen4_exp/test_qsa_amd.py` modified +0/-24
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_tpsp.py`, `tests/models/qwen4_exp/test_qsa_amd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73057 - [Perf][Qwen4Exp] Enable CuTe-DSL skinny GEMM on SM80 and add Qwen4-35B-A3B plans

- Link: https://github.com/vllm-project/vllm/pull/73057
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `a7969e711d0c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +164/-6, 252 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +96/-1 (97 lines); hunks: -1,6 +1,6; -869,12 +869,107.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +96/-1 (97 lines); hunks: -1,6 +1,6; -869,12 +869,107
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -1,6 +1,6 @@
-"""Qwen4Exp decode GEMM selection on Hopper and Blackwell.
+"""Qwen4Exp decode GEMM selection on Ampere, Hopper, and Blackwell.
@@ -869,12 +869,107 @@
+# A800 (SM80) plans for Qwen4-35B-A3B TP=1, selected by CUDA graph replay
+# measurements over M={1, 2, 3, 4, 6, 8, 12, 16}. Only points that beat
+# F.linear in both hot-cache and L2-flush measurements without aux-stream
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +96/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #73269 - [Perf][Qwen4Exp] Add SM89 TP=1 skinny GEMM plans for Qwen4-35B-A3B

- Link: https://github.com/vllm-project/vllm/pull/73269
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; associated commits `28197184769b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +132/-2, 182 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +79/-1 (80 lines); hunks: -1,6 +1,6; -963,12 +963,90.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +79/-1 (80 lines); hunks: -1,6 +1,6; -963,12 +963,90
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
@@ -1,6 +1,6 @@
-"""Qwen4Exp decode GEMM selection on Ampere, Hopper, and Blackwell.
+"""Qwen4Exp decode GEMM selection on Ampere, Ada, Hopper, and Blackwell.
@@ -963,12 +963,90 @@
+# Ada (RTX 4090 / SM89) plans for Qwen4-35B-A3B TP=1. Shared-expert GEMMs
+# overlap routed MoE on the aux stream and are omitted based on E2E ablation.
+QWEN4_EXP_SM89_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` modified +79/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59848 - [Bugfix][Qwen4Exp] Pin the offloaded PLE table at its exact size

- Link: https://github.com/vllm-project/vllm/pull/59848
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`; associated commits `5518b85794cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +66/-0, 126 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +59/-0 (59 lines); hunks: -7,10 +7,13; -22,6 +25,7; symbols: _lookup_ple_embedding_from_pinned_kernel, _unregister_host_table, _registered_host_table, Qwen4ExpPLEPinnedHostEmbedding, touching `_lookup_ple_embedding_from_pinned_kernel, _unregister_host_table, _registered_host_table`; `tests/models/qwen4_exp/test_ple.py` modified +7/-0 (7 lines); hunks: -1058,6 +1058,9 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_th...; -1072,6 +1075,7 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_th...; symbols: test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva, touching `test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva`.
- Code diff details:
  - `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +59/-0 (59 lines); hunks: -7,10 +7,13; -22,6 +25,7; symbols: _lookup_ple_embedding_from_pinned_kernel, _unregister_host_table, _registered_host_table, Qwen4ExpPLEPinnedHostEmbedding
  - `tests/models/qwen4_exp/test_ple.py` modified +7/-0 (7 lines); hunks: -1058,6 +1058,9 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_th...; -1072,6 +1075,7 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_th...; symbols: test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -7,10 +7,13 @@
+import mmap
+import weakref
+import numpy as np
@@ -22,6 +25,7 @@
+from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
@@ -55,6 +59,7 @@
diff -- tests/models/qwen4_exp/test_ple.py
@@ -1058,6 +1058,9 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva(
+    torch.cuda.init()  # host_memory_stats() is empty before CUDA init
+    # Requests torch's pinned allocator has served, cache hits included.
+    pinned_before = torch.cuda.host_memory_stats().get("active_requests.allocated", 0)
@@ -1072,6 +1075,7 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva(
+    pinned_after = torch.cuda.host_memory_stats().get("active_requests.allocated", 0)
@@ -1094,6 +1098,9 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +59/-0
  - tests: `tests/models/qwen4_exp/test_ple.py` modified +7/-0
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73348 - [Perf][Qwen4Exp] Use the Triton HC up+gate-mix kernel on SM120 above 32 tokens

- Link: https://github.com/vllm-project/vllm/pull/73348
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; associated commits `4d8cfab15c5c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-3, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +6/-3 (9 lines); hunks: -251,10 +251,13 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Te...; symbols: _up_gate_mix, touching `_up_gate_mix`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +6/-3 (9 lines); hunks: -251,10 +251,13 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Te...; symbols: _up_gate_mix
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -251,10 +251,13 @@ def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
-        if not lora and sm120 and self._use_hc_up_gate_mix_small_m and num_tokens <= 32:
-            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
+        if not lora and sm120:
+            if self._use_hc_up_gate_mix_small_m and num_tokens <= 32:
+                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
-            return hc_up_gate_mix_small_m(lowrank, xn, w_up)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +6/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #73459 - [Model][Hardware] Qwen4Exp: enable the NVFP4 KV cache on SM80/SM86

- Link: https://github.com/vllm-project/vllm/pull/73459
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `479741e5b406`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +47/-30, 214 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` modified +25/-8 (33 lines); hunks: -20,17 +20,32; -60,6 +75,7 @@ def _store_nvfp4_kernel(; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache, touching `_store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache`; `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` modified +12/-2 (14 lines); hunks: -177,6 +177,7 @@ def _qsa_prepare_kernel(; -246,9 +247,17 @@ def _qsa_prepare_kernel(; symbols: _qsa_prepare_kernel, qsa_prepare, touching `_qsa_prepare_kernel, qsa_prepare`; `tests/models/qwen4_exp/test_qsa_reference.py` modified +5/-8 (13 lines); hunks: -46,10 +46,6; -447,7 +443,6 @@ def _qsa_sparse_paged_attention_reference(; symbols: _qsa_sparse_paged_attention_reference, test_qsa_nvfp4_paged_cache_matches_reference, nvfp4_reader_inputs, position_row, touching `_qsa_sparse_paged_attention_reference, test_qsa_nvfp4_paged_cache_matches_reference, nvfp4_reader_inputs`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +5/-6 (11 lines); hunks: -299,7 +299,7 @@ def build(; -449,7 +449,7 @@ def __init__(; symbols: build, __init__, touching `build, __init__`.
- Code diff details:
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` modified +25/-8 (33 lines); hunks: -20,17 +20,32; -60,6 +75,7 @@ def _store_nvfp4_kernel(; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` modified +12/-2 (14 lines); hunks: -177,6 +177,7 @@ def _qsa_prepare_kernel(; -246,9 +247,17 @@ def _qsa_prepare_kernel(; symbols: _qsa_prepare_kernel, qsa_prepare
  - `tests/models/qwen4_exp/test_qsa_reference.py` modified +5/-8 (13 lines); hunks: -46,10 +46,6; -447,7 +443,6 @@ def _qsa_sparse_paged_attention_reference(; symbols: _qsa_sparse_paged_attention_reference, test_qsa_nvfp4_paged_cache_matches_reference, nvfp4_reader_inputs, position_row
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +5/-6 (11 lines); hunks: -299,7 +299,7 @@ def build(; -449,7 +449,7 @@ def __init__(; symbols: build, __init__
  - `tests/models/qwen4_exp/test_qsa_prepare.py` modified +0/-6 (6 lines); hunks: -36,10 +36,6; -195,7 +191,6 @@ def _check_main_outputs(main: dict, q_out, gate_out, rope, p...; symbols: _make_block_table, _check_main_outputs
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py
@@ -20,17 +20,32 @@
-def _store_qat_row(dst, x, HEAD_DIM: tl.constexpr):
+def _store_qat_row(dst, x, HEAD_DIM: tl.constexpr, NATIVE_E4M3: tl.constexpr):
-    scale = tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0).to(tl.float8e4nv)
-    scale_bytes = tl.where(
-        amax < float("inf"), scale.to(tl.uint8, bitcast=True), 0x7F
-    ).to(tl.uint8)
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py
@@ -177,6 +177,7 @@ def _qsa_prepare_kernel(
+    NATIVE_E4M3: tl.constexpr,
@@ -246,9 +247,17 @@ def _qsa_prepare_kernel(
-                    _store_qat_row(dst, key.to(tl.bfloat16).to(tl.float32), MAIN_D)
-                        dst + MAIN_D // 2 + MAIN_D // 16, v.to(tl.float32), MAIN_D
+                        dst,
+                        key.to(tl.bfloat16).to(tl.float32),
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -46,10 +46,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` modified +25/-8; `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` modified +12/-2; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +5/-6
  - tests: `tests/models/qwen4_exp/test_qsa_reference.py` modified +5/-8; `tests/models/qwen4_exp/test_qsa_prepare.py` modified +0/-6
- Risk and verification: The selected diff files include tests in `tests/models/qwen4_exp/test_qsa_reference.py`, `tests/models/qwen4_exp/test_qsa_prepare.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73121 - [Bugfix][LoRA] Fix lm_head-only LoRA warmup and enable lm_head LoRA on Qwen4Exp

- Link: https://github.com/vllm-project/vllm/pull/73121
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/xpu/model.py`; associated commits `c9f30c6ebcc0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +66/-15, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/qwen4_exp/amd/model.py` modified +5/-0 (5 lines); hunks: -694,6 +694,11 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM, touching `Qwen4ExpForCausalLM`; `vllm/models/qwen4_exp/nvidia/model.py` modified +5/-0 (5 lines); hunks: -811,6 +811,11 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM, touching `Qwen4ExpForCausalLM`; `vllm/models/qwen4_exp/xpu/model.py` modified +5/-0 (5 lines); hunks: -795,6 +795,11 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM, touching `Qwen4ExpForCausalLM`.
- Code diff details:
  - `vllm/models/qwen4_exp/amd/model.py` modified +5/-0 (5 lines); hunks: -694,6 +694,11 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM
  - `vllm/models/qwen4_exp/nvidia/model.py` modified +5/-0 (5 lines); hunks: -811,6 +811,11 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM
  - `vllm/models/qwen4_exp/xpu/model.py` modified +5/-0 (5 lines); hunks: -795,6 +795,11 @@ class Qwen4ExpForCausalLM(; symbols: Qwen4ExpForCausalLM
- Key code excerpts:

```diff
diff -- vllm/models/qwen4_exp/amd/model.py
@@ -694,6 +694,11 @@ class Qwen4ExpForCausalLM(
+    # Maps PEFT lm_head LoRA targets onto vLLM embedding wrappers.
+    embedding_modules = {
+        "embed_tokens": "input_embeddings",
+        "lm_head": "output_embeddings",
+    }
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -811,6 +811,11 @@ class Qwen4ExpForCausalLM(
+    # Maps PEFT lm_head LoRA targets onto vLLM embedding wrappers.
+    embedding_modules = {
+        "embed_tokens": "input_embeddings",
+        "lm_head": "output_embeddings",
+    }
diff -- vllm/models/qwen4_exp/xpu/model.py
@@ -795,6 +795,11 @@ class Qwen4ExpForCausalLM(
+    # Maps PEFT lm_head LoRA targets onto vLLM embedding wrappers.
+    embedding_modules = {
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/qwen4_exp/amd/model.py` modified +5/-0; `vllm/models/qwen4_exp/nvidia/model.py` modified +5/-0; `vllm/models/qwen4_exp/xpu/model.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/nvidia/model.py`, `vllm/models/qwen4_exp/xpu/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72527 - [Bugfix][ROCm][Qwen4Exp] Pin the offloaded PLE table at its exact size on ROCm

- Link: https://github.com/vllm-project/vllm/pull/72527
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_ple.py`, `vllm/models/qwen4_exp/common/ngram_embedding.py`; associated commits `b052dcda175e`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +3/-4, 21 patch lines available.

- `tests/models/qwen4_exp/test_ple.py` modified +2/-3 (5 lines); hunks: -1098,9 +1098,8 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_th...; symbols: test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva
- `vllm/models/qwen4_exp/common/ngram_embedding.py` modified +1/-1 (2 lines); hunks: -722,7 +722,7 @@ def _registered_host_table(; symbols: _registered_host_table

```diff
diff -- tests/models/qwen4_exp/test_ple.py
@@ -1098,9 +1098,8 @@ def test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva(
-    if current_platform.is_cuda():
-        # Pinned at its exact size, not through torch's power-of-two allocator.
-        assert pinned_after == pinned_before
+    # Pinned at its exact size, not through torch's power-of-two allocator.
+    assert pinned_after == pinned_before
diff -- vllm/models/qwen4_exp/common/ngram_embedding.py
@@ -722,7 +722,7 @@ def _registered_host_table(
-    if num_bytes == 0 or not current_platform.is_cuda():
+    if num_bytes == 0 or not current_platform.is_cuda_alike():
```

### PR #72647 - [Qwen4Exp] cleanup qwen_sparse_attention layer type

- Link: https://github.com/vllm-project/vllm/pull/72647
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/xpu/model.py`, `vllm/models/qwen4_exp/xpu/mtp.py`; associated commits `4e91ab8e1fcf`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +4/-8, 47 patch lines available.

- `vllm/models/qwen4_exp/xpu/model.py` modified +3/-7 (10 lines); hunks: -95,10 +95,6; -296,7 +292,7 @@ def __init__(; symbols: without_modelopt_fp4, __init__, forward
- `vllm/models/qwen4_exp/xpu/mtp.py` modified +1/-1 (2 lines); hunks: -253,7 +253,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__

```diff
diff -- vllm/models/qwen4_exp/xpu/model.py
@@ -95,10 +95,6 @@
-# Transformers v5.18 renamed `qwen_sparse_attention` to `indexed_attention`
-# TODO: Delete qwen_... once Transformers 5.18.0 is the minimum required version.
-_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention")
@@ -296,7 +292,7 @@ def __init__(
-        elif layer_type in _QSA_LAYER_TYPES:
+        elif layer_type == "indexed_attention":
diff -- vllm/models/qwen4_exp/xpu/mtp.py
@@ -253,7 +253,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-                    layer_type="qwen_sparse_attention",
+                    layer_type="indexed_attention",
```

### PR #74492 - [Bugfix][Qwen4Exp] Fit the QSA indexer prefill tile to shared memory

- Link: https://github.com/vllm-project/vllm/pull/74492
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`; associated commits `0558379cef55`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +8/-4, 20 patch lines available.

- `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +8/-4 (12 lines); hunks: -421,11 +421,15 @@ def _prefill_logits(; symbols: _prefill_logits

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
@@ -421,11 +421,15 @@ def _prefill_logits(
-    # tuned on GB300
-    if k_cache.dtype == torch.float8_e4m3fn:
-        TILE_R, STAGES, num_warps = 32, 2, 8
+    if current_platform.is_device_capability_family(100):
+        # tuned on GB300
+        if k_cache.dtype == torch.float8_e4m3fn:
```

### PR #74467 - [Qwen4] Allow the NVFP4 KV cache for any Qwen4Exp architecture name

- Link: https://github.com/vllm-project/vllm/pull/74467
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/xpu/qsa.py`; associated commits `6dc4948ac442`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +0/-26, 40 patch lines available.

- `vllm/models/qwen4_exp/nvidia/qsa.py` modified +0/-13 (13 lines); hunks: -742,19 +742,6 @@ def __init__(; symbols: __init__
- `vllm/models/qwen4_exp/xpu/qsa.py` modified +0/-13 (13 lines); hunks: -410,19 +410,6 @@ def __init__(; symbols: __init__

```diff
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -742,19 +742,6 @@ def __init__(
-        if cache_config.cache_dtype == "nvfp4":
-            architecture = model_config.architecture
-            speculative_config = vllm_config.speculative_config
-            if (
-                architecture == "Qwen4ExpMTP"
-                and speculative_config is not None
diff -- vllm/models/qwen4_exp/xpu/qsa.py
@@ -410,19 +410,6 @@ def __init__(
-        if cache_config.cache_dtype == "nvfp4":
-            architecture = model_config.architecture
-            speculative_config = vllm_config.speculative_config
-            if (
-                architecture == "Qwen4ExpMTP"
-                and speculative_config is not None
```

### PR #74707 - [HiSparse][Qwen4Exp] Support HiSparse with the NVFP4 QSA KV cache

- Link: https://github.com/vllm-project/vllm/pull/74707
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `243ad344ad2d`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +281/-64, 610 patch lines available.

- `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` modified +116/-53 (169 lines); hunks: -1,8 +1,8; -48,7 +48,19 @@ def _e2m1_to_fp16(packed):; symbols: _e2m1_to_fp16, _load_qat_rows, _e2m1_nibble_to_fp16
- `tests/models/qwen4_exp/test_qsa_reference.py` modified +106/-3 (109 lines); hunks: -54,6 +54,10; -77,18 +81,35; symbols: test_qsa_hisparse_starts_with_automatic_cache_layout, run, test_qsa_nvfp4_triton_correctness, test_qsa_attention_consumes_hisparse_physical_indices
- `vllm/models/qwen4_exp/nvidia/qsa.py` modified +29/-7 (36 lines); hunks: -455,14 +455,12 @@ def __init__(; -518,7 +516,7 @@ def forward(; symbols: __init__, kv_view, do_kv_cache_update, forward
- `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +17/-1 (18 lines); hunks: -92,7 +92,10 @@ def block_table_for(prefix: str) -> torch.Tensor:; -106,6 +109,19 @@ def block_table_for(prefix: str) -> torch.Tensor:; symbols: block_table_for

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py
@@ -1,8 +1,8 @@
-"""Triton QSA attention with the NVFP4 KV cache, used on SM11x-12x. The cache
-layout is from `qsa_nvfp4._store_qat_row`: packed E2M1, then one E4M3 scale
-per 16 values."""
+"""Triton QSA attention with the NVFP4 KV cache, used on SM11x-12x and for
+HiSparse. The cache layout is from `qsa_nvfp4._store_qat_row`: packed E2M1,
+then one E4M3 scale per 16 values."""
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -54,6 +54,10 @@
+requires_triton_nvfp4_kernel = pytest.mark.skipif(
+    not current_platform.has_device_capability(90),
+    reason="The Triton NVFP4 kernel serves HiSparse on SM90+",
+)
@@ -77,18 +81,35 @@
+@pytest.mark.parametrize("kv_cache_dtype", ["fp8_e4m3", "nvfp4"])
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -455,14 +455,12 @@ def __init__(
```

### PR #74416 - [Perf][Qwen4Exp] Enable Blackwell FP8 QSA sparse attention and tune Split-K on SM121

- Link: https://github.com/vllm-project/vllm/pull/74416
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py`; associated commits `6cf3898dfe25`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +59/-4, 124 patch lines available.

- `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` modified +32/-4 (36 lines); hunks: -1,6 +1,6; -10,6 +10,8; symbols: _is_sm100_family, _is_sm121, _qsa_sparse_paged_decode_kernel, use_fp8_decode_kernel
- `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +27/-0 (27 lines); hunks: -25,6 +25,12 @@ def _is_sm120() -> bool:; -600,6 +606,25 @@ def _select_sm120_config(; symbols: _is_sm120, _is_sm121, _maybe_dequant, _select_sm120_config

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py
@@ -1,6 +1,6 @@
-"""Blackwell (sm_100/sm_103) fp8 path for QSA sparse attention.
+"""Blackwell (sm_100/sm_103 and sm_121) fp8 path for QSA sparse attention.
@@ -10,6 +10,8 @@
+from functools import lru_cache
@@ -30,6 +32,12 @@ def _is_sm100_family() -> bool:
+@lru_cache(maxsize=1)
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -25,6 +25,12 @@ def _is_sm120() -> bool:
+@lru_cache(maxsize=1)
+def _is_sm121() -> bool:
+    """True on sm_121 (DGX Spark GB10): selects the 48-SM sm_121 tuning table."""
+    return current_platform.get_device_capability() == (12, 1)
@@ -600,6 +606,25 @@ def _select_sm120_config(
+def _select_sm121_config(base_programs: int) -> tuple[int, int, int]:
```

### PR #71918 - [Bugfix][Qwen4Exp][LoRA] Guard fused hc_down_silu path against LoRA-wrapped linear

- Link: https://github.com/vllm-project/vllm/pull/71918
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/nvidia/hyperconnection.py`; associated commits `366fffe9d733`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +5/-2, 22 patch lines available.

- `vllm/models/qwen4_exp/nvidia/hyperconnection.py` modified +5/-2 (7 lines); hunks: -199,16 +199,19 @@ def _down_and_inject(; symbols: _down_and_inject

```diff
diff -- vllm/models/qwen4_exp/nvidia/hyperconnection.py
@@ -199,16 +199,19 @@ def _down_and_inject(
-        use_sm100 = self._use_hc_down_silu_sm100 and isinstance(
+        # LoRA wraps the module after __init__; its delta must not be skipped.
+        is_plain_linear = isinstance(
+        use_sm100 = self._use_hc_down_silu_sm100 and is_plain_linear
-            self._use_hc_down_silu
+            is_plain_linear
```

### PR #57294 - [CPU] Add Qwen3.8-Flash-Next CPU backend

- Link: https://github.com/vllm-project/vllm/pull/57294
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_qwen4_exp_cpu_kernels.py`, `tests/models/qwen4_exp/test_model_cpu.py`, `vllm/models/qwen4_exp/__init__.py`, `vllm/models/qwen4_exp/common/qsa_indexer.py`, `vllm/models/qwen4_exp/cpu/__init__.py` and 18 files; associated commits `ece69698e024`
- Generated inventory (not a manual audit): GitHub files API, 43 files, +9298/-387, 10193 patch lines available.

- `vllm/models/qwen4_exp/cpu/model.py` added +1011/-0 (1011 lines); hunks: -0,0 +1,1011; symbols: _remap_qsa_cache_scale_name, Qwen4ExpSparseMoeBlock, __init__, _fused_expert_block_shape
- `vllm/models/qwen4_exp/cpu/qsa.py` added +624/-0 (624 lines); hunks: -0,0 +1,624; symbols: _can_use_amx_qsa, _split_amx_kv_cache, Qwen4ExpQSACPUMetadata, Qwen4ExpQSACPUMetadataBuilder
- `vllm/models/qwen4_exp/cpu/ops/ple.py` added +603/-0 (603 lines); hunks: -0,0 +1,603; symbols: _require_cpu_triton, _ple_ngram_ids_kernel, _ple_ngram_ids, _ple_ngram_ids_fake
- `vllm/models/qwen4_exp/cpu/ngram_embedding.py` added +436/-0 (436 lines); hunks: -0,0 +1,436; symbols: Qwen4ExpPLEMxfp8EmbeddingMethod, create_weights, embedding, dequantize
- `vllm/models/qwen4_exp/cpu/mtp.py` added +428/-0 (428 lines); hunks: -0,0 +1,428; symbols: _remap_ignored_layers, _remap_quantized_layers, _remap_mtp_weight_name, _make_draft_vllm_config
- `vllm/models/qwen4_exp/cpu/ple_layer.py` added +371/-0 (371 lines); hunks: -0,0 +1,371; symbols: Qwen4ExpPLELayer, __init__, mamba_type, is_kv_cache_tp_replicated
- `vllm/models/qwen4_exp/cpu/qsa_indexer.py` added +318/-0 (318 lines); hunks: -0,0 +1,318; symbols: _mrope_axes, apply_qsa_rope, QSAIndexer, __init__
- `vllm/models/qwen4_exp/cpu/hyperconnection.py` added +273/-0 (273 lines); hunks: -0,0 +1,273; symbols: GatedResidual, __init__, _down_proj, process_weights_after_loading

```diff
diff -- vllm/models/qwen4_exp/cpu/model.py
@@ -0,0 +1,1011 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Qwen4Exp model."""
+from collections.abc import Iterable
+from itertools import islice
+from typing import ClassVar
diff -- vllm/models/qwen4_exp/cpu/qsa.py
@@ -0,0 +1,624 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""CPU QSA owner backed by AMX dense (`CPU_ATTN`) and sparse attention kernels."""
+from __future__ import annotations
+from dataclasses import dataclass
+from typing import ClassVar, cast
diff -- vllm/models/qwen4_exp/cpu/ops/ple.py
@@ -0,0 +1,603 @@
```

### PR #75342 - [Bugfix][Qwen4Exp] Don't read the QSA ring from the null block

- Link: https://github.com/vllm-project/vllm/pull/75342
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_prepare.py`, `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`, `vllm/models/qwen4_exp/amd/ops/qsa_prepare.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py` and 7 files; associated commits `e4ea001a6e71`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +91/-13, 175 patch lines available.

- `tests/models/qwen4_exp/test_qsa_prepare.py` modified +80/-2 (82 lines); hunks: -39,9 +39,9; -447,3 +447,81 @@ def test_qsa_fused_prepare_matches_unfused(; symbols: _make_block_table, test_qsa_fused_prepare_matches_unfused, test_qsa_prepare_ignores_a_ring_on_the_null_block, compress
- `tests/models/qwen4_exp/test_qsa_reference.py` modified +6/-6 (12 lines); hunks: -3067,13 +3067,13 @@ def position_row(request: int, position: int) -> torch.T...; -3142,15 +3142,15 @@ def position_row(request: int, position: int) -> torch.T...; symbols: position_row
- `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +1/-1 (2 lines); hunks: -679,7 +679,7 @@ def _compress_qsa_groups_kernel(; symbols: _compress_qsa_groups_kernel
- `vllm/models/qwen4_exp/amd/ops/qsa_prepare.py` modified +1/-1 (2 lines); hunks: -369,7 +369,7 @@ def _qsa_prepare_kernel(; symbols: _qsa_prepare_kernel
- `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def _compress_qsa_groups_kernel(; symbols: _compress_qsa_groups_kernel
- `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` modified +1/-1 (2 lines); hunks: -371,7 +371,7 @@ def _qsa_prepare_kernel(; symbols: _qsa_prepare_kernel
- `vllm/models/qwen4_exp/xpu/ops/qsa.py` modified +1/-1 (2 lines); hunks: -562,7 +562,7 @@ def _compress_qsa_groups_kernel(; symbols: _compress_qsa_groups_kernel

```diff
diff -- tests/models/qwen4_exp/test_qsa_prepare.py
@@ -39,9 +39,9 @@
-    num_blocks = sum(block_counts)
+    num_blocks = 1 + sum(block_counts)  # block 0 is the null block
-    physical_blocks = torch.randperm(num_blocks)
+    physical_blocks = 1 + torch.randperm(num_blocks - 1)
@@ -447,3 +447,81 @@ def test_qsa_fused_prepare_matches_unfused(
+@requires_qsa_kernels
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -3067,13 +3067,13 @@ def position_row(request: int, position: int) -> torch.Tensor:
-        [[1], [0]], dtype=torch.int32, device="cuda"
+        [[1], [2]], dtype=torch.int32, device="cuda"
-        2, 4, 1, head_dim, dtype=torch.bfloat16, device="cuda"
+        3, 4, 1, head_dim, dtype=torch.bfloat16, device="cuda"
-    rope_cache = torch.zeros(2, 4, 1, 3, dtype=torch.int64, device="cuda")
-    for request, position, block in ((0, 0, 1), (0, 1, 1), (1, 4, 0)):
diff -- vllm/models/qwen4_exp/amd/ops/qsa.py
@@ -679,7 +679,7 @@ def _compress_qsa_groups_kernel(
```

### PR #74647 - [Model Loader] Skip target-only checkpoint shards for Qwen4Exp MTP

- Link: https://github.com/vllm-project/vllm/pull/74647
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/qwen4_exp/amd/mtp.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`, `vllm/models/qwen4_exp/xpu/mtp.py`; associated commits `9a36bb3be166`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +30/-15, 75 patch lines available.

- `vllm/models/qwen4_exp/amd/mtp.py` modified +10/-5 (15 lines); hunks: -461,14 +461,19 @@ def compute_logits(; symbols: compute_logits, is_unused_checkpoint_weight, load_weights, remap_weight_names
- `vllm/models/qwen4_exp/nvidia/mtp.py` modified +10/-5 (15 lines); hunks: -514,14 +514,19 @@ def compute_logits(; symbols: compute_logits, is_unused_checkpoint_weight, load_weights, remap_weight_names
- `vllm/models/qwen4_exp/xpu/mtp.py` modified +10/-5 (15 lines); hunks: -499,14 +499,19 @@ def compute_logits(; symbols: compute_logits, is_unused_checkpoint_weight, load_weights, remap_weight_names

```diff
diff -- vllm/models/qwen4_exp/amd/mtp.py
@@ -461,14 +461,19 @@ def compute_logits(
+    @classmethod
+    def is_unused_checkpoint_weight(cls, name: str) -> bool:
+        # lm_head and embed_tokens are shared from the target model.
+        remapped_name = _remap_mtp_weight_name(name)
+        return remapped_name is None or remapped_name.startswith(
+            ("lm_head.", "model.embed_tokens.")
diff -- vllm/models/qwen4_exp/nvidia/mtp.py
@@ -514,14 +514,19 @@ def compute_logits(
+    @classmethod
+    def is_unused_checkpoint_weight(cls, name: str) -> bool:
+        # lm_head and embed_tokens are shared from the target model.
+        remapped_name = _remap_mtp_weight_name(name)
+        return remapped_name is None or remapped_name.startswith(
+            ("lm_head.", "model.embed_tokens.")
diff -- vllm/models/qwen4_exp/xpu/mtp.py
@@ -499,14 +499,19 @@ def compute_logits(
```

### PR #70126 - [ROCm][Perf][Qwen4Exp] QSA: FP8 K/V sparse attention launch table for 128-CU gfx950 (MI350P)

- Link: https://github.com/vllm-project/vllm/pull/70126
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`; associated commits `c9bfc2731f9e`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +79/-2, 136 patch lines available.

- `tests/models/qwen4_exp/test_qsa_amd.py` modified +40/-1 (41 lines); hunks: -27,6 +27,7; -740,9 +741,44 @@ def top_block_selected(selection: torch.Tensor) -> bool:; symbols: top_block_selected, test_qsa_fp8_few_cus_profile, test_qsa_sparse_paged_attention_matches_reference, test_qsa_sparse_paged_attention_fp8_large_queries
- `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +39/-1 (40 lines); hunks: -15,6 +15,7; -24,6 +25,38; symbols: _fp8_few_cus_profile, _qsa_mqa_paged_kernel, qsa_sparse_paged_attention

```diff
diff -- tests/models/qwen4_exp/test_qsa_amd.py
@@ -27,6 +27,7 @@
+from vllm.utils.platform_utils import num_compute_units
@@ -740,9 +741,44 @@ def top_block_selected(selection: torch.Tensor) -> bool:
+@pytest.mark.parametrize(
+    "cdna_version,num_cus,base_programs,expected",
+    [
+        # MI350P: one (block_n, splits, warps) per program band.
diff -- vllm/models/qwen4_exp/amd/ops/qsa.py
@@ -15,6 +15,7 @@
+from vllm.utils.platform_utils import num_compute_units
@@ -24,6 +25,38 @@
+# FP8 K/V sparse attention on 128-CU CDNA4 (MI350P): (programs below, block_n,
+# splits, warps) by programs before splitting. Entries without a profile keep
+# the CDNA4 rule. Just above 512 programs one split is slower than the CDNA4
+# rule, and up to 768 slower than two splits.
```

### PR #72364 - [Model][SpecDecode] Enable auxiliary hidden states and DSpark/DFlash speculative decoding for Qwen4Exp

- Link: https://github.com/vllm-project/vllm/pull/72364
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_config.py`, `vllm/models/qwen4_exp/amd/model.py`, `vllm/models/qwen4_exp/common/hyperconnection.py`, `vllm/models/qwen4_exp/nvidia/model.py`; associated commits `d49ef3b98dda`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +266/-73, 701 patch lines available.

- `vllm/models/qwen4_exp/amd/model.py` modified +70/-26 (96 lines); hunks: -29,11 +29,13; -70,6 +72,7; symbols: forward, update_physical_experts_metadata, Qwen4ExpModel
- `vllm/models/qwen4_exp/nvidia/model.py` modified +64/-25 (89 lines); hunks: -33,11 +33,13; -74,6 +76,7; symbols: forward, update_physical_experts_metadata, Qwen4ExpModel
- `tests/models/qwen4_exp/test_config.py` modified +41/-6 (47 lines); hunks: -11,7 +11,7; -23,11 +23,13; symbols: _text_config, test_qwen4_moe_checkpoint_config_loads, qwen4_model_config
- `vllm/models/qwen4_exp/common/hyperconnection.py` modified +33/-0 (33 lines); hunks: -252,9 +252,42 @@ def combine(; symbols: combine, resolve_aux_hidden_state_source

```diff
diff -- vllm/models/qwen4_exp/amd/model.py
@@ -29,11 +29,13 @@
+    EagleModelMixin,
+    SupportsEagle3,
@@ -70,6 +72,7 @@
+    sp_all_gather_packed,
@@ -80,7 +83,10 @@
-from ..common.hyperconnection import is_hc_sequence_parallel_enabled
diff -- vllm/models/qwen4_exp/nvidia/model.py
@@ -33,11 +33,13 @@
+    EagleModelMixin,
+    SupportsEagle3,
@@ -74,6 +76,7 @@
+    sp_all_gather_packed,
@@ -86,7 +89,10 @@
-from ..common.hyperconnection import is_hc_sequence_parallel_enabled
diff -- tests/models/qwen4_exp/test_config.py
@@ -11,7 +11,7 @@
```

### PR #73048 - [ROCm][Perf][Qwen4Exp] QSA sparse attention: stop at the last selected index

- Link: https://github.com/vllm-project/vllm/pull/73048
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_amd.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`; associated commits `63ccf8103bda`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +50/-17, 122 patch lines available.

- `tests/models/qwen4_exp/test_qsa_amd.py` modified +31/-14 (45 lines); hunks: -780,7 +780,7 @@ def test_qsa_fp8_few_cus_profile(; -790,19 +790,25 @@ def test_qsa_fp8_few_cus_profile(; symbols: test_qsa_fp8_few_cus_profile, test_qsa_sparse_paged_attention_matches_reference
- `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +19/-3 (22 lines); hunks: -403,12 +403,31 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; -443,9 +462,6 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _qsa_sparse_paged_gqa_splitk_kernel

```diff
diff -- tests/models/qwen4_exp/test_qsa_amd.py
@@ -780,7 +780,7 @@ def test_qsa_fp8_few_cus_profile(
-    "num_rows,num_query_heads,num_kv_heads,page_size",
+    "num_rows,num_query_heads,num_kv_heads,page_size,first_chunk",
@@ -790,19 +790,25 @@ def test_qsa_fp8_few_cus_profile(
-        pytest.param(1, 24, 2, 1792, id="tp1_p2"),
-        pytest.param(257, 24, 2, 1792, id="tp1_p514"),
-        pytest.param(16, 12, 1, 1792, id="tp2_p16"),
diff -- vllm/models/qwen4_exp/amd/ops/qsa.py
@@ -403,12 +403,31 @@ def _qsa_sparse_paged_gqa_splitk_kernel(
+    SCAN_BLOCK: tl.constexpr = 256,
+    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
+    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
+    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
+    # Avoid loading padding rows at positions < topk
+    split_start = split_tile_start * BLOCK_N
```

### PR #74773 - [Bugfix][Qwen4Exp] Serve split-K QSA partials from pre-reserved WorkspaceManager

- Link: https://github.com/vllm-project/vllm/pull/74773
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`; associated commits `039dd7652cd5`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +161/-36, 310 patch lines available.

- `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +79/-10 (89 lines); hunks: -17,6 +17,10; -737,6 +741,76 @@ def _select_config(; symbols: _select_config, alloc_qsa_splitk_partials, reserve_qsa_splitk_partials, max_qsa_splitk_partial_rows
- `vllm/models/qwen4_exp/nvidia/qsa.py` modified +50/-2 (52 lines); hunks: -67,6 +67,7; -83,7 +84,7; symbols: __init__, use_nvfp4_triton, max_splitk_partial_rows, kv_view
- `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` modified +28/-9 (37 lines); hunks: -9,7 +9,10; -312,6 +315,21 @@ def _launch_config(; symbols: _launch_config, max_nvfp4_splitk_partial_rows, _launch, launcher
- `vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py` modified +3/-10 (13 lines); hunks: -541,16 +541,9 @@ def qsa_sparse_paged_decode(; symbols: qsa_sparse_paged_decode
- `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +1/-5 (6 lines); hunks: -8,7 +8,6; -92,10 +91,7 @@ def block_table_for(prefix: str) -> torch.Tensor:; symbols: block_table_for

```diff
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa.py
@@ -17,6 +17,10 @@
+from vllm.v1.worker.workspace import (
+    current_workspace_manager,
+    is_workspace_manager_initialized,
+)
@@ -737,6 +741,76 @@ def _select_config(
+def alloc_qsa_splitk_partials(
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -67,6 +67,7 @@
+from .ops.qsa import max_qsa_splitk_partial_rows, reserve_qsa_splitk_partials
@@ -83,7 +84,7 @@
-from .ops.qsa_nvfp4_triton import qsa_nvfp4_triton
+from .ops.qsa_nvfp4_triton import max_nvfp4_splitk_partial_rows, qsa_nvfp4_triton
@@ -456,6 +457,42 @@ def __init__(
+    @property
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py
@@ -9,7 +9,10 @@
```

### PR #74770 - [HiSparse][Qwen4Exp] Give QSA kernels the standard paged inputs under HiSparse

- Link: https://github.com/vllm-project/vllm/pull/74770
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` and 10 files; associated commits `43f860815d37`
- Generated inventory (not a manual audit): GitHub files API, 17 files, +1144/-930, 3017 patch lines available.

- `vllm/models/qwen4_exp/nvidia/qsa.py` modified +151/-386 (537 lines); hunks: -5,7 +5,6; -46,40 +45,31; symbols: Qwen4ExpQSAQKVIndexerLinear, remap_shards, Qwen4ExpQSAFlashInferPrefillMetadata, Qwen4ExpQSANvidiaMetadata
- `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py` modified +330/-157 (487 lines); hunks: -1,113 +1,167; -120,24 +174,19 @@ def build_qsa_hisparse_index_group(; symbols: _expand_qsa_indices_kernel, _relabel_qsa_decode_kernel, QSADecodeRows, empty
- `tests/models/qwen4_exp/test_qsa_reference.py` modified +118/-167 (285 lines); hunks: -2025,7 +2025,7 @@ def test_qsa_block_expansion_correctness() -> None:; -2162,7 +2162,7 @@ def test_qsa_sparse_paged_attention_correctness(; symbols: test_qsa_block_expansion_correctness, test_qsa_sparse_paged_attention_correctness, test_qsa_flashinfer_prefill_correctness, test_qsa_fp8_kernel_correctness
- `vllm/models/qwen4_exp/nvidia/qsa_metadata.py` added +267/-0 (267 lines); hunks: -0,0 +1,267; symbols: QSAPagedRows, __getitem__, Qwen4ExpQSAFlashInferPrefillMetadata, Qwen4ExpQSANvidiaMetadata
- `vllm/models/qwen4_exp/nvidia/ops/qsa.py` modified +50/-114 (164 lines); hunks: -91,14 +91,14 @@ def _is_sm100() -> bool:; -116,7 +116,6 @@ def _qsa_sparse_paged_gqa_splitk_kernel(; symbols: _is_sm100, _qsa_sparse_paged_gqa_splitk_kernel
- `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` modified +37/-79 (116 lines); hunks: -1,8 +1,8; -92,14 +92,14 @@ def _load_qat_rows(rows, valid, HEAD_DIM: tl.constexpr, NATI...; symbols: _load_qat_rows, _qsa_nvfp4_splitk_kernel
- `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` modified +80/-3 (83 lines); hunks: -11,6 +11,11; -373,6 +378,81 @@ class _QSAPrimTSPlan:; symbols: _QSAPrimTSPlan, _expand_qsa_indices_kernel, expand_qsa_block_indices, qsa_nvfp4_paged_attention
- `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +4/-6 (10 lines); hunks: -90,6 +90,8 @@ def block_table_for(prefix: str) -> torch.Tensor:; -107,12 +109,10 @@ def block_table_for(prefix: str) -> torch.Tensor:; symbols: block_table_for

```diff
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -5,7 +5,6 @@
-from dataclasses import dataclass, replace
@@ -46,40 +45,31 @@
-    AttentionCGSupport,
-    AttentionMetadata,
-    CommonAttentionMetadata,
-from vllm.v1.attention.backends.utils import split_decodes_and_prefills
diff -- vllm/models/qwen4_exp/nvidia/qsa_hisparse.py
@@ -1,113 +1,167 @@
-"""HiSparse support for NVIDIA Qwen4Exp QSA (expanded-index path)."""
+"""HiSparse support for NVIDIA Qwen4Exp QSA.
-from collections.abc import Callable
-from dataclasses import dataclass
-from typing import TYPE_CHECKING
+HiSparse hands the QSA kernels the same inputs as the non-HiSparse path:
diff -- tests/models/qwen4_exp/test_qsa_reference.py
@@ -2025,7 +2025,7 @@ def test_qsa_block_expansion_correctness() -> None:
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
