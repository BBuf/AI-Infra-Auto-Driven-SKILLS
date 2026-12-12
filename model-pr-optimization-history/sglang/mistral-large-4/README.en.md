# SGLang Mistral Large 4 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `docs/src/snippets/configs/mistralai/mistral-large-4.jsx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B-NVFP4.json` | no retained PR matched this path |
| `python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B.json` | no retained PR matched this path |
| `python/sglang/srt/models/mistral_large_4.py` | [#47271](https://github.com/sgl-project/sglang/pull/47271) |

## PR Coverage Summary

- Git timeline checked through [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2) on 2026-12-12
- Git-traced PRs: 2
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 2
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-29 | [#47212](https://github.com/sgl-project/sglang/pull/47212) | merged | [Doc] cookbook: Add a new cookbook page (WIP) | `docs/src/snippets/configs/mistralai/mistral-large-4.jsx`, `docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx`, `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` |
| 2026-12-07 | [#47271](https://github.com/sgl-project/sglang/pull/47271) | merged | [Feat] Mistral-Large-4: add model support | `python/sglang/srt/models/mistral_large_4.py` |

## Per-PR Diff Audit Cards

### PR #47212 - [Doc] cookbook: Add a new cookbook page (WIP)

- Status/date: merged / 2026-10-29T13:42:13Z

The October cookbook gave users a release image and selectable deployment commands while model support was being developed. Its two JavaScript tables use separate keys for hardware, checkpoint precision, throughput/latency strategy and node count. For example, the measured single-node GB300 low-latency lane uses the NVFP4 checkpoint at TP4, a 0.85 static-memory fraction and a 64-request cap. Its draft comes with the model.

```text
--speculative-algorithm DSPARK
```

Read the verification flag and the matching benchmark entry before quoting a result. The B300 FP8 and GB300 NVFP4 speed rows used 1,024 input and 512 output tokens. The H200 two-node command sets a 35/37 pipeline split to keep the shared KV owner with its consumers; its recipe was marked unverified. Reviewed the model page, launch and benchmark selectors, GitBook navigation and playground registration. [Full diff, 939 lines in six files, +887/−1](https://github.com/sgl-project/sglang/pull/47212/files) · [Published benchmark table](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx).

### PR #47271 - [Feat] Mistral-Large-4: add model support

- Status/date: merged / 2026-12-07T14:36:49Z

The release has a Pixtral vision host, sparse MLA and a bundled DSpark head. SGLang must load Mistral-native consolidated shards and keep a single writer for each shared latent KV row. Layer 35 supplies nine later layers, 39 through 71 in steps of four. A consumer still computes its own query and attends to the provider's row. Its local latent placeholder must never overwrite that row. The allocator and the memory-size calculation use the same layer flags.

```python
if self.save_kv_cache:
    latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
```

Reviewed the native checkpoint/tokenizer selection, Pixtral processor, model and draft loaders, DSA attention, KV-pool sizing, backend checks and regression tests. Exercise cold prompts and cache hits with the same answers and keep providers with consumers when partitioning layers. The upstream NVFP4 TP4 run used BF16 KV and reported two full GSM8K seeds with 96.89% and 97.04% accuracy. The PR identifies AMD serving and FP8-KV Mistral shared-KV ragged prefill as separate validation work. [Full diff, 6,219 lines in 66 files, +3,867/−267](https://github.com/sgl-project/sglang/pull/47271/files) · [Attention and loader](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/python/sglang/srt/models/mistral_large_4.py) · [Upstream test conditions](https://github.com/sgl-project/sglang/pull/47271).

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
