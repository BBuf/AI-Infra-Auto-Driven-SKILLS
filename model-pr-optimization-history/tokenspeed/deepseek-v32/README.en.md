# TokenSpeed DeepSeek V3.2 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `python/tokenspeed/runtime/models/deepseek_v32.py` | [#930](https://github.com/lightseekorg/tokenspeed/pull/930) |
| `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` | [#930](https://github.com/lightseekorg/tokenspeed/pull/930), [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) |

## PR Coverage Summary

- Git timeline checked through [d7261b01b962](https://github.com/lightseekorg/tokenspeed/commit/d7261b01b9626ac04e12c3f8becded104a4cf68c) on 2026-12-12
- Git-traced PRs: 2
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 2
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-08-04 | [#930](https://github.com/lightseekorg/tokenspeed/pull/930) | merged | refactor(cache): unify all KV pools on LCM addressing path | `python/tokenspeed/runtime/models/deepseek_v32.py`, `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` |
| 2026-09-01 | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) | merged | feat(glm-5.3-flash): add day-0 serving support | `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` |

## Per-PR Diff Audit Cards

### PR #930 - refactor(cache): unify all KV pools on LCM addressing path

- Link: https://github.com/lightseekorg/tokenspeed/pull/930
- Status/date: merged / 2026-08-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v32.py`, `python/tokenspeed/runtime/models/deepseek_v32_nextn.py`; associated commits `b398030093e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +3085/-2388, 8337 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v32.py` added +42/-0 (42 lines); hunks: -0,0 +1,42; symbols: name, DeepseekV32ForCausalLM, touching `name, DeepseekV32ForCausalLM`; `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: name, DeepseekV32ForCausalLMNextN, touching `name, DeepseekV32ForCausalLMNextN`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v32.py` added +42/-0 (42 lines); hunks: -0,0 +1,42; symbols: name, DeepseekV32ForCausalLM
  - `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: name, DeepseekV32ForCausalLMNextN
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v32.py
@@ -0,0 +1,42 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/deepseek_v32_nextn.py
@@ -0,0 +1,37 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v32.py` added +42/-0; `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` added +37/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v32.py`, `python/tokenspeed/runtime/models/deepseek_v32_nextn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #1259 - feat(glm-5.3-flash): add day-0 serving support

- Link: https://github.com/lightseekorg/tokenspeed/pull/1259
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v32_nextn.py`; associated commits `268f06b30e40`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 120 files, +18860/-814, 22699 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7; symbols: DeepseekV32ForCausalLMNextN, touching `DeepseekV32ForCausalLMNextN`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7; symbols: DeepseekV32ForCausalLMNextN
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v32_nextn.py
@@ -27,7 +27,7 @@
-from tokenspeed.runtime.models.glm5_nextn import GlmMoeDsaForCausalLMNextN
+from tokenspeed.runtime.models.glm_moe_dsa_nextn import GlmMoeDsaForCausalLMNextN
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v32_nextn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
