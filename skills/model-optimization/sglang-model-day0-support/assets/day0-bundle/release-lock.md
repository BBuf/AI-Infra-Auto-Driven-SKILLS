# Release Lock

## Source Revisions

| Component | Public source | Immutable revision |
| --- | --- | --- |
| Model | `{{MODEL_SOURCE}}` | `{{MODEL_REVISION}}` |
| Tokenizer/processor | `{{PROCESSOR_SOURCE}}` | `{{PROCESSOR_REVISION}}` |
| SGLang | `https://github.com/sgl-project/sglang` | `{{SGLANG_SHA}}` |
| Dependency | `{{DEPENDENCY_SOURCE}}` | `{{DEPENDENCY_REVISION}}` |

For model, tokenizer/processor and draft rows, use a public repository URL
or a Hub `owner/name` and record the full commit in the revision column.
If a source includes `@revision`, it must match that commit. Record the
effective tokenizer path and chat template hash alongside the launch command.

For a speculative lane, add the draft checkpoint and revision to the table.
For a bundled draft, identify the containing snapshot and its path or weight prefix.
For an external prompt template, record its repository, path and commit.

## Artifacts

| Artifact | Public identifier | Build/source relation | Verified |
| --- | --- | --- | --- |
| Image | `{{PUBLIC_IMAGE}}` | Built from `{{SGLANG_SHA}}` | `{{IMAGE_STATUS}}` |
| Weights | `{{PUBLIC_WEIGHT_ID}}` | Revision `{{MODEL_REVISION}}` | `{{WEIGHT_STATUS}}` |
| Cookbook | `{{PUBLIC_COOKBOOK_URL}}` | Commands target `{{SGLANG_SHA}}` | `{{COOKBOOK_STATUS}}` |

For a verified container, enter the pull reference as `registry/repository[:tag]@sha256:…` and set Verified to `yes`. Record the tested OS/architecture for a multi-platform index. Use `pending` for a published tag whose digest or run still needs verification.

## Limitations

- Supported hardware: `{{SUPPORTED_HARDWARE}}`
- Supported topology: `{{SUPPORTED_TOPOLOGY}}`
- Unsupported combination: `{{UNSUPPORTED_COMBINATION}}`
- Re-audit trigger: `{{REAUDIT_TRIGGER}}`
