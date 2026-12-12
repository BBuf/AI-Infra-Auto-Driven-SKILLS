---
name: model-architecture-diagram
description: Return public original model architecture diagrams for user-specified LLM, VLM, MoE, diffusion, OCR, and SGLang/sgl-cookbook model families. Use when the user asks for a model structure chart, architecture diagram, or rendered image link for a specific model such as DeepSeek, GLM, Qwen, Kimi, MiniMax, Step, Hunyuan, or Qwen3-VL.
---

# Model Architecture Diagram

## Workflow

Return only public original diagrams indexed by this skill.

1. Run the bundled resolver with a model name, model ID, or Hugging Face model URL. Model pages and links to files or revision trees resolve using the indexed owner and checkpoint name.

```bash
python3 skills/model-architecture-diagram/scripts/model_architecture_diagram.py "<model name>"
```

2. If the resolver returns `kind: existing`, return the raw image Markdown it prints and preserve the source attribution line.
3. If the resolver returns `kind: no_match`, tell the user that no public original architecture diagram is indexed for that model.

## Source Priority

Use `references/diagram-index.json` as the source of truth. It stores raw GitHub image URLs and official vendor/CDN or pinned Hugging Face
`resolve/<sha>` URLs. The index also records figures in versioned technical reports. Official sources include Qwen, XiaomiMiMo, OpenBMB and Liquid AI. GitHub sources include:

- `datawhalechina/self-llm`
- `CalvinXKY/InfraTech`
- `Tongyi-MAI/Z-Image`
- `Wan-Video/Wan2.1`
- `Wan-Video/Wan2.2`
- `Tencent-Hunyuan/HunyuanVideo`
- `Tencent-Hunyuan/Hunyuan3D-2`
- `brayevalerien/Flux.1-Architecture-Diagram`

Prefer detailed implementation, cookbook, or architecture-card diagrams over
paper figures. Good sources show module boundaries, dataflow, MoE / attention /
cache paths, or model-specific runtime structure rather than only a high-level
paper overview. Official repository diagrams and curated implementation
diagrams are first choice; paper figures are fallback only when no more detailed
public original diagram is indexed.

Do not copy remote image binaries into the skill. Return the indexed original URLs so the chat renderer can display the original image.

## Existing Diagram Rule

For a direct match, show the original image. Good direct matches include:

- DeepSeek V3/V3.2/V4, GLM-5, Kimi K2/K2.5/K3, MiniMax M2.5, Qwen3.5, Qwen3-VL, and Step 3.5 Flash from InfraTech.
- Qwen4-35B-A3B shows ten groups of three Gated DeltaNet blocks plus sparse attention, four residual streams, and the expert router. Use the full release name for the 35B checkpoints. Qwen2.5-VL and Qwen2.5-Omni have separate vision and speech diagrams.
- Janus and Janus-Pro have separate understanding and generation encoders. JanusFlow uses a rectified-flow image decoder. DeepSeek-VL2 shows dynamic tiling into a vision adaptor, while DeepSeek-V2 shows MLA and DeepSeekMoE.
- Nemotron 3 Nano Omni shows audio and visual projectors feeding the hybrid MoE decoder. Specify Omni for multimodal checkpoints.
- DeepSeek-OCR and DeepSeek-OCR 2 have separate encoder/decoder diagrams. GLM-OCR shows its layout detector, recognition model and key information extraction path.
- For speech input, distinguish Whisper’s encoder-decoder from the Qwen-Audio and Qwen2-Audio language-model paths. For speech output, Qwen3-TTS shows how the first codebook conditions the remaining codebooks. The standalone tokenizer is a separate query. See [the diagram reading guide](references/source-notes.md#speech-input-and-output).
- Qwen3-ASR-0.6B and 1.7B share the speech recognition diagram. For word or character timestamps, query Qwen3-ForcedAligner-0.6B to see the alignment head.
- Qwen3-Omni shows the Thinker, Talker and streaming codec decoder used by the 30B-A3B-Instruct release. Query the family or Instruct checkpoint for that figure. The Thinking and Captioner checkpoints have different outputs.
- Phi-4-Reasoning-Vision-15B shows the image and text paths into Phi-4-Reasoning. Phi-4-Multimodal-Instruct has its own diagram with a speech path and modality-specific LoRAs.
- For Qwen-Image, name the release. The original figure shows the double-stream MMDiT, Layered shows RGBA layer decomposition, and 2.0 shows the Qwen3-VL conditioning path.
- Qwen3.8-Flash-Next has an official diagram (also named `qwen4_exp` in runtime code). Plain Qwen3.8 2.4T remains `no_match`; these are different architectures.
- MiMo V2.6, MiMo V2.5 Pro and GLM-5.2 have indexed originals. GLM-5.3 remains `no_match` because no direct diagram was verified.
- For Gemma 4, include the size for the 26B-A4B MoE, E2B/E4B per-layer embeddings or 12B encoder-free audio and image paths. The bare family query shows the original four-size attention comparison.
- Granite 4.0 H-Tiny links to IBM’s diagram of the 40-layer hybrid with 64 routed experts.
- MiniCPM-V 4.5 shows image and video token compression. MiniCPM-o 4.5 shows the full-duplex speech and video pipeline. Include the V or o variant and version in the query.
- LFM2 links to the dense and MoE language backbone. LFM2-VL links to the official vision and text data flow for the 450M and 1.6B release.
- LFM3-Audio-2B and LFM3-Omni-2B have separate author diagrams. The Omni figure includes the vision encoder and connector alongside the speech and text paths.
- Hunyuan-A13B, Kimi-VL, Qwen3, Qwen3-VL detail flows, MiniMax M2, and Llama 4 architecture/module diagrams from self-llm.
- Z-Image, Wan2.1, Wan2.2, HunyuanVideo, Hunyuan3D 2.0, and FLUX.1 diffusion architecture/module diagrams from public GitHub sources.

If multiple diagrams match, show all high-confidence matches up to the resolver's default limit. For example, DeepSeek V3 may return the full architecture plus MLA MHA/MQA diagrams.

## Hosted Original Diagram Gallery

Do not commit the `sgl-cookbook-model-architecture-images/` gallery into the repository. The public-original image set is hosted as a GitHub Release asset and indexed by a GitHub issue.

Current hosted artifact:

- Issue index: https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/issues/31
- Release page: https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/releases/tag/sgl-cookbook-architecture-images-2026-05-02
- Zip download: https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/releases/download/sgl-cookbook-architecture-images-2026-05-02/sgl-cookbook-model-architecture-images-2026-05-02.zip
- Digest: `sha256:ea432081849a250429d3d1ecf246e267c5cc42f989aaf4b9ca695b581e7fa50f`

The gallery is a 2026-05-02 snapshot containing 44 public original diagram image files; it does not mirror the current index, plus a lightweight `index.html`, `index.md`, `manifest.json`, HTML contact sheet, and `architecture-audit.md`.

To inspect the gallery locally:

```bash
curl -L -o /tmp/sgl-cookbook-model-architecture-images-2026-05-02.zip \
  https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/releases/download/sgl-cookbook-architecture-images-2026-05-02/sgl-cookbook-model-architecture-images-2026-05-02.zip
unzip -q /tmp/sgl-cookbook-model-architecture-images-2026-05-02.zip -d /tmp
open /tmp/sgl-cookbook-model-architecture-images/index.html
```

## Useful Commands

List known original diagram aliases:

```bash
python3 skills/model-architecture-diagram/scripts/model_architecture_diagram.py --list-known
```

Emit JSON for automation:

```bash
python3 skills/model-architecture-diagram/scripts/model_architecture_diagram.py "GLM-5" --format json
```

## References

- `references/diagram-index.json`: original diagram link index and aliases.
- `references/source-notes.md`: audited source repositories and local cache paths.
