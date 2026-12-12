# Model Architecture Diagram Source Notes

Speech sources were checked on 2026-12-12. The preceding audit was on 2026-12-08. The hosted gallery is the 2026-05-02 snapshot.

Selection rule added on `2026-05-01`: prefer detailed implementation,
cookbook, and architecture-card diagrams over direct paper figures whenever the
public sources provide both. Paper figures are acceptable fallback evidence only
when no more detailed public original diagram is indexed for the requested
model.

## Speech input and output

Trace what crosses the boundary between the audio network and the language
model. The same word, *audio*, can describe the input or the generated output.

| Ask for | Follow these arrows in the original | What the comparison establishes |
| --- | --- | --- |
| [Whisper](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/README.md) | Log-Mel spectrogram → convolutional frontend → Transformer encoder → decoder cross-attention | The decoder sees audio through cross-attention. Task, language and timestamp tokens control what the decoder emits. |
| [Qwen-Audio](https://github.com/QwenLM/Qwen-Audio/blob/b50fb958438081d36e1a14e93dbbc2f329c7f10e/README.md) | Audio encoder → Qwen language model, alongside hierarchical tags | Read the task, language and timestamp selections together. They describe how the training target is specified. |
| [Qwen2-Audio-7B](https://github.com/QwenLM/Qwen2-Audio/blob/595360e82b5839c1507492ec83cae5bda6d5c7d4/README.md) | Audio encoder and a natural-language instruction → Qwen language model | Compare the prompt with Qwen-Audio’s tags. Pretraining, supervised fine-tuning and preference optimization are training stages, so do not count them as successive serving calls. |
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/README.md) | Text and conditioning → language model → codebook 0 → multi-token prediction for codebooks 1–15 → streaming audio decoder | The extra codebook predictions refine an audio frame. Counting each as its own time step would overstate the number of frames. |

The Whisper diagram is a family overview. It does not establish a checkpoint's
layer count. For Qwen3-TTS, check which conditioning inputs the specific variant
accepts before proposing a voice-cloning or voice-design workflow. The release
README is pinned, but its overview PNG is hosted at a mutable external URL.
A request for the standalone tokenizer does not match the full TTS architecture.

## Upstream Diagram Sources

Maarten Grootendorst’s visual guides in the Google Gemma repository cover the four initial variants and the later unified 12B. The resolver links the original PNGs embedded in those guides. The 31B decoder illustration labels its attention pattern 4:1. The checkpoint has ten repetitions of five sliding layers and one global layer, as shown in the indexed four-size comparison. For unified 12B, the two comparison diagrams show how image patches and 40 ms audio frames enter the model. [Attention patterns](https://github.com/google-gemma/docs/blob/2b27d3d74ca5db8e2bb57a3dac3e395573c9d23e/docs/tutorials/visual-guides/gemma-4.md#L77-L85) · [31B config](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json) · [12B vision and audio](https://github.com/google-gemma/docs/blob/2b27d3d74ca5db8e2bb57a3dac3e395573c9d23e/docs/tutorials/visual-guides/gemma-4-12b.md#L124-L147).

On December 8, both Qwen3-ASR figures were checked against the versioned report and the released implementation. The project's architecture overview reproduces Figure 2. Its left panel shows AuT encoder training, while the right panel shows the pretrained audio encoder feeding Qwen3 for recognition. Figure 3 shows the aligner's timestamp slots and prediction head. [Project overview](https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/README.md#model-architecture) · [Recognition](https://arxiv.org/html/2601.21337v1#S2.F2) · [Alignment](https://arxiv.org/html/2601.21337v1#S3.F3)

The 2026-12-07 audit checked the rendered diagrams, their media types and the model variants identified by the authors.

- Microsoft's Phi-4-Reasoning-Vision-15B Figure 3 places a two-layer MLP between SigLIP-2 and the language model. Phi-4-Multimodal Figure 1 shows separate vision and audio projectors, token merging on the vision path, and switchable LoRAs in the Phi-4-Mini backbone. The resolver uses the PNG and SVG embedded under the respective captions. [Reasoning-Vision, Figure 3](https://arxiv.org/html/2603.03975v1#S2.F3) · [Vision tower and projector config](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B/blob/c3e4fac79ddace21976ced56fbf1564b8bd8c89f/config.json) · [Multimodal, Figure 1](https://arxiv.org/html/2503.01743v1#S2.F1) · [Audio and vision adapter config](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/blob/93f923e1a7727d1c4f446756212d9d3e8fcc5d81/config.json)
- Qwen-Image Figure 6 follows Qwen2.5-VL and VAE inputs through the double-stream MMDiT. Layered Figure 4 shows its RGBA-VAE, variable-layer diffusion blocks and layer position coordinate. Qwen-Image-2.0 Figure 8 shows a frozen Qwen3-VL encoder with separate input-image and target-image paths. Each entry links the image embedded under the cited caption. [Qwen-Image, Figure 6](https://arxiv.org/html/2508.02324v1#S2.F6) · [Layered, Figure 4](https://arxiv.org/html/2512.15603v1#S3.F4) · [Qwen-Image-2.0, Figure 8](https://arxiv.org/html/2605.10730v1#S3.F8)
- Liquid AI's Audio-2B diagram connects a 16 kHz streaming audio encoder and text inputs to the backbone, with 24 kHz speech output through LiquidCodec. Omni-2B adds image and video inputs and shows both the depth decoder and language head. The resolver uses the copies in the released checkpoint repositories. The paper describes the corresponding models in Figures 13 and 14. [Audio model card](https://huggingface.co/LiquidAI/LFM3-Audio-2B/blob/58b8831d765fdb2e68e67595b0ff638616c7f8ce/README.md#architecture) · [Omni model card](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/8a1db8d1217a2d50931d2b2e65038c9b362e2a83/README.md) · [Audio architecture](https://arxiv.org/html/2612.00514v1#S9.F13) · [Omni architecture](https://arxiv.org/html/2612.00514v1#S10.F14)

- DeepSeek-OCR Figure 3 follows the image through SAM, the 16× compressor and CLIP into the 3B MoE decoder. The first release’s repository landing image shows benchmark results. DeepSeek-OCR 2 Figure 3 shows a different path through a Qwen2-based vision encoder with bidirectional image tokens and causal queries, feeding the DeepSeek decoder. The two versioned report PNGs are 1081 × 303 and 925 × 303 pixels. [DeepSeek-OCR, Figure 3](https://arxiv.org/html/2510.18234v1#S2.F3) · [DeepSeek-OCR 2, Figure 3](https://arxiv.org/html/2601.20552v1#S2.F3)
- GLM-OCR Figure 2 shows document parsing through PP-DocLayoutV3 and region recognition, alongside prompt-based key information extraction. The shared recognition model connects a CogViT encoder to a GLM decoder with multi-token prediction heads. The versioned PNG is 1472 × 542 pixels. [GLM-OCR, Figure 2](https://arxiv.org/html/2603.10910v1#S2.F2)
- Qwen's Instruct diagram traces visual and audio features through the MoE Thinker, MoE Talker, multi-token prediction module and streaming codec decoder. The release lists text-only outputs for Thinking and Captioner. The vendor PNG is 2688 × 2809 pixels and had SHA-256 `dc000ce7c09bc753b12e31e94309cc7f4f084b761cdc4ba6bbdf0e57a90532d6` on the audit date. [Original figure](https://github.com/QwenLM/Qwen3-Omni/blob/e4235853125589c789f06a2dd83e9f4126df5e9d/README.md#L82-L86) · [Checkpoint descriptions](https://github.com/QwenLM/Qwen3-Omni/blob/e4235853125589c789f06a2dd83e9f4126df5e9d/README.md#L206-L212)

- OpenBMB publishes two different 4.5 diagrams. MiniCPM-V connects image slices and packed video frames to the unified 3D resampler and LLM decoder. MiniCPM-o connects streaming audio and video encoders to the full-duplex language model, speech token decoder and flow-matching decoder. Both PNGs resolved at Git revision `c338612890a93889f08be0155c62706c6e4d00ef`. The respective dimensions are 2510 × 1204 and 2430 × 1114 pixels. [MiniCPM-V 4.5 model documentation](https://github.com/OpenBMB/MiniCPM-o/blob/c338612890a93889f08be0155c62706c6e4d00ef/docs/minicpm_v4dot5_en.md) · [MiniCPM-o 4.5 model documentation](https://github.com/OpenBMB/MiniCPM-o/blob/c338612890a93889f08be0155c62706c6e4d00ef/docs/minicpm_o4dot5_en.md)
- Liquid AI’s LFM2 technical report shows the gated short convolution and GQA sequence blocks alongside dense SwiGLU and routed MoE alternatives. Figure 2 is an SVG in arXiv revision `2511.23404v1`. The aliases cover the four dense text models and the 8B-A1B MoE listed in the report. [LFM2 technical report, Figure 2](https://arxiv.org/html/2511.23404v1#S2.F2)
- The LFM2-VL launch article labels Figure 2 as the data flow for the 450M and 1.6B models. It shows tiled patches, the global thumbnail, SigLIP2 NaFlex, PixelUnshuffle and the MLP connector. The pinned model card links to the article. The 2058 × 1476 vendor-hosted PNG had SHA-256 `4a6f719344bca0d66a0c5701b8524d8ef39737bfd4fdf804cc1e03285debc4da` on the audit date. [LFM2-VL model card at 2c2e7f9](https://huggingface.co/LiquidAI/LFM2-VL-1.6B/blob/2c2e7f9b0f48a478d7d497ef1864519dfd3994cd/README.md) · [Liquid AI release article, Figure 2](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)

The MiniCPM-V 4.6 and 4.7 release assets inspected at the OpenBMB revision above cover benchmarks and device demos. Those versions remain unindexed. The new entries require a listed model alias so that a bare family name or a different release can be reported accurately.

IBM’s Granite 4.0 launch diagram shows four attention blocks interleaved with Mamba-2, two shared expert branches and a router with experts 0–63. That layout matches the 40-layer H-Tiny checkpoint with 64 routed experts. H-Small configures 72 routed experts and H-Micro configures zero, so the resolver requires the H-Tiny identifier. The IBM-hosted 3072 × 3072 PNG had SHA-256 `cc39131e93cc1ceded094994acdb4ea2e1be9da8bb7bcc2d3d540416e412978f` on 2026-12-07. [IBM launch diagram](https://www.ibm.com/new/announcements/ibm-granite-4-0-hyper-efficient-high-performance-hybrid-models) · [H-Tiny configuration](https://huggingface.co/ibm-granite/granite-4.0-h-tiny/blob/791e0d3d28c86e106c9b6e0b4cecdee0375b6124/config.json) · [H-Small configuration](https://huggingface.co/ibm-granite/granite-4.0-h-small/blob/b8c0982bab7fde4eb48110f5a069527c008fab39/config.json) · [H-Micro configuration](https://huggingface.co/ibm-granite/granite-4.0-h-micro/blob/d5f01a3ea75f088947be3aae039f4ad52837dfde/config.json)

Earlier audits covered the following sources.

- `datawhalechina/self-llm` at `e0fe14a35123f5cab6d32cb9e716b571bf0994cf` (`master`): broad model deployment/tutorial repository. Confirmed architecture-style diagrams include Hunyuan-A13B, Kimi-VL, Qwen3, Qwen3-VL detail flows, MiniMax M2, and Llama 4.
- `CalvinXKY/InfraTech` at `48e358a4b5119c24cf472adc64d0b4f86f894e99` (`main`): architecture-card repository with original diagrams for DeepSeek V3/V3.2/V4, GLM-5, Kimi K2/K2.5/K3, MiniMax M2.5, Qwen3.5, Qwen3-VL, and Step 3.5 Flash. The Kimi K3 original is `models/kimi_k_3/kimi_k_3_architecture.jpg` (10,850 × 12,619 pixels); the skill links to the public raw image rather than vendoring it.
- `Tongyi-MAI/Z-Image` at `26f23eda626f` (`main`): official Z-Image repository. Confirmed diagrams include S3-DiT architecture, training pipeline, Decoupled-DMD, and DMDR.
- `Wan-Video/Wan2.1` at `9737cba9c1c3` (`main`): official Wan2.1 repository. Confirmed architecture-style diagram includes the video DiT architecture.
- `Wan-Video/Wan2.2` at `42bf4cfaa384` (`main`): official Wan2.2 repository. Confirmed diagrams include MoE architecture, MoE transition schedule, and high-compression VAE.
- `Tencent-Hunyuan/HunyuanVideo` at `e260ed40c88d` (`main`): official HunyuanVideo repository. Confirmed diagrams include overall architecture, backbone, text encoder, and 3D VAE.
- `Tencent-Hunyuan/Hunyuan3D-2` at `f8db63096c82` (`main`): official Hunyuan3D 2.0 repository. Confirmed diagrams include system overview and two-stage architecture.
- `brayevalerien/Flux.1-Architecture-Diagram` at `5d6718e283d6` (`main`): public FLUX.1 architecture diagram repository that attributes the layout to Black Forest Labs source code and the original public diagram.

The skill stores original indexed URLs in `diagram-index.json`; it intentionally does not vendor binary images.

## Local Cache Paths

These paths are optional local mirrors of the upstream repositories:

- InfraTech: `/tmp/InfraTech`
- self-llm: `/tmp/self-llm`

The resolver returns the raw GitHub URL even when a local mirror exists.

New verified diagrams: Qwen3.8-Flash-Next official CDN (HF model-card revision
`de4b8e4d43b917e7706784d8bb445c9af86a3540`), MiMo V2.6 and V2.5 Pro pinned
HF images, GLM-5.2 at self-llm `e0fe14a35123f5cab6d32cb9e716b571bf0994cf`.
All four returned HTTP 200 and image/png on 2026-10-05 (HF follows a 302).
Vendor CDN files are mutable; pin the referring card and record the audit date.
HF links retain immutable resolve revisions rather than expiring signed CDN URLs.

InfraTech `48e358a4b5119c24cf472adc64d0b4f86f894e99` retains its 17 images.
DeepSeek V4.1, Hy4, GLM-5.3-Flash, Inkling, Step-3.7, dots3, MiniMax-M3,
Ling3 and GigaChat3.5 remain unindexed: inspected public images were
benchmarks/training figures or absent. A runtime family alias is not enough to
reuse a nearby architecture image.


## Multimodal checkpoint figures

The [Qwen4 release guide](https://github.com/huggingface/blog/blob/fd5da82198e2367fbc1e8173683aeb6e2478ac7b/qwen4.md) publishes the 35B-A3B figure. The [released config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/config.json) confirms the 40 decoder layers, attention interval four, and top-eight routing across 256 experts. The Hub bucket asset is mutable. Its checked PNG was 2945 × 2319, SHA-256 `b59dc4a0c1352f408f3fc14014648a2791bfce58dbcf14081614a48255c4e594`. The experimental Flash-Next entry keeps its own diagram.

| Model | What to check in the original |
| --- | --- |
| Janus | Janus semantic and image-token encoders. [Figure 2](https://arxiv.org/abs/2410.13848v1) |
| Janus-Pro | Janus-Pro understanding and generation paths. [Figure 3](https://arxiv.org/abs/2501.17811v1) |
| JanusFlow | JanusFlow autoregressive understanding and rectified-flow generation. [Figure 2](https://arxiv.org/abs/2411.07975v1) |
| DeepSeek-VL2 | DeepSeek-VL2 dynamic image tiling and MoE language decoder. [Figure 2](https://arxiv.org/abs/2412.10302v1) |
| Qwen2.5-VL | Qwen2.5-VL vision encoder and language decoder. [Figure 1](https://arxiv.org/abs/2502.13923v1) |
| Qwen2.5-Omni | Qwen2.5-Omni Thinker, Talker and streaming speech decoder. [Figure 2](https://arxiv.org/abs/2503.20215v1) |
| Nemotron 3 Nano Omni | Nemotron 3 Nano Omni audio and video paths into the hybrid MoE decoder. [Figure 1](https://arxiv.org/abs/2604.24954v1) |
| DeepSeek-V2 | DeepSeek-V2 MLA and DeepSeekMoE decoder. [Official repository](https://github.com/deepseek-ai/DeepSeek-V2/tree/ec98ee3cbffc32104cd55dba8af884b3d772602a) |
