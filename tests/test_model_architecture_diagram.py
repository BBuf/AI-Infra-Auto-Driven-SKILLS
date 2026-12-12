import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "skills"
    / "model-architecture-diagram"
    / "scripts"
    / "model_architecture_diagram.py"
)
SPEC = importlib.util.spec_from_file_location("model_architecture_diagram", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["python3", str(SCRIPT), *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )


def test_existing_deepseek_v3_does_not_match_v32() -> None:
    result = run_script("DeepSeek-V3").stdout

    assert "DeepSeek V3 architecture" in result
    assert "DeepSeek V3.2 architecture" not in result


def test_existing_glm5_returns_raw_image() -> None:
    result = json.loads(run_script("zai-org/GLM-5.1-FP8", "--format", "json").stdout)

    assert result["kind"] == "existing"
    assert result["diagrams"][0]["source"] == "InfraTech"
    assert result["diagrams"][0]["url"].startswith("https://raw.githubusercontent.com/")


def test_kimi_k3_resolves_public_original_diagram() -> None:
    result = MODULE.find_existing("moonshotai/kimi-k3", 1)[0]

    assert result["id"] == "kimi-k3-architecture"
    assert result["source"] == "InfraTech"
    assert result["url"].endswith("/models/kimi_k_3/kimi_k_3_architecture.jpg")


def test_nearby_versions_without_originals_do_not_match_wrong_originals() -> None:
    qwen36 = json.loads(run_script("Qwen3.6", "--format", "json").stdout)
    minimax_m27 = json.loads(run_script("MiniMax-M2.7", "--format", "json").stdout)
    kimi_k26 = json.loads(run_script("Kimi-K2.6", "--format", "json").stdout)

    assert qwen36["kind"] == "no_match"
    assert minimax_m27["kind"] == "no_match"
    assert kimi_k26["kind"] == "no_match"


def test_newly_indexed_models_return_public_originals() -> None:
    deepseek_v4 = json.loads(run_script("DeepSeek-V4", "--format", "json").stdout)
    qwen3 = json.loads(run_script("Qwen3", "--format", "json").stdout)

    assert deepseek_v4["kind"] == "existing"
    assert deepseek_v4["diagrams"][0]["title"] == "DeepSeek V4 architecture"
    assert qwen3["kind"] == "existing"
    assert [item["title"] for item in qwen3["diagrams"]] == [
        "Qwen3 model structure",
        "Qwen3 MoE structure",
        "Qwen3 shared expert comparison",
    ]


def test_unindexed_models_return_no_match() -> None:
    qwen_image = json.loads(run_script("Qwen-Image-Edit-2509", "--format", "json").stdout)

    assert qwen_image["kind"] == "no_match"
    assert "No public original architecture diagram" in qwen_image["message"]


def test_image_generation_and_audio_models_resolve_their_own_variants():
    cases = {
        "Qwen/Qwen-Image 模型结构图": "qwen-image-architecture",
        "Qwen/Qwen-Image-Layered": "qwen-image-layered-architecture",
        "Qwen Image 2.0 architecture diagram": "qwen-image-20-architecture",
        "LiquidAI/LFM3-Audio-2B": "lfm3-audio-2b-architecture",
        "LFM3-Omni-2B的架构图": "lfm3-omni-2b-architecture",
    }
    for model, expected in cases.items():
        assert [entry["id"] for entry in MODULE.find_existing(model, 4)] == [expected]
    for query in ("Qwen-Image-2.1", "Qwen-Image-2512", "Qwen-Image-Layered-2",
                  "LFM3", "LFM3-Audio-20B", "LFM3-Omni-2.5B"):
        assert MODULE.find_existing(query, 4) == []


def test_phi4_vision_and_multimodal_resolve_separate_checkpoint_diagrams():
    for query, expected in (
        ("microsoft/Phi-4-reasoning-vision-15B的架构图", "phi4-reasoning-vision-architecture"),
        ("Phi-4-multimodal-instruct architecture diagram", "phi4-multimodal-architecture"),
    ):
        assert [entry["id"] for entry in MODULE.find_existing(query, 4)] == [expected]

    for query in ("Phi-4", "microsoft/Phi-4-reasoning", "Phi-4-mini-instruct"):
        assert MODULE.find_existing(query, 4) == []


def test_list_known_returns_indexed_originals() -> None:
    result = run_script("--list-known").stdout

    assert "DeepSeek V3 architecture" in result
    assert "Qwen3-VL" in result


def test_new_diagrams_do_not_alias_nearby_architectures():
    assert MODULE.find_existing("Qwen3.8-Flash-Next-FP8", 1)[0]["id"] == "qwen38-flash-next-architecture"
    assert MODULE.find_existing("MiMo-V2.6-Pro", 1)[0]["id"] == "mimo-v26-architecture"
    assert MODULE.find_existing("GLM-5.2", 1)[0]["id"] == "glm52-architecture-changes"
    for query in ("Qwen3.8", "GLM-5.3", "Qwen3-VL-Embedding", "Qwen3-VL-Reranker"):
        assert MODULE.find_existing(query, 4) == []


def test_official_figures_are_scoped_to_documented_models():
    cases = {
        "ibm-granite/granite-4.0-h-tiny": "granite-40-h-tiny-architecture",
        "openbmb/MiniCPM-V-4_5": "minicpm-v-45-architecture",
        "MiniCPM-o 4.5 架构图": "minicpm-o-45-architecture",
        "LiquidAI/LFM2-8B-A1B": "lfm2-architecture",
        "LFM2-1.2B architecture diagram": "lfm2-architecture",
        "LiquidAI/LFM2-VL-1.6B": "lfm2-vl-architecture",
    }
    for query, expected in cases.items():
        assert [entry["id"] for entry in MODULE.find_existing(query, 4)] == [expected]

    for query in (
        "Granite", "Granite-4.0-H-Small", "Granite-4.0-H-Micro",
        "MiniCPM", "MiniCPM-V", "MiniCPM-V-4_6", "MiniCPM-V-4.7",
        "LFM2-12B", "LFM2.5", "LFM2-Audio", "LFM2-VL-3B",
    ):
        assert MODULE.find_existing(query, 4) == []


def test_ocr_versions_and_omni_variants_resolve_only_applicable_figures():
    cases = {
        "deepseek-ai/DeepSeek-OCR": "deepseek-ocr-architecture",
        "DeepSeek-OCR 2 的模型结构图": "deepseek-ocr-2-architecture",
        "deepseek-ai/DeepSeek-OCR-2": "deepseek-ocr-2-architecture",
        "DeepSeek-OCR2架构图": "deepseek-ocr-2-architecture",
        "zai-org/GLM-OCR architecture diagram": "glm-ocr-architecture",
        "Qwen/Qwen3-Omni-30B-A3B-Instruct的架构图": "qwen3-omni-thinker-talker",
    }
    for query, expected in cases.items():
        assert [entry["id"] for entry in MODULE.find_existing(query, 4)] == [expected]

    for query in ("DeepSeek-OCR-3", "DeepSeek-OCR-2.1", "GLM-OCR-2",
                  "Qwen3-Omni-30B-A3B-Thinking", "Qwen3-Omni-30B-A3B-Captioner"):
        assert MODULE.find_existing(query, 4) == []


def test_request_labels_require_a_model_and_preserve_legacy_results():
    for query in ("architecture diagram", "model architecture", "模型结构图"):
        assert MODULE.find_existing(query, 4) == []
    for model in ("GLM-5", "Qwen3-VL", "GLM-5.3"):
        assert MODULE.find_existing(model + "架构图", 4) == MODULE.find_existing(model, 4)


def test_speech_checkpoints_choose_their_own_output_head():
    for name in ("Qwen/Qwen3-ASR-0.6B", "Qwen3-ASR-1.7B的架构图"):
        assert [entry["id"] for entry in MODULE.find_existing(name, 4)] == ["qwen3-asr-aut"]
    assert [entry["id"] for entry in MODULE.find_existing("Qwen/Qwen3-ForcedAligner-0.6B", 4)] == ["qwen3-forced-aligner"]
    for name in ("Qwen3-ASR-7B", "Qwen3-ForcedAligner-1.7B"):
        assert MODULE.find_existing(name, 4) == []


def test_gemma_4_diagrams_follow_each_checkpoint_modality_and_decoder():
    def diagrams(name):
        return {row["id"].removeprefix("gemma-4-") for row in MODULE.find_existing(name, 4)}

    assert diagrams("google/gemma-4-12B-it") == {"vision", "audio"}
    assert diagrams("Gemma 4 31B") == {"pattern", "vision"}
    assert diagrams("Gemma-4-E4B") == {"pattern", "ple", "audio"}
    assert diagrams("Gemma-4-E2B") == {"pattern", "ple"}
    assert diagrams("google/gemma-4-26B-A4B-it") == {"pattern", "moe"}
    assert diagrams("Gemma-4-9B") == set()


def test_hub_model_urls_resolve_only_the_indexed_repository():
    query = "https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B?library=transformers"
    output = json.loads(run_script(query, "--format", "json").stdout)
    assert output["query"] == query
    assert output["diagrams"][0]["title"] == "Phi-4-Reasoning-Vision-15B image and text fusion"
    for model, path in (
        ("google/gemma-4-12B-it", "/tree/main"),
        ("Qwen/Qwen3-ASR-1.7B", "/resolve/main/config.json?download=true"),
        ("Qwen/Qwen3-ForcedAligner-0.6B", "/blob/v1/README.md#architecture"),
    ):
        assert MODULE.find_existing("https://hf.co/" + model + path, 4) == MODULE.find_existing(model, 4)
    for url in (
        "https://huggingface.co/datasets/moonshotai/Kimi-K3",
        "https://huggingface.co/spaces/moonshotai/Kimi-K3",
        "https://huggingface.co/other/Kimi-K3",
        "https://huggingface.co/moonshotai/Kimi-K3-GGUF",
        "https://huggingface.co/other/repo/blob/main/moonshotai/Kimi-K3",
        "https://github.com/moonshotai/Kimi-K3",
        "https://huggingface.co@elsewhere.example/moonshotai/Kimi-K3",
    ):
        assert MODULE.find_existing(url, 4) == []


def test_named_checkpoints_return_their_release_figure():
    expected = {
        "Qwen/Qwen4-35B-A3B": "qwen4-35b-a3b-architecture",
        "RadixArk/Qwen4-35B-A3B-NVFP4": "qwen4-35b-a3b-architecture",
        "deepseek-ai/JanusFlow-1.3B": "janusflow-architecture",
        "deepseek-ai/Janus-Pro-7B": "janus-pro-architecture",
        "deepseek-ai/Janus-1.3B": "janus-architecture",
        "Qwen/Qwen2.5-VL-7B-Instruct": "qwen2.5-vl-architecture",
        "Qwen/Qwen2.5-Omni-7B": "qwen2.5-omni-architecture",
        "deepseek-ai/deepseek-vl2-small": "deepseek-vl2-architecture",
        "deepseek-ai/DeepSeek-V2": "deepseek-v2-architecture",
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16": "nemotron-3-nano-omni-architecture",
    }
    for checkpoint, diagram in expected.items():
        for query in (checkpoint, "https://huggingface.co/" + checkpoint):
            assert [entry["id"] for entry in MODULE.find_existing(query, 4)] == [diagram]
    for unknown in ("Qwen4-Max", "Janus-Pro-70B", "DeepSeek-V2.5", "Nemotron-3-Nano-30B-A3B"):
        assert not MODULE.find_existing(unknown, 4)


def test_speech_models_resolve_to_their_own_release_diagrams() -> None:
    for query, expected, repo in [
        ("Qwen/Qwen-Audio-Chat", "qwen-audio", "QwenLM/Qwen-Audio"),
        ("https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct", "qwen2-audio", "QwenLM/Qwen2-Audio"),
        ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "qwen3-tts", "QwenLM/Qwen3-TTS"),
        ("Qwen3-TTS-12Hz-0.6B-Base", "qwen3-tts", "QwenLM/Qwen3-TTS"),
        ("openai/whisper-small", "whisper", "openai/whisper"),
    ]:
        matches = MODULE.find_existing(query, 4)
        assert [(m["id"], m["source"]) for m in matches] == [(expected + "-architecture", repo)]


def test_speech_models_do_not_claim_unverified_siblings() -> None:
    for query in [
        "Qwen/Qwen3-TTS-Tokenizer-12Hz",
        "Qwen3-TTS-12Hz-0.6B-VoiceDesign",
        "Qwen2-Audio-72B",
        "openai/whisper-large-v4",
        "other/Qwen2-Audio-7B",
    ]:
        assert MODULE.find_existing(query, 4) == []
