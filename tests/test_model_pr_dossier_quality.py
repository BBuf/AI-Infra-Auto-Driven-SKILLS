from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY_ROOT = ROOT / "model-pr-optimization-history"


def test_rebuild_history_dry_run_does_not_update_indexes(tmp_path) -> None:
    script = ROOT / "tools" / "rebuild_model_pr_history_from_git.py"
    spec = importlib.util.spec_from_file_location(
        "rebuild_model_pr_history_from_git", script
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["rebuild_model_pr_history_from_git"] = module
    spec.loader.exec_module(module)

    module.HISTORY_ROOT = tmp_path
    module.MODEL_ORDER = ["qwen3-core"]
    (tmp_path / "sglang").mkdir()
    (tmp_path / "vllm").mkdir()

    module.update_indexes(dry_run=True)

    assert not (tmp_path / "sglang" / "README.md").exists()
    assert not (tmp_path / "vllm" / "README.md").exists()


def test_model_pr_history_is_queryable_knowledge_base() -> None:
    list_result = subprocess.run(
        [sys.executable, "scripts/query.py", "--list"],
        cwd=HISTORY_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    assert "sglang/qwen3-core" in list_result.stdout
    assert "vllm/qwen3-core" in list_result.stdout

    paths_result = subprocess.run(
        [
            sys.executable,
            "scripts/query.py",
            "--framework",
            "sglang",
            "--model",
            "qwen3-core",
            "--paths-only",
        ],
        cwd=HISTORY_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    assert "sglang/qwen3-core/README.en.md" in paths_result.stdout

    search_result = subprocess.run(
        [
            sys.executable,
            "scripts/query.py",
            "--framework",
            "sglang",
            "--model",
            "qwen3-core",
            "fused qk norm",
        ],
        cwd=HISTORY_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    assert "sglang/qwen3-core" in search_result.stdout
    assert "Read:" in search_result.stdout

    model_id_result = subprocess.run(
        [sys.executable, "scripts/query.py", "Qwen/Qwen3-8B", "--limit", "1"],
        cwd=HISTORY_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    assert model_id_result.stdout.startswith("## sglang/qwen3-core")


def test_checkpoint_path_lookup_respects_family_and_framework() -> None:
    def paths(*args):
        return subprocess.check_output(
            [sys.executable, "scripts/query.py", "--paths-only", *args],
            cwd=HISTORY_ROOT, text=True,
        ).splitlines()

    model_id = "LiquidAI/LFM2-8B-A1B"
    assert paths("--framework", "sglang", model_id) == ["sglang/lfm/README.en.md"]
    assert paths("--framework", "tokenspeed", "--model", model_id) == []


def test_checkpoint_lookup_finds_runtime_and_recipe_from_install(tmp_path) -> None:
    # Installed skills expose the bundled knowledge base through a symlink.
    install = tmp_path / "model-pr-history-knowledge"
    install.symlink_to(HISTORY_ROOT, target_is_directory=True)
    script = install / "scripts" / "query.py"

    def search(framework, *args):
        return subprocess.check_output(
            [sys.executable, str(script), "--framework", framework, *args],
            cwd=tmp_path, text=True,
        ).splitlines()

    cases = (
        ("sglang", "Qwen/Qwen3.5-397B-A17B-FP8", ["qwen35"]),
        ("vllm", "Qwen/Qwen3.6-35B-A3B-FP8", ["qwen36", "qwen35"]),
        ("tokenspeed", "Qwen/Qwen3.6-27B", ["qwen35"]),
        ("sglang", "Qwen/Qwen3.8-Flash-Next-FP8", ["qwen4-exp", "qwen38"]),
        ("sglang", "Qwen/Qwen3.8-27B-FP8", ["qwen35", "qwen38"]),
        ("sglang", "Qwen/Qwen3.8-2.4T-A95B-FP8-MXFP4", ["qwen38"]),
        ("sglang", "inclusionAI/Ling-3.2-flash", ["ling3"]),
        ("sglang", "Ling-3.2-flash", ["ling3"]),
        ("sglang", "Qwen/Qwen4-35B-A3B-FP8", ["qwen4", "qwen4-exp"]),
        ("vllm", "Qwen/Qwen4-35B-A3B", ["qwen4", "qwen4-exp"]),
        ("tokenspeed", "Qwen/Qwen4-35B-A3B", ["qwen4", "qwen4-exp"]),
        ("tensorrt_llm", "Qwen/Qwen4-35B-A3B", []),
        ("vllm", "microsoft/Phi-4-reasoning-vision-15B", ["phi4-reasoning-vision"]),
        ("vllm", "Qwen/Qwen3-8B", ["qwen3-core"]),
        ("vllm", "deepseek-ai/DeepSeek-OCR", ["deepseek-ocr"]),
        ("vllm", "deepseek-ai/DeepSeek-OCR-2", ["deepseek-ocr-2"]),
        ("vllm", "stepfun-ai/Step-3.7-Flash", ["step37"]),
        ("sglang", "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", ["nemotron-decision"]),
    )
    for fw, checkpoint, slugs in cases:
        expected = [f"{fw}/{slug}/README.en.md" for slug in slugs]
        assert search(fw, "--model", checkpoint, "--paths-only") == expected
        assert search(fw, checkpoint, "--paths-only") == expected

    missing = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
    assert search("vllm", missing, "--paths-only") == []
    assert search("vllm", missing) == []


def test_exact_pr_lookup_reads_only_its_card(tmp_path):
    cli = tmp_path / "scripts" / "query.py"
    cli.parent.mkdir()
    cli.write_bytes((HISTORY_ROOT / "scripts" / "query.py").read_bytes())
    family = tmp_path / "sglang" / "model"
    family.mkdir(parents=True)
    english = family / "README.en.md"
    english.write_text(
        "# Model history\n\n| File | PR |\n| foo.py | [#42](url) |\n\n"
        "### PR #420 - Neighbor\n\nUnrelated patch.\n\n"
        "### PR #42 - Load weights\n\nA comparison.\n\n```python\n    load(x)\n```\n\n"
        "## Gap-Closure Notes\n\nOther notes.\n"
    )
    (family / "README.zh.md").write_text("## PR #42 - 权重加载\n\n实现说明。\n")
    other = tmp_path / "vllm" / "another"
    other.mkdir(parents=True)
    (other / "README.en.md").write_text("# Other repository\n\nSee #42.\n")

    def search(*args):
        return subprocess.check_output([sys.executable, cli, *args], text=True)

    output = search("--framework", "sglang", "--model", "model", "#42")
    assert "sglang/model/README.en.md:10" in output
    assert "### PR #42 - Load weights" in output and "    load(x)" in output
    assert all(text not in output for text in ("foo.py", "#420", "Other notes."))
    assert search("--paths-only", "--lang", "both", "#42").splitlines() == [
        "sglang/model/README.en.md", "sglang/model/README.zh.md"
    ]
    assert search("--lang", "zh", "#42").rstrip().endswith("实现说明。")
    assert search("#4") == search("--framework", "vllm", "#42") == ""
    assert "foo.py" in search("--model", "model", "#42", "foo")
    other = tmp_path / "vllm" / "model"
    other.mkdir(parents=True)
    (other / "README.en.md").write_text(english.read_text().replace("foo.py", "vllm.py"))
    url = "https://github.com/vllm-project/vllm/pull/42/files#diff-abc"
    assert search(url) == search("--framework", "vllm", "#42")
    assert search("--paths-only", url).strip() == "vllm/model/README.en.md"
    assert search("--framework", "sglang", url) == ""
    assert search("https://github.com/somewhere/else/pull/42") == ""


def test_pr_lookup_prioritizes_the_review_for_the_correct_repository(tmp_path):
    cli = tmp_path / "scripts" / "query.py"
    cli.parent.mkdir()
    cli.write_bytes((HISTORY_ROOT / "scripts" / "query.py").read_bytes())
    url = "https://github.com/sgl-project/sglang/pull/42"
    for family, link in [
        ("a", "https://github.com/vllm-project/vllm/pull/42"),
        ("b", url + "0"),
        ("c", url),
    ]:
        folder = tmp_path / "sglang" / family
        folder.mkdir(parents=True)
        (folder / "README.zh.md").write_text(
            f"# Model\n\n## 2026-01-01 Review\n\n[PR #42]({link})\nReview for {family}\n\n"
            "## Other section\n\nSkip this.\n\n## 模型实现文件覆盖\n\n"
            f"## 2026-01-01 Other\n\n[PR #42]({url})\nLater section.\n\n"
            "### PR #42 - Reload\n\nCard body.\n"
        )

    def search(*args):
        return subprocess.check_output([sys.executable, cli, "--lang", "zh", url, *args], text=True)

    output = search("--limit", "1")
    assert "sglang/c/README.zh.md:3" in output
    assert output.index("Review for c") < output.index("Card body.")
    assert "Skip this" not in output and "Later section" not in output
    assert search("--paths-only").splitlines() == [
        f"sglang/{family}/README.zh.md" for family in ("c", "a", "b")
    ]
    assert search().count("Review for") == 1
