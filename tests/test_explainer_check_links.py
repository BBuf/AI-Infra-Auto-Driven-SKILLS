import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "sglang-explainer-video" / "scripts"
spec = importlib.util.spec_from_file_location("check_links", SCRIPTS / "check_links.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


def test_finds_links_on_the_last_frame():
    html = (
        '<span class="fs-links-url">github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/kvcache/mla_buffer.py</span>'
        '<span class="fs-links-url">docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash</span>'
        '<span class="fs-follow-url">github.com/sgl-project/sglang</span>'
        '<span class="fs-follow-url">sglang.io/blog</span><span class="fs-follow-url">docs.sglang.io</span>'
        '<div id="f13-prlink">github.com/sgl-project/sglang/pull/47013</div>'
        '<script src="https://cdn.jsdelivr.net/npm/gsap@3.14.2/dist/gsap.min.js"></script>'
    )
    assert L.find_links(html) == [
        "github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/kvcache/mla_buffer.py",
        "docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash",
        "github.com/sgl-project/sglang",
        "sglang.io/blog",
        "docs.sglang.io",
        "github.com/sgl-project/sglang/pull/47013",
    ]


def test_finds_links_in_publish_text():
    text = "源码：https://github.com/sgl-project/sglang/tree/main/python/sglang/srt。\nCookbook：https://cookbook.sglang.io，欢迎关注。"
    assert L.find_links(text) == ["github.com/sgl-project/sglang/tree/main/python/sglang/srt", "cookbook.sglang.io"]


def test_publish_selects_the_mounted_ending_and_reports_missing_file(tmp_path):
    import pytest

    directory = tmp_path / "compositions/frames"
    directory.mkdir(parents=True)
    for file in ("05-end.html", "12-start.html", "99-stale.html"):
        (directory / file).touch()
    assert Path(L.last_frame(tmp_path)).name == "99-stale.html"
    (tmp_path / "index.html").write_text(
        '<div data-composition-src="compositions/frames/12-start.html"></div>'
        "<div data-composition-src='./compositions/frames/05-end.html'></div>"
        '<div data-composition-src="compositions/captions.html"></div>'
    )
    assert Path(L.last_frame(tmp_path)).name == "05-end.html"
    (directory / "05-end.html").unlink()
    with pytest.raises(SystemExit, match="05-end"):
        L.last_frame(tmp_path)


def test_frame_only_project_orders_numeric_labels(tmp_path):
    directory = tmp_path / "compositions/frames"
    directory.mkdir(parents=True)
    for name in ("99-end-of-first-cut.html", "100b-ending.html", "100a-takeaway.html"):
        (directory / name).touch()
    assert Path(L.last_frame(tmp_path)).name == "100b-ending.html"
