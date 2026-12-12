import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "sglang-explainer-video" / "scripts"
spec = importlib.util.spec_from_file_location("publish_check", SCRIPTS / "publish_check.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def test_xhs_title_counts_ascii_as_half():
    assert C.xhs_len("batch 一大，小 GEMM 为何变慢？") == 15
    assert C.xhs_len("一行 16 万个 logits，放进寄存器？") == 16.5
    assert C.xhs_len("一行 16 万个 logits，放进寄存器？再加一点点字数凑") > 20


def test_hash_before_digit_only_matters_on_xhs():
    body = "PR 47683：tiny GEMM，见 #47683"
    assert any("topic popup" in p for p in C.text_problems(body, xhs=True))
    assert C.text_problems(body, xhs=False) == []
    assert C.text_problems("PR 47683 #SGLang #大模型", xhs=True) == []


def test_pr_status_is_flagged():
    assert C.text_problems("这个 PR 已合并，B200 上快 2 倍", xhs=False)
    assert C.text_problems("Status: OPEN", xhs=False)
    assert C.text_problems("open-source kernel，合并两个 kernel", xhs=False) == []


def test_ai_voice_line():
    assert C.AI_VOICE.search("中文讲解 + 中英双语字幕；配音为 AI 语音合成。")
    assert C.AI_VOICE.search("配音是AI合成的，带中英字幕。")
    assert not C.AI_VOICE.search("SGLang PR 47683 讲解，约 13 分钟。")


def test_sglang_text_needs_source_and_cookbook_links():
    desc = (
        "SGLang PR 47013：一半回答变成一串感叹号。\n"
        "源码：https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/kvcache/mla_buffer.py\n"
        "Cookbook：https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash"
    )
    assert C.link_problems(desc, xhs=False) == []
    only_repo = "SGLang PR 47013。GitHub：https://github.com/sgl-project/sglang 文档：https://docs.sglang.io"
    assert len(C.link_problems(only_repo, xhs=False)) == 2
    assert C.link_problems("SGLang PR 47013。Cookbook：cookbook.sglang.io", xhs=False) == [
        "no source link (github.com/sgl-project/<repo>/blob|tree/…)"
    ]


def test_xhs_body_names_the_links_in_plain_text():
    body = "SGLang PR 47013\n源码：sgl-project/sglang 仓库 python/sglang/kernels/ops/kvcache/mla_buffer.py\nCookbook：SGLang Cookbook · GLM-5.3-Flash"
    assert C.link_problems(body, xhs=True) == []
    assert C.link_problems("SGLang PR 47013，讲一个 NaN 的 bug。", xhs=True) == ["no 源码 line", "no Cookbook / 文档 line"]


def test_links_not_required_when_the_video_is_not_about_sglang():
    assert C.link_problems("DeepSeek 的推理引擎怎么省显存。配音为 AI 语音合成。", xhs=False) == []


def test_model_name_is_matched_loosely():
    assert C.names_model("GLM-5.3-Flash一半回答变感叹号", "GLM-5.3")
    assert C.names_model("glm 5.3 flash 的 KV cache", "GLM-5.3-Flash")
    assert C.names_model("DeepSeek首token延迟降了近一半", "deepseek")
    assert not C.names_model("一半回答满屏感叹号，只因一个NaN", "GLM-5.3")


@pytest.mark.parametrize(
    ("streams", "duration", "error"),
    [
        ([{"codec_type": "video"}], "180.166667", "audio stream"),
        ([{"codec_type": "audio"}], "180.166667", "video stream"),
        (
            [{"codec_type": "audio"}, {"codec_type": "video", "disposition": {"attached_pic": 1}}],
            "180.166667",
            "video stream",
        ),
        ([{"codec_type": "video"}, {"codec_type": "audio"}], None, "duration"),
        (
            [
                {"codec_type": "video", "disposition": {"attached_pic": 1}},
                {"codec_type": "audio"},
                {"codec_type": "video", "disposition": {"attached_pic": 0}},
            ],
            "180.166667",
            None,
        ),
    ],
)
def test_export_requires_picture_audio_and_duration(monkeypatch, capsys, streams, duration, error):
    monkeypatch.setattr(sys, "argv", ["publish_check.py", "--video", "render.mp4"])
    metadata = {"streams": streams, "format": {"duration": duration} if duration else {}}
    monkeypatch.setattr(C, "probe", lambda path: metadata)
    with pytest.raises(SystemExit) as status:
        C.main()
    assert status.value.code == (1 if error else 0)
    output = capsys.readouterr().out
    if error:
        assert any("✗" in line and error in line for line in output.splitlines())
    else:
        assert "180.2 s (3:00)" in output


def test_project_checks_default_tracks_against_the_mounted_voice_interval(tmp_path):
    (tmp_path / "index.html").write_text(
        '<div data-composition-id="main" data-start="0" data-duration="120"></div>'
        '<audio id="el-01-voice" data-start="4" data-duration="10"></audio>'
        '<audio id="el-02-voice" data-start="90" data-duration="12"></audio>'
        '<audio id="bgm" data-start="0" data-duration="120"></audio>'
    )
    picture = {"codec_type": "video", "start_time": "2", "duration": "120"}
    other_audio = {"codec_type": "audio", "start_time": "2", "duration": "120"}
    primary = {
        "codec_type": "audio", "start_time": "6", "duration": "98",
        "disposition": {"default": 1},
    }
    metadata = {"format": {"start_time": "2"}, "streams": [picture, other_audio, primary]}

    def results():
        checks = []
        C.check_project(tmp_path, metadata, lambda ok, msg: checks.append(ok))
        return checks

    assert results() == [True, True]
    for duration in ("18", "inf", "NaN", "N/A"):
        primary["duration"] = duration
        assert results() == [True, False], duration
    primary["start_time"], primary["duration"] = "20", "110"
    picture["duration"] = "110"
    assert results() == [False, False]


@pytest.mark.parametrize("fragment", [
    '<div data-composition-id="main" data-duration="9"></div>',
    '<audio id="s-voice" data-start="-1" data-duration="3">',
    '<audio id="s-voice" data-start="0" data-duration="3">',
    '<audio id="s-voice" data-start="8" data-duration="5">',
    '<audio id="s-voice" data-start="1e308" data-duration="1e308">',
    '<audio id="s-voice" data-start="2" data-start="3" data-duration="1">',
])
def test_track_length_cannot_rescue_an_invalid_mount(tmp_path, fragment):
    (tmp_path / "index.html").write_text(
        '<div data-composition-id="main" data-start="1" data-duration="10"></div>' + fragment)
    streams = [{"codec_type": kind, "duration": 30, "start_time": 0}
               for kind in ("video", "audio")]
    results = []
    C.check_project(tmp_path, {"format": {}, "streams": streams}, lambda ok, msg: results.append(ok))
    assert results == [False]


def test_subframe_rounding_and_missing_playback(tmp_path):
    (tmp_path / "index.html").write_text(
        '<div data-composition-id="main" data-duration="1"></div>'
        '<audio id="s-voice" data-duration="1.02">')
    results = []
    C.check_project(tmp_path, {"format": {}, "streams": [
        {"codec_type": "video", "duration": "1", "start_time": 0}
    ]}, lambda ok, msg: results.append(ok))
    assert results == [True, False]
