"""Tests for trusted SGLang incident-request replay."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "sglang-prod-incident-triage"
    / "scripts"
    / "replay_trusted_request_dump.py"
)


def load_replay_module():
    spec = importlib.util.spec_from_file_location("replay_trusted_request_dump", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestReplayArgumentValidation(unittest.TestCase):
    def setUp(self):
        self.mod = load_replay_module()

    def test_rejects_nonpositive_speed(self):
        args = SimpleNamespace(speed=0, parallel=1, timeout=120)
        with self.assertRaisesRegex(ValueError, "--speed must be greater than zero"):
            self.mod.validate_replay_args(args)

    def test_rejects_nonpositive_parallelism(self):
        args = SimpleNamespace(speed=1, parallel=0, timeout=120)
        with self.assertRaisesRegex(ValueError, "--parallel must be greater than zero"):
            self.mod.validate_replay_args(args)

    def test_rejects_nonpositive_timeout(self):
        args = SimpleNamespace(speed=1, parallel=1, timeout=0)
        with self.assertRaisesRegex(ValueError, "--timeout must be greater than zero"):
            self.mod.validate_replay_args(args)

    def test_accepts_positive_values(self):
        args = SimpleNamespace(speed=0.5, parallel=2, timeout=1)
        self.mod.validate_replay_args(args)


class TestReplayHttpHandling(unittest.TestCase):
    def setUp(self):
        self.mod = load_replay_module()

    def test_http_error_is_raised_before_response_body_is_consumed(self):
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("server error")
        args = SimpleNamespace(
            host="127.0.0.1",
            port=30000,
            speed=1,
            ignore_eos=False,
            timeout=10,
        )
        record = ({"text": "hello"}, {}, 100.0, 101.0)

        with patch.object(self.mod.requests, "post", return_value=response):
            with self.assertRaises(requests.HTTPError):
                self.mod.run_one_request(record, args, 0.0, 100.0, 0)

        response.raise_for_status.assert_called_once_with()
        response.json.assert_not_called()
        response.iter_lines.assert_not_called()

    def test_replay_uses_target_url_and_normal_api_key(self):
        for options, url, headers in [
            ({}, "http://host:30123/generate", {}),
            ({"base_url": "https://gateway/sglang/", "token": "serving-key"},
             "https://gateway/sglang/generate", {"Authorization": "Bearer serving-key"}),
        ]:
            with self.subTest(url=url):
                args = SimpleNamespace(host="host", port=30123, speed=1, ignore_eos=False, timeout=10, **options)
                response = Mock(status_code=200)
                response.json.return_value = {"meta_info": {"id": "r"}}
                with patch.object(self.mod.requests, "post", return_value=response) as post, patch("builtins.print"):
                    self.mod.run_one_request(({"text": "test"}, {}, 1, 1), args, 0, 1, 0)
                assert post.call_args.args == (url,)
                assert post.call_args.kwargs["headers"] == headers

    def replay(self, response, *, stream=True, request=None):
        args = SimpleNamespace(
            host="localhost", port=30000, speed=2, ignore_eos=False, timeout=10
        )
        record = (dict(request or {"text": "hello"}, stream=stream), {}, 110.0, 111.0)
        with patch.object(
            self.mod.requests, "post", return_value=response
        ), patch.object(
            self.mod.time, "monotonic", side_effect=[103, 105, 108]
        ), patch.object(
            self.mod.time, "sleep"
        ) as sleep, patch(
            "builtins.print"
        ) as output:
            self.mod.run_one_request(record, args, 100.0, 100.0, 4)
        # The worker became available three seconds into the five-second offset.
        sleep.assert_called_once_with(2)
        return [json.loads(call.args[0]) for call in output.call_args_list]

    def test_stream_counts_complete_body_and_preserves_batch_indices(self):
        def frame(index, reason):
            meta = {
                "id": f"rid-{index}",
                "finish_reason": reason,
                "completion_tokens": 1,
            }
            return b"data: " + json.dumps({"index": index, "meta_info": meta}).encode()

        response = Mock(status_code=200)
        response.iter_lines.return_value = [
            frame(1, None),
            frame(0, {"type": "stop"}),
            frame(1, {"type": "length"}),
            b"data: [DONE]",
        ]
        rows = self.replay(
            response, request={"text": "hello", "sampling_params": {"n": 2}}
        )
        assert {(row["batch_index"], row["rid"]) for row in rows} == {
            (0, "rid-0"),
            (1, "rid-1"),
        }
        assert all(row["elapsed_seconds"] == 3 and row["idx"] == 4 for row in rows)
        response.close.assert_called_once()

    def test_inband_and_truncated_streams_fail_replay(self):
        event = b'data: {"meta_info":{"id":"rid-2","finish_reason":null}}'
        for events, message in [
            (
                [
                    b'data: {"error":{"message":"invalid input","code":400}}',
                    b"data: [DONE]",
                ],
                "invalid input",
            ),
            (
                [
                    b'data: {"meta_info":{"id":"r","finish_reason":{"type":"abort","status_code":503}}}',
                    b"data: [DONE]",
                ],
                "aborted.*503",
            ),
            ([event], "before \\[DONE\\]"),
            ([event, b"data: [DONE]"], "no final generation"),
            ([b"data: [DONE]"], "no final generation"),
        ]:
            with self.subTest(events=events):
                response = Mock(status_code=200)
                response.iter_lines.return_value = events
                with self.assertRaisesRegex(ValueError, message):
                    self.replay(response)
                response.close.assert_called_once()

    def test_nonstream_batch_outputs_keep_each_member(self):
        response = Mock(status_code=200)
        response.json.return_value = [
            {"meta_info": {"id": "one"}},
            {"meta_info": {"id": "two"}},
        ]
        rows = self.replay(response, stream=False, request={"text": ["a", "b"]})
        assert [(row["batch_index"], row["rid"]) for row in rows] == [
            (0, "one"),
            (1, "two"),
        ]

    def test_incomplete_batch_is_not_a_success_after_done(self):
        def stream(*indices):
            response = Mock(status_code=200)
            response.iter_lines.return_value = [
                b"data: "
                + json.dumps({"index": i, "meta_info": {"id": str(i)}}).encode()
                for i in indices
            ] + [b"data: [DONE]"]
            return response

        batch = {"input_ids": [[1, 2], [3]]}
        parallel = {
            "input_ids": [1, 2],
            "sampling_params": {"n": 2, "beam_width": None},
        }
        for request, indices, msg in [
            (batch, [1], "1 of 2"),
            (parallel, [0], "1 of 2"),
            (batch, [0, 3], "invalid output index 3"),
        ]:
            with self.subTest(request=request, indices=indices), self.assertRaisesRegex(
                ValueError, msg
            ):
                self.replay(stream(*indices), request=request)
        response = Mock(status_code=200)
        response.json.return_value = [{"meta_info": {"id": "only"}}]
        with self.assertRaisesRegex(ValueError, "1 of 2"):
            self.replay(response, stream=False, request=batch)
        for request, expected in [
            ({"input_embeds": [[1.0, 2.0], [3.0, 4.0]]}, 1),
            ({"input_embeds": [[[1.0, 2.0]], [[3.0, 4.0]]]}, 2),
            (
                {
                    "text": ["p", "q"],
                    "sampling_params": [{"n": 4, "beam_width": 4}] * 2,
                },
                2,
            ),
            ({"input_ids": [], "session_params": {"id": "s"}}, 1),
        ]:
            self.assertEqual(self.mod.expected_outputs(request, {}), expected)

    def test_batch_sampling_controls_preserve_per_prompt_lengths(self):
        args = SimpleNamespace(
            host="localhost", port=30000, speed=1, ignore_eos=True, timeout=10
        )
        params = [{"temperature": 0}, {"temperature": 1}]
        expected = [
            {"meta_info": {"completion_tokens": 2}},
            {"meta_info": {"completion_tokens": 5}},
        ]
        record = ({"text": ["a", "b"], "sampling_params": params}, expected, 100, 103)
        response = Mock(status_code=200)
        response.json.return_value = expected
        with patch.object(
            self.mod.requests, "post", return_value=response
        ) as post, patch("builtins.print"):
            self.mod.run_one_request(record, args, 0, 100, 0)
        assert post.call_args.kwargs["json"]["sampling_params"] == [
            {"temperature": 0, "ignore_eos": True, "max_new_tokens": 2},
            {"temperature": 1, "ignore_eos": True, "max_new_tokens": 5},
        ]
        assert params == [{"temperature": 0}, {"temperature": 1}]


if __name__ == "__main__":
    unittest.main()
