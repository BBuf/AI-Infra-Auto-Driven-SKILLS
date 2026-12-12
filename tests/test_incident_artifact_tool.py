import importlib.util
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'skills/sglang-prod-incident-triage/scripts/incident_artifact_tool.py'
SPEC = importlib.util.spec_from_file_location('incident_artifact_tool', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_bundle_uses_all_dp_ranks_and_distinguishes_ready(tmp_path):
    (tmp_path / 'health.txt').write_text('ok')
    (tmp_path / 'ready.txt.error.json').write_text(json.dumps({'status': 503}))
    (tmp_path / 'metrics.txt.error.json').write_text(json.dumps({'status': 404}))
    (tmp_path / 'server_info.json').write_text(json.dumps({'enable_metrics': False, 'speculative_algorithm': 'EAGLE', 'internal_states': [{'avg_spec_accept_length': 1}]}))
    (tmp_path / 'loads_all.json').write_text(json.dumps({'loads': [
        {'dp_rank': 0, 'num_running_reqs': 3, 'num_waiting_reqs': 2, 'token_usage': .2, 'cache_hit_rate': .9},
        {'dp_rank': 1, 'num_running_reqs': 7, 'num_waiting_reqs': 5, 'token_usage': .95, 'cache_hit_rate': .1},
    ]}))
    result = MODULE.build_bundle_summary(tmp_path)
    assert result['point_in_time_load']['running_reqs'] == 10
    assert result['point_in_time_load']['waiting_reqs'] == 7
    assert result['point_in_time_load']['token_usage'] == .95
    assert [row['cache_hit_rate'] for row in result['point_in_time_load']['per_rank']] == [.9, .1]
    assert any('paused/draining' in signal for signal in result['signals'])
    assert any('metrics disabled' in signal for signal in result['signals'])
    assert result['speculative_accept_lengths'] == [1]


def test_health_timeout_does_not_claim_server_unhealthy(tmp_path):
    (tmp_path / 'health.txt.error.json').write_text(json.dumps({'status': -1, 'error': 'TimeoutError'}))
    result = MODULE.build_bundle_summary(tmp_path)
    assert any('no server health verdict' in signal for signal in result['signals'])
    assert not any('global unhealthy' in signal for signal in result['signals'])


def test_collect_health_waits_for_server_verdict(tmp_path, monkeypatch):
    calls = {}
    def fake_request(base_url, path, token, parse_json, timeout):
        calls[path] = timeout
        return {'ok': True, 'status': 200, 'text': '', 'json': {}}
    monkeypatch.setattr(MODULE, 'request_endpoint', fake_request)
    MODULE.collect_bundle('http://localhost:30000', None, str(tmp_path), 10)
    assert calls['/health'] >= 25
    assert calls['/health_generate'] >= 25
    assert calls['/ready'] == 10


def test_intake_backlog_on_second_rank_is_visible(tmp_path):
    loads = [
        {"dp_rank": rank, "num_running_reqs": 0, "num_waiting_reqs": 0,
         "num_unreceived_reqs": count, "num_unreceived_uncached_tokens": count * 10}
        for rank, count in enumerate([0, 4])
    ]
    (tmp_path / "loads_all.json").write_text(json.dumps({"loads": loads}))
    result = MODULE.build_bundle_summary(tmp_path)
    load = result["point_in_time_load"]
    assert load["total_reqs"] == 0  # Scheduler's running + waiting requests.
    assert load["unreceived_reqs"] == 4
    assert load["per_rank"][1]["num_unreceived_uncached_tokens"] == 40
    assert "unreceived=4" in MODULE.render_bundle_text(result)
    assert any("4 pushed requests" in s for s in result["signals"])
    assert not any("no running or waiting" in s for s in result["signals"])


def test_recollect_replaces_probe_status_and_selects_hicache_key(tmp_path, monkeypatch):
    calls = {}

    def request(base_url, path, token, parse_json, timeout):
        calls[path] = token
        status = ready_status if path == "/ready" else 200
        return {"ok": status == 200, "status": status, "text": "", "json": {}}

    monkeypatch.setattr(MODULE, "request_endpoint", request)
    for ready_status in (200, 404, 200):
        MODULE.collect_bundle("http://test", "api", str(tmp_path), 10, admin_token="admin")
        result = MODULE.build_bundle_summary(tmp_path)
        assert result["health"]["ready_status"] == ready_status
        assert result["health"]["ready_ok"] == (ready_status == 200)
        assert not any("paused/draining" in s for s in result["signals"])
    assert calls.pop("/hicache/storage-backend") == "admin"
    assert set(calls.values()) == {"api"}


def test_probe_credentials_stay_at_original_url(monkeypatch):
    from urllib.request import HTTPRedirectHandler

    def redirect(req, timeout):
        assert req.get_header("Authorization") == "Bearer test-only"
        redirected = HTTPRedirectHandler().redirect_request(
            req, None, 302, "Found", {}, "https://other.example/probe"
        )
        assert redirected.get_header("Authorization") is None
        raise TimeoutError("test transport")

    monkeypatch.setattr(MODULE.request, "urlopen", redirect)
    result = MODULE.request_text("https://service.example", "/hicache/storage-backend", "test-only")
    assert result == (False, -1, "TimeoutError: test transport")


def test_dump_resolved_config_fallback(tmp_path):
    dump = tmp_path / 'dump.pkl'
    dump.write_bytes(pickle.dumps({'server_args': None, 'resolved_config': {'model_path': 'public/model', 'tp_size': 2}, 'config_updates': {'dtype': 'bf16'}, 'requests': []}))
    result = MODULE.summarize_dump_file(dump, 10, 40)
    assert 'public/model' in result
    assert 'Config updates:' in result


def test_current_phase_graph_schema_formats_without_crashing(tmp_path):
    # /server_info memory_usage.graph is phase→GiB on current main.
    (tmp_path / 'server_info.json').write_text(json.dumps({'internal_states': [
        {'memory_usage': {'weight': 10, 'kvcache': 20, 'graph': {'prefill': .5, 'decode': 1, 'draft_decode': .25}}}
    ]}))
    (tmp_path / 'loads_all.json').write_text(json.dumps({'loads': [
        {'dp_rank': 0, 'num_running_reqs': 3, 'num_waiting_reqs': 2, 'cache_hit_rate': .9},
        {'dp_rank': 1, 'num_running_reqs': 7, 'num_waiting_reqs': 5, 'cache_hit_rate': .1},
    ]}))
    result = MODULE.build_bundle_summary(tmp_path)
    assert result['capacity']['graph_gb'] == 1.75
    assert result['capacity']['graph_by_phase_gb']['draft_decode'] == .25
    assert result['point_in_time_load']['total_reqs'] == 17
    assert result['point_in_time_load']['cache_hit_rate'] is None
    assert 'graph_gb=1.750' in MODULE.render_bundle_text(result)


def test_empty_rank_snapshot_retains_frontend_intake_without_reporting_idle(tmp_path):
    snapshot = {"loads": [{"dp_rank": 1, "timestamp": 0, "num_running_reqs": 0,
                           "num_waiting_reqs": 0, "max_running_requests": 0,
                           "num_unreceived_reqs": 2}]}
    (tmp_path / "loads_all.json").write_text(json.dumps(snapshot))
    result = MODULE.build_bundle_summary(tmp_path)
    load = result["point_in_time_load"]
    assert load["running_reqs"] is None and load["token_usage"] is None
    assert load["unreceived_reqs"] == 2 and load["unpublished_dp_ranks"] == [1]
    assert result["capacity"]["effective_max_running_requests_per_dp"] is None
    assert not any("no running or waiting" in s for s in result["signals"])
    assert result["metrics"]["request_count"] is None
    assert result["health"]["health_ok"] is None
    assert "/health=not collected" in MODULE.render_bundle_text(result)


def test_load_fallback_keeps_one_snapshot_and_shows_later_rank_host_staging(tmp_path):
    all_file = tmp_path / "loads_all.json"
    all_file.write_text(json.dumps({"ok": False, "status": 503}))
    row = {"dp_rank": 1, "timestamp": 2, "num_running_reqs": 3,
           "num_waiting_reqs": 0, "queues": {"prealloc_ready": 4},
           "disaggregation": {"decode_host_pool_blocked": 1, "decode_host_staged_landed_reqs": 6}}
    secondary_name = "loads_core_queues_disagg.json"
    (tmp_path / secondary_name).write_text(json.dumps(
        {"ok": True, "json": {"process_start_time": 5, "loads": [{"dp_rank": 0, "timestamp": 0}, row]}}))
    (tmp_path / "metrics.txt").write_text('sglang:num_requests_total{worker="a"} 0\n')
    result = MODULE.build_bundle_summary(tmp_path)
    load = result["point_in_time_load"]
    assert (load["source_file"], load["running_reqs"], load["process_start_time"]) == (secondary_name, 3, 5)
    assert load["per_rank"][1]["queues"] == {"prealloc_ready": 4}
    assert any("DP 1: 6 host-staged" in signal for signal in result["signals"])
    assert "DP 1 queues: prealloc_ready=4" in MODULE.render_bundle_text(result)
    assert result["metrics"]["request_count"] == 0
    all_file.write_text(json.dumps({"loads": [{"dp_rank": 0, "num_running_reqs": 8}]}))
    result = MODULE.build_bundle_summary(tmp_path)
    assert result["point_in_time_load"]["running_reqs"] == 8
    assert result["point_in_time_load"]["source_file"] == "loads_all.json"
    assert not any("host-staged" in s for s in result["signals"])


def test_active_health_probe_is_reported_separately_from_transport(tmp_path):
    (tmp_path / 'health.txt').write_text('ok')
    (tmp_path / 'health_generate.txt.error.json').write_text('{"status": 503}')
    (tmp_path / 'ready.txt.error.json').write_text('{"status": -1}')
    result = MODULE.build_bundle_summary(tmp_path)
    assert result["health"]["ready_ok"] is None
    assert result["health"]["health_generate_ok"] is False
    text = MODULE.render_bundle_text(result)
    assert "/ready=transport error" in text and "/health_generate=HTTP 503" in text
    assert any("/health_generate returned HTTP 503" in s for s in result["signals"])


def test_damaged_endpoint_keeps_other_evidence_and_reports_affected_files(tmp_path):
    (tmp_path / "loads_all.json").write_bytes(b'{"loads":[')
    (tmp_path / "loads_core_queues_disagg.json").write_text(json.dumps({"loads": [
        {"dp_rank": 0, "num_running_reqs": 4, "num_waiting_reqs": 2}]}))
    (tmp_path / "server_info.json").write_text('{"json":[]}')
    (tmp_path / "health.txt").write_text("ok")
    (tmp_path / "ready.txt").write_text("old ready")
    (tmp_path / "ready.txt.error.json").write_bytes(b"\xff")
    summary = MODULE.build_bundle_summary(tmp_path)
    assert summary["point_in_time_load"]["source_file"] == "loads_core_queues_disagg.json"
    assert summary["point_in_time_load"]["running_reqs"] == 4
    assert summary["health"]["health_ok"] is True
    assert summary["health"]["ready_ok"] is None
    assert set(summary["invalid_artifacts"]) == {"loads_all.json", "server_info.json", "ready.txt.error.json"}
    assert "loads_all.json" in MODULE.render_bundle_text(summary)


def test_timestamped_scrape_preserves_stage_labels_and_missing_totals(tmp_path):
    stage = r'stage="预填}|\"hot\"\\cold\nend",tp_rank="1"'
    (tmp_path / "metrics.txt").write_text(
        'sglang:num_requests_total{worker="one"} 12 1700000000000\n'
        'sglang:prompt_tokens_total{worker="one"} 8. 1700000000000\n'
        'sglang:prompt_tokens_total{worker="two"} NaN 1700000000000\n'
        f'sglang:per_stage_req_latency_seconds_sum{{{stage}}} .75 1700000000000\n'
        f'sglang:per_stage_req_latency_seconds_count{{{stage}}} 3 1700000000000\n'
    )
    summary = MODULE.build_bundle_summary(tmp_path)
    assert summary["metrics"]["request_count"] == 12
    assert summary["metrics"]["prompt_tokens_total"] is None
    assert summary["metrics"]["stage_avg_seconds_max_tp_rank"] == {'预填}|"hot"\\cold\nend': .25}
    json.dumps(summary, allow_nan=False)


def test_scrape_interval_respects_labels_histogram_counts_and_counter_reset(tmp_path):
    first, last = tmp_path / "before.prom", tmp_path / "after.prom"
    def scrape(tokens, duration, count, workers):
        return (f'sglang:prompt_tokens_total{{model="x"}} {tokens}\n'
                f'sglang:time_to_first_token_seconds_sum{{model="x"}} {duration}\n'
                f'sglang:time_to_first_token_seconds_count{{model="x"}} {count}\n'
                + ''.join(f'sglang:num_requests_total{{worker="{w}"}} 2\n' for w in workers))
    first.write_text(scrape(1200, 10, 4, [0, 1]))
    last.write_text(scrape(1300, 14, 6, [0]))
    result = MODULE.compare_scrapes(first, last)
    assert result["interval"]["prompt_tokens"] == 100
    assert result["interval"]["avg_ttft_seconds"] == 2
    assert result["interval"]["requests"] is None
    assert "changed" in result["unavailable"]["sglang:num_requests_total"]
    last.write_text(scrape(100, 10, 4, [0, 1]))
    result = MODULE.compare_scrapes(first, last)
    assert result["interval"]["prompt_tokens"] is None
    assert result["interval"]["avg_ttft_seconds"] is None
    assert result["interval"]["requests"] == 0
    first.write_text(first.read_text() + 'process_start_time_seconds 1\n')
    last.write_text(last.read_text() + 'process_start_time_seconds 2\n')
    assert MODULE.compare_scrapes(first, last)["interval"]["requests"] is None


def test_scrapes_preserve_idle_and_busy_ranks_and_weight_histograms(tmp_path):
    before, after = tmp_path / "a", tmp_path / "b"
    def scrape(rows):
        return "".join(
            f'sglang:{name}{{rank="{rank}"}} {value}\n'
            for rank, count, elapsed in rows
            for name, value in [
                ("num_requests_total", count),
                ("queue_time_seconds_count", count),
                ("queue_time_seconds_sum", elapsed),
            ])
    before.write_text(scrape([(0, 1, 1), (1, 1, 2), (2, 1, 1)]))
    after.write_text(scrape([(2, 1, 1), (1, 4, 5), (0, 2, 6)]))
    report = MODULE.compare_scrapes(before, after)
    assert report["interval"]["avg_queue_seconds"] == 2
    assert [x["delta"] for x in report["series"]["requests"]] == [1, 3, 0]
    assert [x["average_seconds"] for x in report["series"]["queue"]] == [5, 1, None]
    after.write_text(scrape([(0, 2, 6), (1, 4, 5), (2, 1, 3)]))
    report = MODULE.compare_scrapes(before, after)
    assert report["interval"]["avg_queue_seconds"] is None
    assert "sglang:queue_time_seconds" in report["unavailable"]
    assert report["interval"]["requests"] == 4
