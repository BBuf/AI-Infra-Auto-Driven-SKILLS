"""Exercise the host profiler's process and artifact boundaries without Docker or a GPU."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from textwrap import dedent

import pytest


HOST = (Path(__file__).resolve().parents[1] / "skills" / "llm-torch-profiler-analysis"
        / "scripts" / "run_vllm_torch_profile_host.sh")
OWNED_ID = "deadbeef0001"


@pytest.fixture
def run_host(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    artifacts = tmp_path / "host artifacts"
    events = tmp_path / "docker.jsonl"

    def command(name, code):
        stub = tools / name
        stub.write_text(f"#!{sys.executable}\n" + dedent(code))
        stub.chmod(0o755)

    command("docker", """
        import json, os, sys
        from pathlib import Path

        op, *args = sys.argv[1:]
        events = Path(os.environ["DOCKER_EVENTS"])
        with events.open("a") as f:
            print(json.dumps([op, *args]), file=f)
        state = events.with_name("owned")
        cid, mode = os.environ["OWNED_ID"], os.environ["RUN_MODE"]
        if op == "create":
            if mode == "collision" or state.exists():
                sys.exit(125)
            state.touch()
            print(cid)
        elif op in ("start", "inspect", "logs", "rm"):
            if args[-1] != cid or not state.exists():
                sys.exit("unknown container " + args[-1])
            if op == "start":
                if mode == "start-fails":
                    print("OCI runtime start failed", file=sys.stderr)
                    sys.exit(125)
                print(cid)
            elif op == "logs":
                print("server log from " + cid)
            elif op == "inspect":
                print("false" if mode == "exited" else "true")
            else:
                state.unlink()
        else:
            sys.exit("unexpected docker command " + op)
    """)
    command("curl", """
        import json, os, sys
        from pathlib import Path
        events = Path(os.environ["DOCKER_EVENTS"])
        with events.open("a") as f:
            print(json.dumps(["curl", *sys.argv[1:]]), file=f)
        if os.environ["RUN_MODE"] == "readiness-retry":
            timed_out = events.with_name("timed-out")
            if not timed_out.exists():
                timed_out.touch()
                sys.exit(28)
        print(json.dumps({"data": [{"id": "public/model"}]}))
    """)
    command("python3", """
        import json, os, sys
        from pathlib import Path

        script = Path(sys.argv[1]).name
        if script == "analyze_llm_torch_profile.py":
            output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
            (output / "worker.pt.trace.json").write_text('{"traceEvents": []}')
            print("profile complete")
        elif script == "probe_llm_server.py":
            failed = os.environ["RUN_MODE"] == "probe-fails"
            print(json.dumps({"requests": 1, "success": int(not failed), "errors": int(failed)}))
            sys.exit(int(failed))
        else:
            os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
    """)

    def invoke(mode, *, occupied=False):
        env = {**os.environ, "PATH": str(tools) + os.pathsep + os.environ["PATH"],
               "DOCKER_EVENTS": str(events), "OWNED_ID": OWNED_ID, "RUN_MODE": mode}
        env.pop("HF_TOKEN", None)
        env.pop("HUGGINGFACE_HUB_TOKEN", None)
        with socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            if occupied:
                port.listen()
            result = subprocess.run(
                ["bash", str(HOST), "--model", "public/model", "--run-dir", str(artifacts),
                 "--hf-cache", str(tmp_path / "cache"), "--container-name", "caller-picked",
                 "--port", str(port.getsockname()[1]), "--gpus", "1"],
                env=env, capture_output=True, text=True, timeout=12,
            )
        actions = [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
        return result, artifacts, actions

    return invoke


@pytest.mark.parametrize("mode", ["success", "probe-fails"])
def test_public_model_persists_host_artifacts_and_probe_status(run_host, mode):
    result, artifacts, actions = run_host(mode)
    assert (result.returncode == 0) == (mode == "success"), result.stderr
    assert (artifacts / "server.log").read_text().strip() == f"server log from {OWNED_ID}"
    assert (artifacts / "analysis_vllm_live.txt").read_text().strip() == "profile complete"
    assert (artifacts / "vllm_profile" / "worker.pt.trace.json").exists()
    probe = json.loads((artifacts / "benchmark_vllm.json").read_text())
    assert probe["errors"] == int(mode == "probe-fails")
    assert [action[-1] for action in actions if action[0] == "rm"] == [OWNED_ID]


def test_rejected_launch_never_removes_an_existing_named_container(run_host):
    result, _, actions = run_host("collision")
    assert result.returncode != 0
    assert [action[0] for action in actions] == ["create"]


def test_existing_listener_is_left_alone(run_host):
    result, _, actions = run_host("success", occupied=True)
    assert result.returncode != 0
    assert not actions


def test_early_server_exit_keeps_logs_and_skips_probe(run_host):
    result, artifacts, actions = run_host("exited")
    assert result.returncode != 0
    assert (artifacts / "server.log").read_text().strip() == f"server log from {OWNED_ID}"
    assert not (artifacts / "benchmark_vllm.json").exists()
    assert [action[-1] for action in actions if action[0] == "rm"] == [OWNED_ID]


def test_failed_start_cleans_up_created_container_and_allows_retry(run_host):
    result, _, actions = run_host("start-fails")
    assert result.returncode == 125
    assert [op for op, *_ in actions] == ["create", "start", "logs", "rm"]
    assert all(args[-1] == OWNED_ID for args in actions[1:])
    retry, _, _ = run_host("success")
    assert retry.returncode == 0, retry.stderr


def test_readiness_retries_a_timed_out_http_request(run_host):
    result, _, actions = run_host("readiness-retry")
    assert result.returncode == 0, result.stderr
    probes = [args for op, *args in actions if op == "curl"]
    assert len(probes) == 2
    for args in probes:
        assert 0 < float(args[args.index("--max-time") + 1]) <= 10
