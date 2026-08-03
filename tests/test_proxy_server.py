"""Smoke test: the recording proxy server boots and serves its session API.

Starts `openforgerl/proxy/vllm_proxy.py` on a free port and, using the real
vLLMEngineProxyClient, verifies: /health answers, add_session returns proxied
llm_args, unknown models are rejected by the chat route, and finish_session
returns the (empty) recorded trajectory. No inference engine is contacted.

Requires a local tokenizer/processor for the proxy's trim_messages helper —
set OPFORGE_LLM_UTIL_HELPER_PROCESSOR, or keep the default checkout under
tmp/processors/Qwen; the test skips if neither is available.

Run:  pytest tests/test_proxy_server.py   (or)   python tests/test_proxy_server.py
"""
import asyncio
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

STARTUP_TIMEOUT = 180  # transformers import + processor load can be slow


def _processor_path() -> str | None:
    p = os.environ.get("OPFORGE_LLM_UTIL_HELPER_PROCESSOR")
    if p:
        return p
    default = REPO_ROOT / "tmp" / "processors" / "Qwen"
    return str(default) if default.exists() else None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_proxy_server_boots_and_serves_sessions():
    processor = _processor_path()
    if processor is None:
        try:
            import pytest
            pytest.skip("no local processor for OPFORGE_LLM_UTIL_HELPER_PROCESSOR")
        except ImportError:
            print("SKIP: no local processor for OPFORGE_LLM_UTIL_HELPER_PROCESSOR")
            return

    # the client import below also loads the tokenizer helper — set for this
    # process too, not just the server subprocess
    os.environ["OPFORGE_LLM_UTIL_HELPER_PROCESSOR"] = processor

    port = _free_port()
    env = dict(os.environ)
    env.update({
        "OPFORGE_LLM_UTIL_HELPER_PROCESSOR": processor,
        "OPFORGE_VLLM_PROXY_PUBLIC_IP": "127.0.0.1",
        "OPFORGE_VLLM_PROXY_PUBLIC_PORT": str(port),
        "OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL": "1",
    })
    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "openforgerl" / "proxy" / "vllm_proxy.py"), str(port)],
        cwd=REPO_ROOT, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        # 1. /health answers within the startup budget
        deadline = time.time() + STARTUP_TIMEOUT
        while True:
            if proc.poll() is not None:
                out = proc.stdout.read().decode(errors="replace")[-2000:]
                raise AssertionError(f"proxy exited during startup (rc={proc.returncode}):\n{out}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    assert r.status == 200
                    break
            except (OSError, urllib.error.URLError):
                if time.time() > deadline:
                    raise AssertionError(f"proxy /health not up within {STARTUP_TIMEOUT}s")
                time.sleep(1.0)

        # 2. session lifecycle via the real client (no engine contact needed)
        from openforgerl.proxy.vllm_proxy import vLLMEngineProxyClient

        async def session_roundtrip():
            client = vLLMEngineProxyClient(
                proxy_server_url=f"http://127.0.0.1:{port}",
                engine_base_url="http://127.0.0.1:9",  # never contacted by this test
                model_id="dummy-model",
                api_key="empty",
                max_input_tokens=1024,
                max_tokens=64,
                temperature=1.0,
            )
            llm_args = await client.add_session("smoke-session")
            assert llm_args.get("model_id", "").startswith("model-"), llm_args
            assert str(port) in llm_args.get("base_url", ""), llm_args
            traj = await client.finish_session("smoke-session")
            assert traj.get("io_pairs") == [], f"expected empty io_pairs, got {traj!r}"

        asyncio.run(session_roundtrip())

        # 3. unknown model ids are rejected by the chat route
        import json
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "no-such-model",
                             "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                body = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = json.loads(e.read().decode())
        assert "error" in str(body), f"expected mapping error, got {body!r}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    test_proxy_server_boots_and_serves_sessions()
    print("OK: proxy server smoke test passed")
