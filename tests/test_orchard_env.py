"""Smoke test: orchard_env sandbox lifecycle with the endpoints this repo uses.

Two layers:
- test_compat_layer_api: offline — orchard_env is installed and
  openforgerl.orchard_compat extends it with the OpenForge extras.
- test_sandbox_lifecycle: against the sandbox cluster — create a sandbox from
  an OSWorld image (entrypoint boots Xvfb + controller on :5000), exec commands
  (both wait modes), upload/download a file, relay an HTTP call to the in-pod
  controller, and delete. This covers every sandbox endpoint used by the
  rollout code and the envs.

Cluster config comes from SANDBOX_BASE_URL / SANDBOX_API_KEY (orchard_env's
convention); the lifecycle test skips if SANDBOX_BASE_URL is unset.

Run:  pytest tests/test_orchard_env.py   (or)   python tests/test_orchard_env.py
"""
import asyncio
import inspect
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OSWORLD_IMAGE = os.environ.get("OPFORGE_TEST_IMAGE", "jasonyux/openforge:osworld-xvfb-adwaita")


def test_compat_layer_api():
    """orchard_env installed + compat layer exposes the OpenForge extras."""
    import orchard_env
    from openforgerl.orchard_compat import (
        AsyncSandboxClient,
        AsyncSandboxInstance,
        JobResult,
        SandboxClient,
        SandboxInstance,
    )

    assert issubclass(AsyncSandboxClient, orchard_env.AsyncSandboxClient)
    assert issubclass(SandboxClient, orchard_env.SandboxClient)
    assert issubclass(JobResult, orchard_env.JobResult)

    create_params = inspect.signature(AsyncSandboxClient.create_sandbox).parameters
    for extra in ("ephemeral_storage", "use_entrypoint", "agent_port", "command"):
        assert extra in create_params, f"create_sandbox missing OpenForge extra: {extra}"
    assert "wait_by_polling" in inspect.signature(AsyncSandboxInstance.exec).parameters
    assert hasattr(AsyncSandboxInstance, "call") and hasattr(SandboxInstance, "call")

    from openforgerl import AsyncSandboxClient as Reexported
    assert Reexported is AsyncSandboxClient


def test_sandbox_lifecycle():
    """create -> exec -> file ops -> in-pod call -> delete, on the real cluster."""
    base_url = os.environ.get("SANDBOX_BASE_URL")
    if not base_url:
        try:
            import pytest
            pytest.skip("SANDBOX_BASE_URL not set — no sandbox cluster configured")
        except ImportError:
            print("SKIP: SANDBOX_BASE_URL not set — no sandbox cluster configured")
            return

    from openforgerl.orchard_compat import AsyncSandboxClient

    async def lifecycle():
        async with AsyncSandboxClient() as client:  # reads SANDBOX_BASE_URL / SANDBOX_API_KEY
            health = await client.health()
            assert health.get("status") == "healthy", health

            sandbox = await client.create_sandbox(
                image=OSWORLD_IMAGE,
                block_network=False,
                cpu="4",
                memory="4Gi",
                ephemeral_storage="12Gi",
                timeout=300,
                use_entrypoint=True,  # boot the image's Xvfb + controller
                agent_port=5000,      # readiness gates on the controller port
            )
            try:
                # exec — server-side wait
                r = await sandbox.exec("echo 'Hello, Orchard!'")
                assert r.exit_code == 0 and "Hello, Orchard!" in r.stdout, (r.exit_code, r.stdout)

                # exec — polling mode (how the rollout code runs agent commands)
                r = await sandbox.exec("pwd; ls -la /", timeout=60,
                                       wait_by_polling=True, poll_interval=1.0)
                assert r.exit_code == 0 and "/" in r.stdout, (r.exit_code, r.stdout)

                # file upload -> read back in the pod -> download
                payload = f"openforgerl-smoke-{int(time.time())}".encode()
                await sandbox.upload_content(payload, "/tmp/_smoke.txt")
                r = await sandbox.exec("cat /tmp/_smoke.txt")
                assert r.stdout.strip() == payload.decode(), r.stdout
                local = "/tmp/_orchard_smoke_download.txt"
                await sandbox.download_file("/tmp/_smoke.txt", local)
                assert Path(local).read_bytes() == payload
                Path(local).unlink(missing_ok=True)

                # call() — HTTP relay to the in-pod OSWorld controller
                r = await sandbox.call(method="GET", port=5000, path="/health", timeout=30)
                assert r.exit_code == 200, (r.exit_code, r.error, r.data)
            finally:
                await sandbox.delete()

    asyncio.run(lifecycle())


if __name__ == "__main__":
    test_compat_layer_api()
    print("OK: compat layer API test passed")
    test_sandbox_lifecycle()
    print("OK: sandbox lifecycle test passed (or skipped)")
