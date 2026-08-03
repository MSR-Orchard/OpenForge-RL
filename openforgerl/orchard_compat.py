"""OpenForge extensions over the orchard_env sandbox client.

This repo depends on `orchard_env <https://github.com/microsoft/Orchard>`_ for
sandbox orchestration. The deployed orchestrator supports a few features the
upstream client does not expose yet, and OpenForge relies on them:

- ``create_sandbox(ephemeral_storage=, use_entrypoint=, agent_port=, command=)``
- ``sandbox.call(...)`` — HTTP requests to the env server inside the pod
  (``/sandboxes/{id}/call``), whose ``JobResult.data`` carries the response
- ``sandbox.exec(wait_by_polling=True)`` — submit a job and poll client-side
  instead of holding an HTTP request open for long-running agent commands
- ``EnvError(stage="sandbox/create")`` on creation failures, which the rollout
  layer catches to score the episode instead of crashing

Everything else is inherited unchanged. The ``create_sandbox``/``exec`` bodies
are vendored from orchard_env (same flow, extended payload / result class) —
drop the vendored copies once these features are upstreamed.
"""

import asyncio
import time
import uuid

import aiohttp
import requests

from orchard_env.client.sandbox_client import (
    AsyncSandboxClient as _OrchardAsyncSandboxClient,
    AsyncSandboxInstance as _OrchardAsyncSandboxInstance,
    JobResult as _OrchardJobResult,
    SandboxClient as _OrchardSandboxClient,
    SandboxInstance as _OrchardSandboxInstance,
    _pending_cleanup,
)

from openforgerl.errors import EnvError
from openforgerl.serialization import deserialize_b64

__all__ = [
    "JobResult",
    "SandboxClient",
    "AsyncSandboxClient",
    "SandboxInstance",
    "AsyncSandboxInstance",
]


class JobResult(_OrchardJobResult):
    """orchard JobResult plus the deserialized ``data`` payload.

    ``/call`` responses ship the env server's HTTP response in the job's
    ``data`` field (base64-serialized by the orchestrator).
    """

    def __init__(self, data: dict):
        super().__init__(data)
        self.data: dict = deserialize_b64(data.get("data") or "")


class SandboxInstance(_OrchardSandboxInstance):
    def get_job(self, job_id: str) -> JobResult:
        response = self._client._request("GET", f"/jobs/{job_id}")
        return JobResult(response)

    def call(
        self,
        method: str = "GET",
        pod_ip: str | None = "",
        port: int = 9999,
        path: str = "/",
        headers: dict[str, str] | None = None,
        body: str | None = None,
        timeout: int | None = None,
        wait: bool = True,
        poll_interval: float = 1.0,
    ) -> JobResult:
        """Call a service endpoint inside the sandbox (e.g. the env server).

        Returns a JobResult whose ``data`` holds the HTTP response and whose
        ``exit_code`` holds the HTTP status code.
        """
        if self._deleted:
            raise RuntimeError("Sandbox has been deleted")

        response = self._client._request(
            "POST",
            f"/sandboxes/{self.sandbox_id}/call",
            json={
                "method": method,
                "pod_ip": pod_ip,
                "port": port,
                "path": path,
                "headers": headers,
                "body": body,
                "timeout_seconds": timeout,
            },
        )
        job_id = response["job_id"]

        if not wait:
            return JobResult({
                "job_id": job_id,
                "sandbox_id": self.sandbox_id,
                "command": f"CALL {method} {path}",
                "status": "queued",
                "created_at": time.time(),
            })

        while True:
            result = self.get_job(job_id)
            if result.is_complete:
                return result
            time.sleep(poll_interval)


class AsyncSandboxInstance(_OrchardAsyncSandboxInstance):
    async def get_job(self, job_id: str) -> JobResult:
        response = await self._client._request("GET", f"/jobs/{job_id}")
        return JobResult(response)

    async def call(
        self,
        method: str = "GET",
        pod_ip: str | None = "",
        port: int = 9999,
        path: str = "/",
        headers: dict[str, str] | None = None,
        body: str | None = None,
        timeout: int | None = None,
        wait: bool = True,
        poll_interval: float = 1.0,
    ) -> JobResult:
        """Async variant of :meth:`SandboxInstance.call`."""
        if self._deleted:
            raise RuntimeError("Sandbox has been deleted")

        call_timeout = timeout or 300
        server_wait_timeout = aiohttp.ClientTimeout(
            total=call_timeout + 60,
            sock_connect=30,
            sock_read=call_timeout + 60,
        )
        response = await self._client._request(
            "POST",
            f"/sandboxes/{self.sandbox_id}/call",
            json={
                "method": method,
                "pod_ip": pod_ip,
                "port": port,
                "path": path,
                "headers": headers,
                "body": body,
                "timeout_seconds": timeout,
            },
            timeout=server_wait_timeout,
        )
        job_id = response["job_id"]

        if not wait:
            return JobResult({
                "job_id": job_id,
                "sandbox_id": self.sandbox_id,
                "command": f"CALL {method} {path}",
                "status": "queued",
                "created_at": time.time(),
            })

        while True:
            result = await self.get_job(job_id)
            if result.is_complete:
                return result
            await asyncio.sleep(poll_interval)

    async def exec(
        self,
        command,
        timeout: int | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        wait: bool = True,
        wait_by_polling: bool = False,
        poll_interval: float = 0.1,
        login_shell: bool = False,
        pty: bool = False,
        rows: int = 24,
        cols: int = 80,
    ):
        """orchard exec plus ``wait_by_polling`` (vendored, ext JobResult).

        With ``wait_by_polling=True`` the job is submitted without server-side
        wait and completion is detected by polling — preferred for long agent
        commands so no HTTP request is held open for the duration.
        """
        if pty:
            return await super().exec(
                command, timeout=timeout, cwd=cwd, env=env, wait=wait,
                poll_interval=poll_interval, login_shell=login_shell,
                pty=True, rows=rows, cols=cols,
            )
        if self._deleted:
            raise RuntimeError("Sandbox has been deleted")

        exec_timeout = timeout or 300

        try:
            server_wait_timeout = aiohttp.ClientTimeout(
                total=exec_timeout + 60,
                sock_connect=30,
                sock_read=exec_timeout + 60,
            )
            response = await self._client._request(
                "POST",
                f"/sandboxes/{self.sandbox_id}/exec",
                json={
                    "command": command,
                    "timeout_seconds": timeout,
                    "cwd": cwd,
                    "env": env,
                    "login_shell": login_shell,
                    "wait": wait and not wait_by_polling,
                },
                timeout=server_wait_timeout,
            )
            if response.get("status") in ("succeeded", "failed"):
                return JobResult(response)
            job_id = response["job_id"]
        except Exception:
            # If the wait=True request fails, fall back to non-wait + polling
            response = await self._client._request(
                "POST",
                f"/sandboxes/{self.sandbox_id}/exec",
                json={
                    "command": command,
                    "timeout_seconds": timeout,
                    "cwd": cwd,
                    "env": env,
                    "login_shell": login_shell,
                    "wait": False,
                },
            )
            job_id = response["job_id"]

        if not wait:
            return JobResult({
                "job_id": job_id,
                "sandbox_id": self.sandbox_id,
                "command": str(command),
                "status": "queued",
                "created_at": time.time(),
            })

        deadline = asyncio.get_running_loop().time() + exec_timeout + 60
        while True:
            result = await self.get_job(job_id)
            if result.is_complete:
                return result
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"Job {job_id} did not complete within {exec_timeout}s")
            await asyncio.sleep(poll_interval)


def _build_create_payload(
    image, block_network, prefix, sandbox_id, cpu, memory,
    ephemeral_storage, timeout, command, use_entrypoint, agent_port,
):
    payload = {"image": image, "block_network": block_network}
    if prefix:
        if not (sandbox_id and sandbox_id.startswith(f"{prefix}-")):
            sandbox_id = f"{prefix}-{sandbox_id or uuid.uuid4().hex[:8]}"
    if sandbox_id:
        payload["sandbox_id"] = sandbox_id
    if cpu:
        payload["cpu"] = cpu
    if memory:
        payload["memory"] = memory
    if ephemeral_storage:
        payload["ephemeral_storage"] = ephemeral_storage
    if timeout:
        payload["timeout"] = timeout
    if command:
        payload["command"] = command
    if use_entrypoint:
        payload["use_entrypoint"] = use_entrypoint
    if agent_port:
        payload["agent_port"] = agent_port
    return payload


class SandboxClient(_OrchardSandboxClient):
    def create_sandbox(
        self,
        image: str,
        block_network: bool = True,
        sandbox_id: str | None = None,
        cpu: str | None = None,
        memory: str | None = None,
        ephemeral_storage: str | None = None,
        timeout: int | None = None,
        command: str | None = None,
        use_entrypoint: bool = False,
        agent_port: int | None = None,
        wait_ready: bool = True,
        poll_interval: float = 1.0,
    ) -> SandboxInstance:
        payload = _build_create_payload(
            image, block_network, self.prefix, sandbox_id, cpu, memory,
            ephemeral_storage, timeout, command, use_entrypoint, agent_port,
        )
        created_sandbox_id = None
        server_timeout = timeout or 3600
        try:
            response = self._request("POST", "/sandboxes", json=payload)
            created_sandbox_id = response["sandbox_id"]
            server_timeout = response.get("timeout", server_timeout)

            self._created_sandboxes.add(created_sandbox_id)
            if self._auto_cleanup:
                _pending_cleanup.add((self.base_url, created_sandbox_id, self.api_key))

            if not wait_ready:
                return SandboxInstance(client=self, sandbox_id=created_sandbox_id, data=response)

            # Server-side wait first, then poll as fallback (mirrors orchard_env)
            try:
                wait_response = self._request(
                    "GET",
                    f"/sandboxes/{created_sandbox_id}/wait",
                    params={"timeout": server_timeout},
                )
                if wait_response.get("ready") or wait_response.get("status") == "ready":
                    return SandboxInstance(client=self, sandbox_id=created_sandbox_id, data=wait_response)
                status = wait_response.get("status", "")
                if status == "failed":
                    msg = wait_response.get("status_message", "Pod failed")
                    raise EnvError(f"Sandbox {created_sandbox_id} failed: {msg}", stage="sandbox/create")
                raise EnvError(
                    f"Sandbox {created_sandbox_id} wait returned non-ready: "
                    f"status={status}, message={wait_response.get('status_message', '')}",
                    stage="sandbox/create",
                )
            except requests.exceptions.HTTPError as e:
                if e.response is not None and e.response.status_code == 408:
                    raise TimeoutError(
                        f"Sandbox {created_sandbox_id} did not become ready within {server_timeout}s"
                    )
                if e.response is not None and e.response.status_code in (404, 405):
                    pass  # /wait endpoint not available — fall back to polling
                else:
                    raise

            start_time = time.time()
            while True:
                elapsed = time.time() - start_time
                if elapsed > server_timeout:
                    raise EnvError(
                        f"Sandbox {created_sandbox_id} did not become ready within {server_timeout}s",
                        stage="sandbox/create",
                    )
                status_response = self._request("GET", f"/sandboxes/{created_sandbox_id}")
                if status_response.get("ready") or status_response.get("status") == "ready":
                    return SandboxInstance(client=self, sandbox_id=created_sandbox_id, data=status_response)
                status = status_response.get("status", "")
                if status == "failed":
                    msg = status_response.get("status_message", "Pod failed")
                    raise EnvError(f"Sandbox {created_sandbox_id} failed: {msg}", stage="sandbox/create")
                if status == "unschedulable" and int(elapsed) % 30 == 0:
                    msg = status_response.get("status_message", "")
                    print(f"[{created_sandbox_id}] Waiting for node... ({int(elapsed)}s elapsed): {msg[:100]}")
                time.sleep(poll_interval)
        except (TimeoutError, KeyboardInterrupt):
            if created_sandbox_id:
                print(f"[Cleanup] Deleting sandbox {created_sandbox_id}...")
                self.delete_sandbox(created_sandbox_id)
            raise


class AsyncSandboxClient(_OrchardAsyncSandboxClient):
    async def create_sandbox(
        self,
        image: str,
        block_network: bool = True,
        sandbox_id: str | None = None,
        cpu: str | None = None,
        memory: str | None = None,
        ephemeral_storage: str | None = None,
        timeout: int | None = None,
        command: str | None = None,
        use_entrypoint: bool = False,
        agent_port: int | None = None,
        wait_ready: bool = True,
        poll_interval: float = 2.0,
    ) -> AsyncSandboxInstance:
        payload = _build_create_payload(
            image, block_network, self.prefix, sandbox_id, cpu, memory,
            ephemeral_storage, timeout, command, use_entrypoint, agent_port,
        )
        created_sandbox_id = None
        server_timeout = timeout or 3600
        try:
            response = await self._request("POST", "/sandboxes", json=payload)
            created_sandbox_id = response["sandbox_id"]
            server_timeout = response.get("timeout", server_timeout)

            self._created_sandboxes.add(created_sandbox_id)
            if self._auto_cleanup:
                _pending_cleanup.add((self.base_url, created_sandbox_id, self.api_key))

            if not wait_ready:
                return AsyncSandboxInstance(client=self, sandbox_id=created_sandbox_id, data=response)

            # Server-side wait first, then poll as fallback (mirrors orchard_env)
            try:
                wait_timeout = aiohttp.ClientTimeout(
                    total=server_timeout + 30,
                    sock_connect=30,
                    sock_read=server_timeout + 30,
                )
                wait_response = await self._request(
                    "GET",
                    f"/sandboxes/{created_sandbox_id}/wait",
                    params={"timeout": server_timeout},
                    timeout=wait_timeout,
                )
                if wait_response.get("ready") or wait_response.get("status") == "ready":
                    return AsyncSandboxInstance(client=self, sandbox_id=created_sandbox_id, data=wait_response)
                status = wait_response.get("status", "")
                if status == "failed":
                    msg = wait_response.get("status_message", "Pod failed")
                    raise EnvError(f"Sandbox {created_sandbox_id} failed: {msg}", stage="sandbox/create")
                raise EnvError(
                    f"Sandbox {created_sandbox_id} wait returned non-ready: "
                    f"status={status}, message={wait_response.get('status_message', '')}",
                    stage="sandbox/create",
                )
            except aiohttp.ClientResponseError as e:
                if e.status == 408:
                    raise TimeoutError(
                        f"Sandbox {created_sandbox_id} did not become ready within {server_timeout}s"
                    )
                if e.status in (404, 405):
                    pass  # /wait endpoint not available — fall back to polling
                else:
                    raise
            except TimeoutError:
                raise TimeoutError(
                    f"Sandbox {created_sandbox_id} did not become ready within {server_timeout}s"
                )

            start_time = asyncio.get_event_loop().time()
            while True:
                elapsed = asyncio.get_event_loop().time() - start_time
                if elapsed > server_timeout:
                    raise EnvError(
                        f"Sandbox {created_sandbox_id} did not become ready within {server_timeout}s",
                        stage="sandbox/create",
                    )
                status_response = await self._request("GET", f"/sandboxes/{created_sandbox_id}")
                if status_response.get("ready") or status_response.get("status") == "ready":
                    return AsyncSandboxInstance(client=self, sandbox_id=created_sandbox_id, data=status_response)
                status = status_response.get("status", "")
                if status == "failed":
                    msg = status_response.get("status_message", "Pod failed")
                    raise EnvError(f"Sandbox {created_sandbox_id} failed: {msg}", stage="sandbox/create")
                if status == "unschedulable" and int(elapsed) % 30 == 0:
                    msg = status_response.get("status_message", "")
                    print(f"[{created_sandbox_id}] Waiting for node... ({int(elapsed)}s elapsed): {msg[:100]}")
                await asyncio.sleep(poll_interval)
        except TimeoutError:
            if created_sandbox_id:
                print(f"[Cleanup] Timeout, deleting sandbox {created_sandbox_id}...")
                await self.delete_sandbox(created_sandbox_id)
            raise
        except asyncio.CancelledError:
            if created_sandbox_id:
                print(f"[Cleanup] Cancellation detected, deleting sandbox {created_sandbox_id}...")
                await self.delete_sandbox(created_sandbox_id)
            raise
