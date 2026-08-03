"""OpenForge RL - sandbox-orchestrated rollout engine (sandboxes via orchard_env)."""

from openforgerl.types import JobData


def __getattr__(name: str):
    """Lazy re-exports of the sandbox client classes.

    The classes live in ``openforgerl.orchard_compat`` (thin extensions over
    ``orchard_env``); deferring the import keeps ``import openforgerl`` cheap and
    avoids any package-init ordering issues.
    """
    _lazy = {
        "SandboxClient",
        "AsyncSandboxClient",
        "SandboxInstance",
        "AsyncSandboxInstance",
        "JobResult",
    }
    if name in _lazy:
        from openforgerl.orchard_compat import (  # noqa: F811
            SandboxClient,
            AsyncSandboxClient,
            SandboxInstance,
            AsyncSandboxInstance,
            JobResult,
        )
        # Cache on the module so subsequent accesses skip __getattr__
        import openforgerl as _mod
        for _n in _lazy:
            setattr(_mod, _n, locals()[_n])
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "JobData",
    "SandboxClient",
    "AsyncSandboxClient",
    "SandboxInstance",
    "AsyncSandboxInstance",
    "JobResult",
]
