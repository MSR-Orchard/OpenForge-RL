"""Shared Pydantic types used by both the orchestrator API and the client."""

from typing import Optional
from pydantic import BaseModel


class JobData(BaseModel):
    """Shared job response fields used by both server and client."""
    job_id: str
    sandbox_id: str
    command: str
    status: str
    data: str = ""  # base64-encoded pickle, use deserialize(base64.b64decode(data)) to restore
    stdout: str = ""
    stderr: str = ""
    exit_code: Optional[int] = None
    created_at: float
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error: Optional[str] = None
