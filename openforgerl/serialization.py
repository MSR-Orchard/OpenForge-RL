import base64
import json
import numpy as np
import pickle
from typing import Any


def serialize(data: Any) -> bytes:
    """Serialize any Python object to bytes. Use Content-Type: application/octet-stream for HTTP."""
    return pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)


def deserialize(data: bytes) -> Any:
    """Deserialize bytes back to Python object."""
    return pickle.loads(data)


def serialize_b64(data: Any) -> str:
    """Serialize to base64 string (safe for JSON/HTTP transport)."""
    return base64.b64encode(serialize(data)).decode("utf-8")


def deserialize_b64(data: str) -> Any:
    """Deserialize from base64 string."""
    return deserialize(base64.b64decode(data)) if data else {}


def deserialize_json(body: bytes) -> Any:
    """
    Deserialize an HTTP request/response body into Python data.
    """
    return json.loads(body.decode("utf-8"))