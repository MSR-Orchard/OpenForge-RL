from pydantic import BaseModel
from typing import Any


class TextResponse(BaseModel):
    text: str
    metadata: dict[str, Any] = {} # additional info about the action