"""
Factory that converts claw-eval task YAML tools into LangChain StructuredTools
for use with zeroclaw agents.

Usage:
    from claw_tools_factory import tools_from_task
    tools = tools_from_task("tasks/T01zh_email_triage/task.yaml")
    agent = create_agent(tools=ALL_TOOLS + tools, ...)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import httpx
import yaml
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model


# JSON Schema type -> Python type
_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _build_args_model(tool_name: str, input_schema: dict) -> type[BaseModel]:
    """Build a Pydantic model from a JSON Schema input_schema."""
    props = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
    fields: dict[str, Any] = {}

    for name, spec in props.items():
        py_type = _TYPE_MAP.get(spec.get("type", "string"), str)
        description = spec.get("description", "")
        default = spec.get("default")

        if name in required and default is None:
            fields[name] = (py_type, Field(description=description))
        else:
            fields[name] = (
                Optional[py_type],
                Field(default=default, description=description),
            )

    return create_model(f"{tool_name}_Args", **fields)


def _make_caller(url: str, method: str):
    """Create a function that calls the claw-eval mock service endpoint."""

    def call_endpoint(**kwargs) -> str:
        resp = httpx.request(method, url, json=kwargs, timeout=30)
        return resp.text

    return call_endpoint


def tools_from_task(task_yaml_path: str | Path) -> list[StructuredTool]:
    """
    Load a claw-eval task YAML and return LangChain tools wired to its endpoints.

    Args:
        task_yaml_path: Path to the task's task.yaml file.

    Returns:
        List of StructuredTool instances ready for create_agent(tools=...).
    """
    task_yaml_path = Path(task_yaml_path)
    task = yaml.safe_load(task_yaml_path.read_text())

    endpoints = {e["tool_name"]: e for e in task.get("tool_endpoints", [])}
    tools: list[StructuredTool] = []

    for spec in task.get("tools", []):
        name = spec["name"]
        ep = endpoints.get(name)
        if not ep:
            continue

        input_schema = spec.get("input_schema", {})
        args_model = _build_args_model(name, input_schema)
        fn = _make_caller(ep["url"], ep.get("method", "POST"))

        tools.append(
            StructuredTool.from_function(
                func=fn,
                name=name,
                description=spec.get("description", ""),
                args_schema=args_model,
            )
        )

    return tools
