#!/usr/bin/env python3
"""
Run a zeroclaw agent on a task (no claw-eval dependency).

Mock services (if any) must already be running in the container
(e.g. via start_services.sh). This script only reads task.yaml for
the prompt and tool definitions, then runs the agent.

Usage:
    python run_task.py \
        --task /app/tasks/T206_meeting_coordinator/task.yaml \
        --config /app/model_config.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import yaml
from pathlib import Path

from zeroclaw_tools import (
    create_agent, shell, file_read, file_write, web_search,
    http_request, memory_store, memory_recall
)
from langchain_core.messages import HumanMessage

from claw_tools_factory import tools_from_task


ZEROCLAW_TOOLS = [
    # web_search requires Brave API
    shell, file_read, file_write, http_request, memory_store, memory_recall
]


def _load_model_config(config_path: str) -> dict:
    """Load model config from YAML (plain dict, no claw_eval dependency)."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    return {
        "model_id": raw.get("model", {}).get("model_id", ""),
        "api_key": raw.get("model", {}).get("api_key", os.environ.get("OPENAI_API_KEY", "")),
        "base_url": raw.get("model", {}).get("base_url", None),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zeroclaw agent on a task")
    parser.add_argument("--task", required=True, help="Path to task.yaml")
    parser.add_argument("--config", required=True, help="Path to model_config.yaml")
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    # Load model config
    model_cfg = _load_model_config(args.config)
    print(f"[config] model={model_cfg['model_id']} base_url={model_cfg['base_url']}")

    # Load task definition (plain YAML)
    task_yaml_path = Path(args.task)
    raw = yaml.safe_load(task_yaml_path.read_text())

    task_id = raw.get("task_id", task_yaml_path.parent.name)
    task_name = raw.get("task_name", task_id)

    # Extract prompt — supports both flat string and nested {text: ...}
    prompt_field = raw.get("prompt", "")
    if isinstance(prompt_field, dict):
        prompt = prompt_field.get("text", "")
    else:
        prompt = str(prompt_field)

    # Load task-specific tools (wired to mock service endpoints)
    task_tools = ZEROCLAW_TOOLS + tools_from_task(task_yaml_path)

    print(f"[task] id={task_id} name={task_name}")
    print(f"[task] tools: {[t.name for t in task_tools]}")
    print(f"[task] prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")

    # Create and run agent (services already running in container)
    agent = create_agent(
        tools=task_tools,
        model=model_cfg["model_id"],
        api_key=model_cfg["api_key"],
        base_url=model_cfg["base_url"],
    )

    result = await agent.ainvoke({
        "messages": [HumanMessage(content=prompt)]
    })

    for turn in result["messages"]:
        tool_calls = getattr(turn, "tool_calls", [])
        print(f"{type(turn).__name__}: {str(turn.content)[:500]}; {tool_calls=}")

    print("DONE")
    return


def main() -> None:
    args = parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
