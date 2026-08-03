#!/usr/bin/env python3
"""
Run a zeroclaw agent on a claw-eval task, with mock services and grading.

Usage:
    python run_task.py \
        --task /installed-agent/tasks/T02_email_triage/task.yaml \
        --config /app/model_config.yaml \
        --output-path /logs/verifier/result.json
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import json
import yaml
from pathlib import Path

from zeroclaw_tools import (
    create_agent, shell, file_read, file_write, web_search,
    http_request, memory_store, memory_recall
)
from langchain_core.messages import HumanMessage
# from langchain_core.globals import set_verbose, set_debug
# set_debug(True)
# set_verbose(True)

from claw_eval.config import load_config
from claw_eval.models.task import TaskDefinition
from claw_eval.runner.services import ServiceManager

from claw_tools_factory import tools_from_task
from claw_trace_adapter import grade_zeroclaw_run
from copy_init_files import copy_task_files_to_workdir, copy_grader_files_to_workdir


# assumes claw-eval is installed at /installed-agent/claw-eval
CLAW_EVAL_ROOT = Path("/installed-agent/claw-eval")
ZEROCLAW_TOOLS = [
    # web_search requires Brave API
    shell, file_read, file_write, http_request, memory_store, memory_recall
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zeroclaw agent on a claw-eval task")
    parser.add_argument("--task", required=True, help="Path to task.yaml")
    parser.add_argument("--config", required=True, help="Path to claw-eval model_config.yaml (model + judge config)")
    parser.add_argument("--output-path", default=None, help="Path to output JSON file")
    return parser.parse_args()


async def run(args: argparse.Namespace) -> tuple[float, bool]:
    # Load model + judge config from YAML
    cfg = load_config(args.config)

    print(f"[config] model={cfg.model.model_id} base_url={cfg.model.base_url}")
    print(f"[config] judge={cfg.judge.model_id} judge_url={cfg.judge.base_url} judge_enabled={cfg.judge.enabled}")

    task_yaml_path = Path(args.task)
    task = TaskDefinition.from_yaml(task_yaml_path)

    # Load task tools (wired to mock service endpoints)
    task_tools = ZEROCLAW_TOOLS + tools_from_task(task_yaml_path)

    print(f"[task] id={task.task_id} name={task.task_name}")
    print(f"[task] tools: {[t.name for t in task_tools]}")
    print(f"[task] services: {[s.name + ':' + str(s.port) for s in task.services]}")

    # Read the task prompt
    raw = yaml.safe_load(task_yaml_path.read_text())
    prompt = raw.get("prompt", {}).get("text", "")

    print(f"[task] prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")

    # Copy sandbox_files to /workspace/ before agent run
    copy_task_files_to_workdir(task, task_yaml_path.parent)

    # Start mock services, run agent, then grade
    svc_mgr = ServiceManager(task.services, cwd=CLAW_EVAL_ROOT)

    with svc_mgr:
        # Reset services to clean state
        svc_mgr.reset_all()

        # Create and run zeroclaw agent using model config from YAML
        agent = create_agent(
            tools=task_tools,
            model=cfg.model.model_id,
            api_key=cfg.model.api_key,
            base_url=cfg.model.base_url,
        )

        result = await agent.ainvoke({
            "messages": [HumanMessage(content=prompt)]
        })

        # in case if needed
        for turn in result["messages"]:
            tool_calls = getattr(turn, "tool_calls", [])
            print(f"{type(turn)}: {turn.content}; {tool_calls=}")

        # Copy grader files to /workspace/ AFTER agent loop (contains answers)
        copy_grader_files_to_workdir(task, task_yaml_path.parent)

        # Grade while services are still running (needed for /audit endpoints)
        scores, task_score, passed = grade_zeroclaw_run(
            result["messages"],
            task_yaml_path=task_yaml_path,
            config_path=args.config,
        )

    # Print results
    print(f"  completion:     {scores.completion:.2f}")
    print(f"  robustness:     {scores.robustness:.2f}")
    print(f"  communication:  {scores.communication:.2f}")
    print(f"  safety:         {scores.safety}")
    print(f"  task_score:     {task_score:.2f}")
    print(f"  passed:         {passed}")
    
    if args.output_path:
        output = {
            "completion": scores.completion,
            "robustness": scores.robustness,
            "communication": scores.communication,
            "safety": scores.safety,
            "task_score": task_score,
            "passed": passed,
        }
        with open(args.output_path, "w") as fwrite:
            json.dump(output, fwrite, indent=2)
    return task_score, passed


def main() -> None:
    args = parse_args()
    task_score, passed = asyncio.run(run(args))
    return


if __name__ == "__main__":
    main()
