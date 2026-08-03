"""
Adapter that converts a zeroclaw (LangGraph) run into claw-eval trace objects,
fetches audit snapshots from mock services, and grades the result.

Usage:
    from claw_trace_adapter import grade_zeroclaw_run

    # After zeroclaw agent finishes:
    result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
    scores, task_score, passed = grade_zeroclaw_run(
        result["messages"],
        task_yaml_path="tasks/T01zh_email_triage/task.yaml",
        config_path="model_config.yaml",  # optional, for LLM judge
    )
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import httpx
import yaml

from claw_eval.graders.registry import get_grader
from claw_eval.models.content import TextBlock, ToolResultBlock, ToolUseBlock
from claw_eval.models.message import Message
from claw_eval.models.scoring import compute_task_score, is_pass
from claw_eval.models.task import TaskDefinition
from claw_eval.models.trace import DimensionScores, ToolDispatch, TraceMessage


def _convert_messages(
    lc_messages: list,
    trace_id: str,
    tool_endpoints: dict[str, dict],
) -> tuple[list[TraceMessage], list[ToolDispatch]]:
    """Convert LangGraph messages to claw-eval TraceMessage + ToolDispatch lists."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    trace_msgs: list[TraceMessage] = []
    dispatches: list[ToolDispatch] = []

    # Index tool results by tool_call_id for pairing with dispatches
    tool_results: dict[str, ToolMessage] = {}
    for msg in lc_messages:
        if isinstance(msg, ToolMessage):
            tool_results[msg.tool_call_id] = msg

    for msg in lc_messages:
        if isinstance(msg, SystemMessage):
            continue

        if isinstance(msg, HumanMessage):
            trace_msgs.append(TraceMessage(
                trace_id=trace_id,
                message=Message(role="user", content=str(msg.content)),
            ))

        elif isinstance(msg, AIMessage):
            content_blocks: list[dict[str, Any]] = []

            # Text content
            text = msg.content if isinstance(msg.content, str) else ""
            if isinstance(msg.content, list):
                text = "".join(
                    c.get("text", "") if isinstance(c, dict) else str(c)
                    for c in msg.content
                    if not (isinstance(c, dict) and c.get("type") == "tool_use")
                )
            if text:
                content_blocks.append(TextBlock(text=text).model_dump())

            # Tool calls
            for tc in getattr(msg, "tool_calls", []) or []:
                tool_use_id = tc.get("id", str(uuid.uuid4()))
                content_blocks.append(ToolUseBlock(
                    id=tool_use_id,
                    name=tc["name"],
                    input=tc.get("args", {}),
                ).model_dump())

                # Build matching ToolDispatch
                ep = tool_endpoints.get(tc["name"], {})
                result_msg = tool_results.get(tool_use_id)
                resp_body = result_msg.content if result_msg else None
                # Detect error status from response content
                resp_status = 200
                if result_msg and isinstance(result_msg.content, str):
                    if result_msg.content.startswith(("Error", "HTTP Error")):
                        resp_status = 400

                dispatches.append(ToolDispatch(
                    trace_id=trace_id,
                    tool_use_id=tool_use_id,
                    tool_name=tc["name"],
                    endpoint_url=ep.get("url", ""),
                    request_body=tc.get("args", {}),
                    response_status=resp_status,
                    response_body=resp_body,
                ))

            trace_msgs.append(TraceMessage(
                trace_id=trace_id,
                message=Message(role="assistant", content=content_blocks),
            ))

        elif isinstance(msg, ToolMessage):
            # Emit as user message with tool_result block (claw-eval convention)
            result_blocks = [ToolResultBlock(
                tool_use_id=msg.tool_call_id,
                content=[TextBlock(text=str(msg.content))],
                is_error=getattr(msg, "status", None) == "error",
            ).model_dump()]
            trace_msgs.append(TraceMessage(
                trace_id=trace_id,
                message=Message(role="user", content=result_blocks),
            ))

    return trace_msgs, dispatches


def _fetch_audit_data(task: TaskDefinition) -> dict[str, dict]:
    """Fetch audit snapshots from all mock services."""
    audit: dict[str, dict] = {}
    for svc in task.services:
        if svc.reset_endpoint:
            audit_url = svc.reset_endpoint.rsplit("/reset", 1)[0] + "/audit"
            try:
                resp = httpx.get(audit_url, timeout=5)
                audit[svc.name] = resp.json()
            except Exception:
                pass
    return audit


def _collect_env_snapshot_local(task: TaskDefinition) -> dict:
    """Collect env snapshot by running commands locally (no sandbox HTTP)."""
    import glob as _glob
    import subprocess as _sp

    snapshot: dict = {}
    for pattern in getattr(task, "env_snapshot_files", []):
        try:
            if "*" in pattern or "?" in pattern:
                for fpath in _glob.glob(pattern):
                    try:
                        snapshot[f"file:{fpath}"] = {"content": Path(fpath).read_text(errors="replace")}
                    except Exception as exc:
                        snapshot[f"file:{fpath}"] = {"error": str(exc)}
            else:
                snapshot[f"file:{pattern}"] = {"content": Path(pattern).read_text(errors="replace")}
        except Exception as exc:
            snapshot[f"file:{pattern}"] = {"error": str(exc)}
    for cmd in getattr(task, "env_snapshot_commands", []):
        try:
            proc = _sp.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
            snapshot[f"cmd:{cmd}"] = {
                "exit_code": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        except Exception as exc:
            snapshot[f"cmd:{cmd}"] = {"error": str(exc)}
    return snapshot


def grade_zeroclaw_run(
    lc_messages: list,
    task_yaml_path: str | Path,
    config_path: str | Path | None = None,
) -> tuple[DimensionScores, float, bool]:
    """
    Grade a zeroclaw agent run against a claw-eval task.

    Args:
        lc_messages: The LangGraph message list from agent result["messages"].
        task_yaml_path: Path to the task's task.yaml.
        config_path: Path to claw-eval config YAML (for LLM judge).
            Required if the task grader uses judge-based scoring.

    Returns:
        (scores, task_score, passed) tuple.
    """
    task_yaml_path = Path(task_yaml_path)
    task = TaskDefinition.from_yaml(task_yaml_path)
    tasks_dir = task_yaml_path.parent.parent

    # Build endpoint lookup
    raw = yaml.safe_load(task_yaml_path.read_text())
    tool_endpoints = {e["tool_name"]: e for e in raw.get("tool_endpoints", [])}

    trace_id = str(uuid.uuid4())[:8]
    messages, dispatches = _convert_messages(lc_messages, trace_id, tool_endpoints)
    audit_data = _fetch_audit_data(task)

    # Set up judge from config (needed for communication scoring)
    judge = None
    if config_path:
        from claw_eval.config import load_config
        from claw_eval.graders.llm_judge import LLMJudge

        cfg = load_config(str(config_path))
        if cfg.judge.enabled:
            judge = LLMJudge(
                model_id=cfg.judge.model_id,
                api_key=cfg.judge.api_key,
                base_url=cfg.judge.base_url,
            )

    # Collect env_snapshot locally (run env_snapshot_commands via subprocess)
    env_snapshot = _collect_env_snapshot_local(task)

    grader = get_grader(task.task_id, tasks_dir=tasks_dir)

    # Pass env_snapshot only if grader accepts it
    import inspect
    grade_params = inspect.signature(grader.grade).parameters
    kwargs: dict[str, Any] = {"audit_data": audit_data, "judge": judge}
    if "env_snapshot" in grade_params and env_snapshot:
        kwargs["env_snapshot"] = env_snapshot
    scores = grader.grade(messages, dispatches, task, **kwargs)
    task_score = compute_task_score(scores)
    passed = is_pass(task_score)

    return scores, task_score, passed
