"""Copy task fixture files into /workspace/ to match claw-eval's sandbox convention.

claw-eval's SandboxRunner.inject_files() places each file listed in
task.sandbox_files at /workspace/<relative_path> inside the container.
When we run inside an AKS sandbox (no Docker-in-Docker), we need to
replicate this by copying from the untarred task directory.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from claw_eval.models.task import TaskDefinition

WORKSPACE_ROOT = Path("/workspace")


def copy_task_files_to_workdir(
    task: TaskDefinition,
    task_dir: str | Path | None = None,
) -> int:
    """Copy sandbox_files from the task directory into /workspace/.

    Args:
        task: Loaded TaskDefinition (from task.yaml).
        task_dir: Directory containing the task files. If None, derived
            from task.task_file.

    Returns:
        Number of files successfully copied.
    """
    file_list: list[str] = list(task.sandbox_files) if task.sandbox_files else []
    if not file_list:
        file_list = list(getattr(task.environment, "fixtures", []))
    if not file_list:
        return 0

    root = _resolve_root(task, task_dir)
    return _copy_files(file_list, root, label="sandbox_files")


def copy_grader_files_to_workdir(
    task: TaskDefinition,
    task_dir: str | Path | None = None,
) -> int:
    """Copy sandbox_grader_files into /workspace/ (call AFTER the agent loop).

    These files (e.g. verify scripts with answers) must not be visible
    to the agent during its run.

    Args:
        task: Loaded TaskDefinition (from task.yaml).
        task_dir: Directory containing the task files.

    Returns:
        Number of files successfully copied.
    """
    file_list: list[str] = list(task.sandbox_grader_files) if getattr(task, "sandbox_grader_files", None) else []
    if not file_list:
        return 0

    root = _resolve_root(task, task_dir)
    return _copy_files(file_list, root, label="grader_files")


def _resolve_root(task: TaskDefinition, task_dir: str | Path | None) -> Path:
    if task_dir:
        return Path(task_dir)
    if getattr(task, "task_file", None):
        return Path(task.task_file).parent
    return Path.cwd()


def _copy_files(file_list: list[str], root: Path, *, label: str = "files") -> int:
    copied = 0
    for rel_path in file_list:
        src = root / rel_path
        if not src.exists():
            print(f"[copy_init_files] {label}: skipping {rel_path} (not found at {src})")
            continue

        dst = WORKSPACE_ROOT / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)

        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        copied += 1

    if copied:
        print(f"[copy_init_files] {label}: {copied}/{len(file_list)} files -> {WORKSPACE_ROOT}")
    return copied
