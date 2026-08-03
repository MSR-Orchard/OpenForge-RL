"""Env server for Online-Mind2Web tasks running on the molmoweb harness."""

from __future__ import annotations

import logging
import os
from enum import Enum
from typing import Any, TypedDict

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from openforgerl.rollout_types import TextResponse
from openforgerl.serialization import serialize

from env import (
    OnlineMind2WebMolmoEnv,
    OnlineMind2WebMolmoEnvConfig,
    OnlineMind2WebMolmoResetConfig,
    OnlineMind2WebMolmoSession,
    SessionInfo,
)


logging.basicConfig(
    filename="server.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI()


class EnvErrorCodes(str, Enum):
    SESSION_NOT_FOUND = "SESSION_NOT_FOUND"


class ServerStatusResponse(BaseModel):
    status: str = "idle"
    alive_sessions: int
    env_states: dict[str, str] = {}


class MakeResponse(TypedDict):
    session: dict[str, Any]


class ResetResponse(TypedDict):
    session: dict[str, Any]
    observation: Any
    info: dict[str, Any]


class StepResponse(TypedDict):
    session: dict[str, Any]
    observation: Any
    reward: float
    done: bool
    info: dict[str, Any]


class CloseResponse(TypedDict):
    session: dict[str, Any]


ENV_COUNTER = 0
ENV_INSTANCES: dict[str, OnlineMind2WebMolmoSession] = {}


@app.get("/health")
async def health():
    return {"status": "ok", "pid": os.getpid()}


@app.get("/server_status", response_model=ServerStatusResponse)
async def server_status() -> ServerStatusResponse:
    return ServerStatusResponse(
        status="running",
        alive_sessions=len(ENV_INSTANCES),
        env_states={sid: wrapped.env.state for sid, wrapped in ENV_INSTANCES.items()},
    )


@app.post("/make")
async def make(env_config: OnlineMind2WebMolmoEnvConfig):
    global ENV_COUNTER
    logger.info("POST /make body=%s", env_config.model_dump())
    try:
        env = OnlineMind2WebMolmoEnv(env_config)
    except Exception as exc:
        logger.exception("Failed to create OnlineMind2WebMolmoEnv")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    session_id = str(ENV_COUNTER)
    ENV_COUNTER += 1

    wrapped = OnlineMind2WebMolmoSession.create(env, session_id)
    await env.make(session_id=session_id)
    ENV_INSTANCES[session_id] = wrapped

    response: MakeResponse = {"session": wrapped.session_info.model_dump()}
    return Response(content=serialize(response), media_type="application/octet-stream")


@app.post("/reset")
async def reset(session_info: SessionInfo, reset_config: OnlineMind2WebMolmoResetConfig):
    wrapped = ENV_INSTANCES.get(session_info.session_id)
    if not wrapped:
        raise HTTPException(status_code=404, detail=EnvErrorCodes.SESSION_NOT_FOUND.value)

    try:
        observation, info = await wrapped.env.reset(reset_config)
    except Exception as exc:
        logger.exception("Failed to reset env for session=%s", session_info.session_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    wrapped.touch()
    response: ResetResponse = {
        "session": wrapped.session_info.model_dump(),
        "observation": observation,
        "info": info,
    }
    return Response(content=serialize(response), media_type="application/octet-stream")


@app.post("/step")
async def step(action: TextResponse, session_info: SessionInfo):
    wrapped = ENV_INSTANCES.get(session_info.session_id)
    if not wrapped:
        raise HTTPException(status_code=404, detail=EnvErrorCodes.SESSION_NOT_FOUND.value)

    try:
        observation, reward, done, info = await wrapped.env.step(action)
    except Exception as exc:
        logger.exception("Failed to step env for session=%s", session_info.session_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    wrapped.touch()
    response: StepResponse = {
        "session": wrapped.session_info.model_dump(),
        "observation": observation,
        "reward": reward,
        "done": done,
        "info": info,
    }
    return Response(content=serialize(response), media_type="application/octet-stream")


@app.post("/close")
async def close(session_info: SessionInfo):
    wrapped = ENV_INSTANCES.get(session_info.session_id)
    if not wrapped:
        raise HTTPException(status_code=404, detail=EnvErrorCodes.SESSION_NOT_FOUND.value)

    try:
        await wrapped.env.close()
    except Exception as exc:
        logger.exception("Failed to close env for session=%s", session_info.session_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    del ENV_INSTANCES[session_info.session_id]
    response: CloseResponse = {"session": wrapped.session_info.model_dump()}
    return Response(content=serialize(response), media_type="application/octet-stream")


@app.on_event("shutdown")
async def _on_shutdown() -> None:
    """On graceful server shutdown (e.g. SIGTERM during pod termination), stop
    any browser-use Cloud sessions that were never closed so they don't keep
    billing. Best-effort: close each live env, then sweep the leak-guard
    registry as a backstop."""
    for session_id, wrapped in list(ENV_INSTANCES.items()):
        try:
            await wrapped.env.close()
        except Exception:
            logger.exception("shutdown: failed to close env session=%s", session_id)
        ENV_INSTANCES.pop(session_id, None)
    try:
        from utils.envs.browser_env import stop_all_browseruse_sessions

        n = stop_all_browseruse_sessions()
        if n:
            logger.info("shutdown: leak-guard stopped %d browseruse session(s)", n)
    except Exception:
        logger.exception("shutdown: browseruse leak-guard sweep failed")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9999)
