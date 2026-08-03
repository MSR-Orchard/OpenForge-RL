"""
Env variables available
- OPFORGE_VLLM_PROXY_CHATCPL_TIMEOUT
- OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL
- OPFORGE_VLLM_PROXY_PUBLIC_IP
- OPFORGE_VLLM_PROXY_PUBLIC_PORT
"""
import os
import sys
import asyncio
import copy
import hashlib
import json
import logging
import multiprocessing
import random
import socket
import tempfile
import time

import httpx
import uvicorn
from contextlib import asynccontextmanager, contextmanager
from typing import Optional
from pydantic import BaseModel
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response, StreamingResponse
from openforgerl.llm_utils import trim_messages


logger = logging.getLogger(__name__)


@contextmanager
def log_slow_sync(label: str, warn_threshold: float = 0.5, extra: str = ""):
    """Context manager that logs a warning if the enclosed block runs longer than warn_threshold seconds.
    Useful for catching synchronous operations that block the asyncio event loop.

    Usage:
        with log_slow_sync("response.json()", warn_threshold=0.5, extra=f"model={model_id}"):
            data = response.json()
    """
    t0 = time.monotonic()
    yield
    elapsed = time.monotonic() - t0
    if elapsed > warn_threshold:
        suffix = f" | {extra}" if extra else ""
        logger.warning(f"[sync_block] {label} took {elapsed:.2f}s{suffix}")


def is_port_available(port):
    """Return whether a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", port))
            s.listen(1)
            return True
        except OSError:
            return False
        except OverflowError:
            return False


def find_available_port(base_port: int):
    port = base_port + random.randint(100, 1000)
    while True:
        if is_port_available(port):
            return port
        if port < 60000:
            port += 42
        else:
            port -= 43


class ProxiedLLMConfig(BaseModel):
    model_id: str
    base_url: str
    api_key: str


def get_public_ip_port_if_set():
    public_server_ip = os.getenv('OPFORGE_VLLM_PROXY_PUBLIC_IP', None)
    public_server_port = os.getenv('OPFORGE_VLLM_PROXY_PUBLIC_PORT', None)
    if public_server_ip is None or public_server_port is None:
        print(f"[[WARNING]] Public IP and port not configured for proxy server. Most of the time you want to set this.")
    return public_server_ip, public_server_port


def encode_model_id(model_id: str) -> str:
    return hashlib.sha256(model_id.encode()).hexdigest()[:16]


def env_flag_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


class vLLMEngineProxyServer:
    """launches once at the beginning of the training/inference script
    """
    def __init__(self, ip_addr: str, port: int):
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            await self._start_background_tasks()
            yield

        self.app = FastAPI(lifespan=lifespan)
        self.base_urls = []

        self.proxy_server_url = f"http://{ip_addr}:{port}"
        loopback_host = "127.0.0.1" if ip_addr in {"0.0.0.0", "::"} else ip_addr
        self._responses_chatcmpl_base_url = f"http://{loopback_host}:{port}"
        # the goal of this server is to ALLOW LLM CALLS FROM AZURE PODS/ENVS to gather data
        # hence the self.proxy_server_url here needs to be accessible to public
        # by default proxy server ip is usually 0.0.0.0
        # so in case this node is NOT publicly accessible, we need to override it
        # with the public ip and port (e.g., via port forwarding or public load balancer)
        public_ip, public_port = get_public_ip_port_if_set()
        if public_ip is not None and public_port is not None:
            self.proxy_server_url = f"http://{public_ip}:{public_port}"
            print(f"Using public proxy server url {self.proxy_server_url} instead of {ip_addr}:{port}")

        self._model_id_mappings = {}
        self._model_id_io_pairs = {}
        self._active_tasks: dict[str, set[asyncio.Task]] = {}
        self._counter = 0

        self.setup_routes()
        return
    
    async def set_base_urls(self, request: Request):
        """set the base urls. Note that this is ONLY used by the proxy class
        """
        req_json = await request.json()
        self.base_urls = req_json['base_urls']
        return {"message": "Base urls set successfully"}

    
    async def add_session(self, request: Request):
        """register a new session and return the proxied model id to be used in the rollout
        """
        req_json = await request.json()
        session_id = req_json['session_id']
        proxied_model_id = req_json['proxied_model_id']
        original_model_id = req_json['original_model_id']
        base_url = req_json['base_url']
        api_key = req_json['api_key']
        max_input_tokens = req_json['max_input_tokens']
        max_tokens = req_json['max_tokens']
        temperature = req_json['temperature']

        self._model_id_mappings[proxied_model_id] = {
            "model_id": original_model_id,
            "base_url": base_url,
            "api_key": api_key,
            "max_input_tokens": max_input_tokens,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        self._model_id_io_pairs[proxied_model_id] = []
        self._active_tasks[proxied_model_id] = set()
        logger.info((
            f"Session {session_id} started. "
            f"Proxied server url: {self.proxy_server_url}/v1, "
            f"Proxied model id: {proxied_model_id}, "
            f"Original model id: {original_model_id} "
            f"full config: {self._model_id_mappings[proxied_model_id]}"
        ))
        proxied_config = ProxiedLLMConfig(
            model_id=proxied_model_id,
            base_url=f"{self.proxy_server_url}/v1",
            api_key=api_key,
        )
        return proxied_config.model_dump()
    
    async def finish_session(self, request: Request):
        """finish the session and return the recorded io_pairs for this session
        """
        t0 = time.monotonic()
        req_json = await request.json()
        proxied_model_id = req_json['proxied_model_id']
        io_pairs = self._model_id_io_pairs.get(proxied_model_id, [])
        io_pairs = self._dedupe_responses_bridge_io_pairs(io_pairs)
        # clean up the mappings and io_pairs
        if proxied_model_id in self._model_id_mappings:
            del self._model_id_mappings[proxied_model_id]
        if proxied_model_id in self._model_id_io_pairs:
            del self._model_id_io_pairs[proxied_model_id]
        self._active_tasks.pop(proxied_model_id, None)
        logger.info(
            f"[finish_session] {proxied_model_id}: {len(io_pairs)} io_pairs, "
            f"scheduled after {t0 - getattr(self, '_last_finish_t0', t0):.2f}s gap"
        )
        self._last_finish_t0 = t0
        # Offload JSON serialization to thread to avoid blocking the event loop for large io_pairs
        with log_slow_sync(
            label="json.dumps(io_pairs)",
            extra=f"session={proxied_model_id}, n={len(io_pairs)}"
        ):
            body = await asyncio.to_thread(json.dumps, {"io_pairs": io_pairs})
        logger.info(
            f"[finish_session] {proxied_model_id}: response size {len(body)/1e6:.1f} MB, "
            f"total {time.monotonic()-t0:.2f}s"
        )
        return Response(content=body, media_type="application/json")
    
    async def abort_session(self, request: Request):
        """Abort a session: cancel in-flight vLLM requests and clean up."""
        req_json = await request.json()
        proxied_model_id = req_json['proxied_model_id']
        n_dropped = len(self._model_id_io_pairs.get(proxied_model_id, []))
        # Cancel in-flight request tasks so vLLM detects disconnection and frees KV cache
        tasks = self._active_tasks.pop(proxied_model_id, set())
        print(f"[DEBUG] Aborting session {proxied_model_id}: cancelling {len(tasks)} in-flight tasks.")
        for task in tasks:
            # note that even if request is cancelled, the ENGINE COULD STILL BE RUNNING
            # it is best to also call engine-side abort_all_requests to ensure the engine stops processing and frees up resources
            task.cancel()
        if proxied_model_id in self._model_id_mappings:
            del self._model_id_mappings[proxied_model_id]
        if proxied_model_id in self._model_id_io_pairs:
            del self._model_id_io_pairs[proxied_model_id]
        logger.info(f"Session {proxied_model_id} aborted, cancelled {len(tasks)} in-flight requests, dropped {n_dropped} io pairs")
        return {"message": f"Session aborted, cancelled {len(tasks)} requests, dropped {n_dropped} io pairs"}

    async def get_status(self, request: Request):
        """Return active sessions and in-flight request counts."""
        status = {}
        for model_id, tasks in self._active_tasks.items():
            status[model_id] = {
                "in_flight_requests": len(tasks),
                "recorded_io_pairs": len(self._model_id_io_pairs.get(model_id, [])),
            }
        return {"active_sessions": status, "total_sessions": len(self._active_tasks)}

    def _prepare_chat_request(self, req_json):
        """Shared request preparation for both streaming and non-streaming paths.
        Returns (model_id, prepared_req_json, headers) or raises ValueError.
        """
        model_id = req_json['model']
        if model_id not in self._model_id_mappings or model_id not in self._active_tasks:
            raise ValueError(f"model_id {model_id} not found in proxy mappings")

        mapping = self._model_id_mappings[model_id]
        req_json['model'] = mapping["model_id"]
        req_json['max_tokens'] = mapping["max_tokens"]
        if 'max_completion_tokens' in req_json:
            req_json['max_completion_tokens'] = mapping["max_tokens"]
            req_json.pop('max_tokens', None)
        req_json['temperature'] = mapping["temperature"]

        headers = {
            "Content-Type": "application/json",
            "authorization": f"Bearer {mapping['api_key']}"
        }

        max_input_tokens = mapping["max_input_tokens"]
        if 'max_input_tokens' in req_json:
            max_input_tokens = req_json['max_input_tokens']

        # Strip non-standard null fields from tool_calls (e.g. name, arguments,
        # parameters) that agents like ZeroCLAW carry over from the /v1/responses
        # API format. These cause vLLM's chat template to reject the request.
        _valid_tool_call_keys = {"id", "type", "function"}
        for msg in req_json.get('messages', []):
            if msg.get('tool_calls'):
                msg['tool_calls'] = [
                    {k: v for k, v in tc.items() if k in _valid_tool_call_keys}
                    for tc in msg['tool_calls']
                ]

        with log_slow_sync(
            label="trim_messages",
            extra=f"model={model_id}, n_messages={len(req_json.get('messages', []))}, max_input_tokens={max_input_tokens}"
        ):
            req_json['messages'] = trim_messages(
                req_json,
                max_input_tokens,
                include_system=True,
                include_first_turn=True
            )
        return model_id, mapping["base_url"], headers

    async def chat_completions(self, request: Request):
        """intercept the request from the rollout, forward it to the actual engine,
        record the io_pairs, and return the response.
        Supports both streaming and non-streaming modes.
        """
        req_json = await request.json()
        original_req_json = None
        if env_flag_enabled("OPFORGE_VLLM_PROXY_RECORD_ORIGINAL_REQUEST"):
            with log_slow_sync(
                label="copy.deepcopy(req_json)",
                extra=f"model={req_json.get('model','?')}, n_messages={len(req_json.get('messages', []))}"
            ):
                original_req_json = copy.deepcopy(req_json)
        is_streaming = req_json.get('stream', False)

        logger.info(
            f"Received chat/completions request for model {req_json['model']} (stream={is_streaming})"
        )

        # Save and strip stream fields before preparation
        stream_options = req_json.pop('stream_options', None)
        req_json.pop('stream', None)

        try:
            # _prepare_chat_request calls trim_messages which runs the tokenizer in a loop
            # and can block for 100s+ on large inputs — must run off the event loop
            with log_slow_sync(
                label="_prepare_chat_request",
                warn_threshold=1.0,
                extra=f"model={req_json.get('model','?')}, n_messages={len(req_json.get('messages', []))}"
            ):
                model_id, original_base_url, new_headers = await asyncio.to_thread(
                    self._prepare_chat_request, req_json
                )
        except ValueError as e:
            return {"error": str(e)}

        timeout = float(os.getenv("OPFORGE_VLLM_PROXY_CHATCPL_TIMEOUT", 300.0))

        if is_streaming:
            # Re-enable streaming for the upstream request
            req_json['stream'] = True
            # Always request usage in the final chunk so we can record it
            req_json['stream_options'] = {"include_usage": True}
            return await self._handle_streaming_chat(
                model_id, original_base_url, new_headers, req_json,
                original_req_json, stream_options, timeout
            )
        else:
            return await self._handle_non_streaming_chat(
                model_id, original_base_url, new_headers, req_json,
                original_req_json, timeout
            )

    async def _handle_non_streaming_chat(
        self, model_id, base_url, headers, req_json, original_req_json, timeout
    ):
        task = asyncio.current_task()
        if model_id in self._active_tasks:
            self._active_tasks[model_id].add(task)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    f"{base_url}/v1/chat/completions",
                    headers=headers,
                    json=req_json
                )
        except asyncio.CancelledError:
            logger.warning(f"Request cancelled for model {model_id} (session likely aborted)")
            return JSONResponse(
                status_code=499,
                content={"error": "Request cancelled", "model": model_id}
            )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError) as e:
            logger.warning(f"Upstream connection failed for model {model_id}: {e}")
            return JSONResponse(
                status_code=502,
                content={"error": f"Upstream connection failed: {type(e).__name__}", "model": model_id}
            )
        finally:
            if model_id in self._active_tasks:
                self._active_tasks[model_id].discard(task)

        if response.status_code != 200:
            # NOTE: avoid json.dumps(req_json) here — it blocks the event loop for large requests
            req_summary = f"n_messages={len(req_json.get('messages', []))}, model={req_json.get('model', '?')}"
            logger.error(f"Upstream returned {response.status_code} for model {model_id}. Request: {req_summary}")

        with log_slow_sync(
            label="response.json()",
            extra=f"model={model_id}, ~{len(response.content)/1e6:.1f} MB"
        ):
            resp_data = response.json()

        io_pair = {
            "request": req_json,
            "response": resp_data,
        }
        if original_req_json is not None:
            io_pair["_original_req_json"] = original_req_json
        # Session may have been aborted/finished while this request was in-flight
        if model_id in self._model_id_io_pairs:
            self._model_id_io_pairs[model_id].append(io_pair)
        return resp_data

    async def _handle_streaming_chat(
        self, model_id, base_url, headers, req_json,
        original_req_json, client_stream_options, timeout
    ):
        """Stream SSE chunks to the client while accumulating the full response."""
        # We'll collect chunks in a list shared with the generator via closure.
        collected_chunks = []
        # Track whether the client actually wanted stream_options / usage
        client_wants_usage = (
            client_stream_options is not None
            and client_stream_options.get("include_usage", False)
        )

        recorded_io_pair = False

        async def _record_streaming_io_pair():
            nonlocal recorded_io_pair
            if recorded_io_pair:
                return
            # Reconstruct the complete response and record io_pair. Run in thread
            # to avoid blocking the event loop (can be CPU-heavy with many chunks).
            with log_slow_sync(
                label="_reconstruct_from_chunks",
                extra=f"model={model_id}, {len(collected_chunks)} chunks"
            ):
                reconstructed = await asyncio.to_thread(self._reconstruct_from_chunks, collected_chunks)
            io_pair = {
                "request": req_json,
                "response": reconstructed,
                "_streaming": True,
            }
            if original_req_json is not None:
                io_pair["_original_req_json"] = original_req_json
            # Session may have been aborted/finished while streaming.
            if model_id in self._model_id_io_pairs:
                self._model_id_io_pairs[model_id].append(io_pair)
            recorded_io_pair = True
            logger.info(
                f"Streaming response recorded for model {model_id} "
                f"({len(collected_chunks)} chunks)"
            )

        async def _stream_generator():
            task = asyncio.current_task()
            if model_id in self._active_tasks:
                self._active_tasks[model_id].add(task)
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    async with client.stream(
                        "POST",
                        f"{base_url}/v1/chat/completions",
                        headers=headers,
                        json=req_json,
                    ) as upstream:
                        if upstream.status_code != 200:
                            # Non-2xx: read full error body, log it, and forward as-is
                            error_body = await upstream.aread()
                            logger.error(
                                f"Upstream returned {upstream.status_code} for model {model_id}. "
                                f"Response: {error_body.decode(errors='replace')}\n"
                                f"Request: {json.dumps(req_json, default=str)}"
                            )
                            # Yield the error as an SSE event so the client sees it
                            yield f"data: {error_body.decode(errors='replace')}\n\n"
                            yield f"data: [DONE]\n\n"
                            return
                        async for line in upstream.aiter_lines():
                            if not line.startswith("data: "):
                                # Forward keep-alive / empty lines as-is
                                if line.strip() == "":
                                    yield f"\n"
                                continue
                            data_str = line[len("data: "):]
                            if data_str.strip() == "[DONE]":
                                await _record_streaming_io_pair()
                                yield f"data: [DONE]\n\n"
                                break
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                yield f"{line}\n\n"
                                continue
                            collected_chunks.append(chunk)
                            # The proxy always requests include_usage from upstream
                            # so we can record it internally. But if the client didn't
                            # ask for it, we must:
                            # 1. Skip the final usage-only chunk (empty choices)
                            # 2. Strip the usage field from other chunks
                            if not client_wants_usage:
                                choices = chunk.get("choices", [])
                                if not choices and "usage" in chunk:
                                    # Final usage-only chunk — don't forward
                                    continue
                                if "usage" in chunk:
                                    fwd_chunk = {k: v for k, v in chunk.items() if k != "usage"}
                                else:
                                    fwd_chunk = chunk
                            else:
                                fwd_chunk = chunk
                            yield f"data: {json.dumps(fwd_chunk)}\n\n"
            except asyncio.CancelledError:
                logger.warning(f"Streaming request cancelled for model {model_id} (session likely aborted)")
                error_chunk = {"error": {"message": "Request cancelled", "type": "cancelled"}}
                yield f"data: {json.dumps(error_chunk)}\n\n"
                yield f"data: [DONE]\n\n"
            except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError) as e:
                logger.warning(f"Upstream connection failed during streaming for model {model_id}: {e}")
                error_chunk = {"error": {"message": f"Upstream connection failed: {type(e).__name__}", "type": "upstream_error"}}
                yield f"data: {json.dumps(error_chunk)}\n\n"
                yield f"data: [DONE]\n\n"
            finally:
                if model_id in self._active_tasks:
                    self._active_tasks[model_id].discard(task)
                await _record_streaming_io_pair()

        return StreamingResponse(
            _stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @staticmethod
    def _reconstruct_from_chunks(chunks):
        """Reconstruct a non-streaming-style response dict from SSE chunks.
        This makes streaming io_pairs look identical to non-streaming ones
        so downstream training code doesn't need special handling.

        Handles multiple choices (n>1) and preserves all top-level fields
        from the upstream response instead of hard-coding them.
        """
        if not chunks:
            return {"error": {"message": "No chunks received from upstream"}}

        # Per-choice accumulators keyed by choice index
        # Each entry: {"role": str, "content_parts": [], "tool_calls": {idx: {...}}, "finish_reason": str|None}
        choices_acc: dict[int, dict] = {}
        usage = None

        # Collect top-level fields from the first chunk as the base,
        # so we don't hard-code field names like id, model, created, system_fingerprint, etc.
        base = {k: v for k, v in chunks[0].items() if k not in ("choices", "usage", "object")}

        for chunk in chunks:
            if "usage" in chunk and chunk["usage"] is not None:
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                idx = choice.get("index", 0)
                if idx not in choices_acc:
                    choices_acc[idx] = {
                        "role": "assistant",
                        "content_parts": [],
                        "has_content": False,  # True if any delta had a "content" key
                        "reasoning_parts": [],
                        "has_reasoning": False,  # True if any delta had "reasoning_content"
                        "tool_calls": {},
                        "finish_reason": None,
                        # Preserve any extra choice-level fields (e.g. logprobs)
                        "extra": {},
                        # Preserve extra message/delta fields (e.g. refusal, annotations, audio, function_call)
                        "message_extra": {},
                    }
                acc = choices_acc[idx]

                if choice.get("finish_reason"):
                    acc["finish_reason"] = choice["finish_reason"]

                # Carry over non-standard choice fields (logprobs, etc.)
                for k, v in choice.items():
                    if k not in ("index", "delta", "finish_reason"):
                        acc["extra"][k] = v

                delta = choice.get("delta", {})
                if "role" in delta:
                    acc["role"] = delta["role"]
                if "content" in delta and delta["content"] is not None:
                    acc["has_content"] = True
                    acc["content_parts"].append(delta["content"])
                # vLLM may send reasoning as "reasoning_content" or "reasoning" in deltas;
                # non-streaming responses include both fields. Accumulate from either.
                for rkey in ("reasoning_content", "reasoning"):
                    if rkey in delta and delta[rkey] is not None:
                        acc["has_reasoning"] = True
                        acc["reasoning_parts"].append(delta[rkey])
                        break  # avoid double-counting if both present in same delta
                # Carry over any extra delta fields we don't explicitly accumulate
                # (e.g. refusal, annotations, audio, function_call).
                # Last non-None value wins, matching non-streaming behaviour.
                _handled_delta_keys = {"role", "content", "reasoning_content", "reasoning", "tool_calls"}
                for k, v in delta.items():
                    if k not in _handled_delta_keys:
                        acc["message_extra"][k] = v

                for tc in delta.get("tool_calls", []):
                    tc_idx = tc.get("index", 0)
                    if tc_idx not in acc["tool_calls"]:
                        acc["tool_calls"][tc_idx] = {
                            "id": tc.get("id", ""),
                            "type": tc.get("type", "function"),
                            "function": {"name": "", "arguments": ""},
                        }
                    tc_acc = acc["tool_calls"][tc_idx]
                    if tc.get("id"):
                        tc_acc["id"] = tc["id"]
                    if tc.get("type"):
                        tc_acc["type"] = tc["type"]
                    fn = tc.get("function", {})
                    if fn.get("name"):
                        tc_acc["function"]["name"] = fn["name"]
                    if "arguments" in fn:
                        tc_acc["function"]["arguments"] += fn["arguments"]

        # Build final choices list
        final_choices = []
        for idx in sorted(choices_acc):
            acc = choices_acc[idx]
            # If no delta ever carried a "content" key, the model produced no
            # text content → None (matches non-streaming behaviour).
            # Otherwise join whatever was streamed, even if it's empty string.
            if acc["has_content"]:
                joined_content = "".join(acc["content_parts"])
            else:
                joined_content = None
            if acc["has_reasoning"]:
                reasoning_content = "".join(acc["reasoning_parts"])
            else:
                reasoning_content = None
            message = {
                "role": acc["role"],
                "content": joined_content,
                "reasoning": reasoning_content,
                "reasoning_content": reasoning_content,
                **acc["message_extra"],
            }
            if acc["tool_calls"]:
                message["tool_calls"] = [
                    acc["tool_calls"][i] for i in sorted(acc["tool_calls"])
                ]
            choice_dict = {
                "index": idx,
                "message": message,
                "finish_reason": acc["finish_reason"],
                **acc["extra"],
            }
            final_choices.append(choice_dict)

        reconstructed = {
            **base,
            "object": "chat.completion",
            "choices": final_choices,
        }
        if usage is not None:
            reconstructed["usage"] = usage
        return reconstructed
    
    @staticmethod
    def _io_pair_chat_fingerprint(pair):
        request_payload = pair.get("request", {}) or {}
        response_payload = pair.get("response", {}) or {}
        choices = response_payload.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        core = {
            "messages": request_payload.get("messages", []),
            "assistant_content": message.get("content") or "",
            "assistant_tool_calls": message.get("tool_calls", []),
        }
        return json.dumps(core, sort_keys=True, default=str)

    @classmethod
    def _dedupe_responses_bridge_io_pairs(cls, io_pairs):
        normal_fingerprints = {
            cls._io_pair_chat_fingerprint(pair)
            for pair in io_pairs
            if not pair.get("_responses_bridge")
        }
        if not normal_fingerprints:
            return io_pairs

        deduped = []
        dropped = 0
        for pair in io_pairs:
            if (
                pair.get("_responses_bridge")
                and cls._io_pair_chat_fingerprint(pair) in normal_fingerprints
            ):
                dropped += 1
                continue
            deduped.append(pair)
        if dropped:
            logger.info(f"Dropped {dropped} duplicate responses-bridge fallback io_pair(s)")
        return deduped

    @staticmethod
    def _responses_content_to_chat_content(content):
        if content is None or isinstance(content, str):
            return content or ""
        if not isinstance(content, list):
            return str(content)

        chat_parts = []
        text_parts = []
        for part in content:
            if not isinstance(part, dict):
                text_parts.append(str(part))
                continue
            part_type = part.get("type")
            if part_type in {"input_text", "output_text", "text"}:
                text_parts.append(part.get("text") or "")
            elif part_type in {"input_image", "image_url"}:
                image_url = part.get("image_url") or part.get("url")
                if image_url:
                    chat_parts.append({"type": "image_url", "image_url": {"url": image_url}})

        if chat_parts:
            if text_parts:
                chat_parts.insert(0, {"type": "text", "text": "".join(text_parts)})
            return chat_parts
        return "".join(text_parts)

    @classmethod
    def _responses_tools_to_chat_tools(cls, tools):
        chat_tools = []
        for tool in tools or []:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                continue
            if "function" in tool:
                chat_tools.append(tool)
                continue
            function = {
                "name": tool.get("name"),
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
            }
            if "strict" in tool:
                function["strict"] = tool["strict"]
            chat_tools.append({"type": "function", "function": function})
        return chat_tools

    @classmethod
    def _responses_request_to_chat_request(cls, req_json, proxied_model_id):
        messages = []
        instructions = req_json.get("instructions")
        if instructions:
            messages.append({"role": "system", "content": instructions})

        input_data = req_json.get("input")
        if isinstance(input_data, str):
            messages.append({"role": "user", "content": input_data})
        elif isinstance(input_data, list):
            for item in input_data:
                if not isinstance(item, dict):
                    messages.append({"role": "user", "content": str(item)})
                    continue
                item_type = item.get("type")
                if item_type == "message":
                    role = item.get("role") or "user"
                    if role == "developer":
                        role = "system"
                    messages.append(
                        {
                            "role": role,
                            "content": cls._responses_content_to_chat_content(item.get("content", "")),
                        }
                    )
                elif item_type == "function_call":
                    messages.append(
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": item.get("call_id") or item.get("id") or "",
                                    "type": "function",
                                    "function": {
                                        "name": item.get("name") or "",
                                        "arguments": item.get("arguments") or "{}",
                                    },
                                }
                            ],
                        }
                    )
                elif item_type == "function_call_output":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": item.get("call_id") or item.get("id") or "",
                            "content": cls._responses_content_to_chat_content(item.get("output", "")),
                        }
                    )
                elif item_type == "reasoning":
                    continue
                else:
                    messages.append({"role": "user", "content": json.dumps(item, default=str)})
        elif input_data is not None:
            messages.append({"role": "user", "content": str(input_data)})

        if not messages:
            messages.append({"role": "user", "content": ""})

        chat_request = {
            "model": proxied_model_id,
            "messages": messages,
        }
        chat_tools = cls._responses_tools_to_chat_tools(req_json.get("tools"))
        if chat_tools:
            chat_request["tools"] = chat_tools
        if "tool_choice" in req_json:
            chat_request["tool_choice"] = req_json["tool_choice"]
        if "parallel_tool_calls" in req_json:
            chat_request["parallel_tool_calls"] = req_json["parallel_tool_calls"]
        if "max_output_tokens" in req_json and req_json["max_output_tokens"] is not None:
            chat_request["max_tokens"] = req_json["max_output_tokens"]
        return chat_request

    async def responses(self, request: Request):
        """Translate OpenAI Responses API requests to chat/completions.

        The translated chat request is sent back through this proxy's existing
        /v1/chat/completions route so session mapping, trimming, cancellation,
        and io_pair recording stay centralized.
        """
        req_json = await request.json()
        proxied_model_id = req_json.get("model")
        if not proxied_model_id:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Missing required field: model", "type": "invalid_request_error"}},
            )
        is_streaming = bool(req_json.get("stream", False))
        if proxied_model_id not in self._model_id_mappings or proxied_model_id not in self._active_tasks:
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "message": f"model_id {proxied_model_id} not found in proxy mappings",
                        "type": "invalid_request_error",
                    }
                },
            )

        try:
            import litellm
        except ImportError:
            return JSONResponse(
                status_code=500,
                content={
                    "error": {
                        "message": "LiteLLM is required for /v1/responses. Install the litellm package or disable OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL.",
                        "type": "server_error",
                    }
                },
            )

        timeout = float(os.getenv("OPFORGE_VLLM_PROXY_CHATCPL_TIMEOUT", 300.0))
        mapping = self._model_id_mappings[proxied_model_id]
        bridge_kwargs = dict(req_json)
        bridge_kwargs["stream"] = is_streaming
        bridge_kwargs.update(
            {
                "model": f"openai/chat_completions/{proxied_model_id}",
                "api_base": f"{self._responses_chatcmpl_base_url}/v1",
                "api_key": mapping["api_key"] or "empty",
                "use_chat_completions_api": True,
                "drop_params": True,
                "request_timeout": timeout,
            }
        )

        logger.info(
            f"Received responses request for model {proxied_model_id} "
            f"via responses-to-chat-completions bridge (stream={is_streaming})"
        )
        if is_streaming:
            async def _responses_stream_generator():
                initial_io_pairs_len = len(self._model_id_io_pairs.get(proxied_model_id, []))
                chat_request_for_recording = self._responses_request_to_chat_request(req_json, proxied_model_id)
                response_id = None
                response_model = proxied_model_id
                usage = None
                text_parts = []
                function_calls = {}
                try:
                    stream = await litellm.aresponses(**bridge_kwargs)
                    async for event in stream:
                        event_data = jsonable_encoder(event)
                        event_type = event_data.get("type")
                        response_data = event_data.get("response") or {}
                        if response_data:
                            response_id = response_data.get("id") or response_id
                            response_model = response_data.get("model") or response_model
                            usage = response_data.get("usage") or usage
                        if event_type == "response.output_text.delta":
                            text_parts.append(event_data.get("delta") or "")
                        elif event_type == "response.output_item.added":
                            item = event_data.get("item") or {}
                            if item.get("type") == "function_call":
                                item_id = item.get("id") or item.get("call_id") or str(event_data.get("output_index", ""))
                                function_calls[item_id] = {
                                    "id": item.get("call_id") or item_id,
                                    "type": "function",
                                    "function": {
                                        "name": item.get("name") or "",
                                        "arguments": item.get("arguments") or "",
                                    },
                                }
                        elif event_type == "response.function_call_arguments.delta":
                            item_id = event_data.get("item_id") or str(event_data.get("output_index", ""))
                            call = function_calls.setdefault(
                                item_id,
                                {
                                    "id": item_id,
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            call["function"]["arguments"] += event_data.get("delta") or ""
                        elif event_type in {"response.function_call_arguments.done", "response.output_item.done"}:
                            item = event_data.get("item") or {}
                            item_id = event_data.get("item_id") or item.get("id") or item.get("call_id")
                            if item.get("type") == "function_call" and item_id:
                                call = function_calls.setdefault(
                                    item_id,
                                    {
                                        "id": item.get("call_id") or item_id,
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                call["id"] = item.get("call_id") or call["id"]
                                call["function"]["name"] = item.get("name") or call["function"]["name"]
                                if item.get("arguments") is not None:
                                    call["function"]["arguments"] = item.get("arguments") or ""
                            elif event_type == "response.function_call_arguments.done" and item_id and event_data.get("arguments") is not None:
                                call = function_calls.setdefault(
                                    item_id,
                                    {
                                        "id": item_id,
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                call["function"]["arguments"] = event_data.get("arguments") or ""
                        yield f"data: {json.dumps(event_data)}\n\n"

                    if (
                        proxied_model_id in self._model_id_io_pairs
                        and len(self._model_id_io_pairs[proxied_model_id]) == initial_io_pairs_len
                    ):
                        text_output = "".join(text_parts)
                        message_payload = {
                            "role": "assistant",
                            "content": text_output,
                            "reasoning": None,
                            "reasoning_content": None,
                        }
                        tool_calls = [
                            call for call in function_calls.values()
                            if call["function"].get("name") or call["function"].get("arguments")
                        ]
                        if tool_calls:
                            message_payload["content"] = text_output or None
                            message_payload["tool_calls"] = tool_calls
                        response_payload = {
                            "id": response_id or f"resp_bridge_{int(time.time() * 1000)}",
                            "object": "chat.completion",
                            "model": response_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": message_payload,
                                    "finish_reason": "tool_calls" if tool_calls else "stop",
                                }
                            ],
                        }
                        if usage is not None:
                            response_payload["usage"] = usage
                        io_pair = {
                            "request": chat_request_for_recording,
                            "response": response_payload,
                            "_responses_bridge": True,
                            "_streaming": True,
                        }
                        if env_flag_enabled("OPFORGE_VLLM_PROXY_RECORD_ORIGINAL_REQUEST"):
                            io_pair["_original_req_json"] = req_json
                        if proxied_model_id in self._model_id_io_pairs:
                            self._model_id_io_pairs[proxied_model_id].append(io_pair)
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    logger.exception(f"LiteLLM streaming responses bridge failed for model {proxied_model_id}")
                    error_event = {
                        "type": "error",
                        "error": {
                            "message": f"LiteLLM responses bridge failed: {type(e).__name__}: {e}",
                            "type": "upstream_error",
                        },
                    }
                    yield f"data: {json.dumps(error_event)}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(
                _responses_stream_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        try:
            response = await litellm.aresponses(**bridge_kwargs)
        except Exception as e:
            logger.exception(f"LiteLLM responses bridge failed for model {proxied_model_id}")
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": f"LiteLLM responses bridge failed: {type(e).__name__}: {e}",
                        "type": "upstream_error",
                    }
                },
            )
        return JSONResponse(content=jsonable_encoder(response))

    async def completions(self, request: Request):
        return JSONResponse(
            content={"error": "Completions endpoint is not implemented in the proxy server. Please use chat/completions endpoint."},
            status_code=400,
        )

    async def proxy(self, request: Request, path: str):
        """Proxy all other requests to the vLLM router"""
        if len(self.base_urls) == 0:
            return JSONResponse(
                content={"error": "No base urls configured for proxy. Did you forget to call set_base_urls?"},
                status_code=500,
            )
        worker_url = self.base_urls[self._counter % len(self.base_urls)]
        self._counter += 1

        url = f"{worker_url}/{path}"

        # Get request body and headers
        body = await request.body()
        headers = dict(request.headers)

        try:
            async with httpx.AsyncClient() as client:
                response = await client.request(request.method, url, content=body, headers=headers)
            # Eagerly read content so we can return JSON (not streaming)
            content = await response.aread()
            content_type = response.headers.get("content-type", "")
            try:
                # Prefer parsing JSON if possible
                data = json.loads(content)
                return JSONResponse(
                    content=data,
                    status_code=response.status_code,
                    headers=dict(response.headers),
                )
            except Exception:
                # Fall back to raw body with original content type
                return Response(
                    content=content,
                    status_code=response.status_code,
                    headers=dict(response.headers),
                    media_type=content_type or None,
                )
            finally:
                if response is not None:
                    await response.aclose()
        except Exception as e:
            return JSONResponse(
                content={"error": str(e)},
                status_code=500,
            )

    async def health(self, request: Request):
        return JSONResponse(content={"status": "ok"})
    
    async def _start_background_tasks(self):
        asyncio.create_task(self._event_loop_lag_monitor())

    async def _event_loop_lag_monitor(self, interval: float = 1.0, warn_threshold: float = 2.0):
        """Background task: logs a warning whenever the event loop was blocked longer than warn_threshold seconds."""
        while True:
            t0 = time.monotonic()
            await asyncio.sleep(interval)
            lag = time.monotonic() - t0 - interval
            if lag > warn_threshold:
                logger.warning(f"[loop_lag] Event loop was blocked for {lag:.2f}s (threshold {warn_threshold}s)")

    def setup_routes(self):
        """
        register the proxy server to listen to
        - /v1/chat/completions
        - /v1/completions
        - /v1/responses (if OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL=1)
        - /add_session
        - /finish_session
        """
        self.app.post("/add_session")(self.add_session)
        self.app.post("/finish_session")(self.finish_session)
        self.app.post("/abort_session")(self.abort_session)
        self.app.get("/get_status")(self.get_status)
        self.app.post("/v1/chat/completions")(self.chat_completions)
        self.app.post("/v1/completions")(self.completions)
        if env_flag_enabled("OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL"):
            print("Enabling /v1/responses to chat/completions bridge via LiteLLM")
            self.app.post("/v1/responses")(self.responses)
        self.app.post("/set_base_urls")(self.set_base_urls)
        self.app.get("/health")(self.health)
        # Catch-all route for proxying to vLLM - must be registered LAST
        self.app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])(self.proxy)
        return


class vLLMEngineProxyClient:
    """instantiated for each rollout, used to interact with the proxy server
    """
    def __init__(
        self,
        proxy_server_url: str,
        engine_base_url: str,
        model_id: str,
        api_key: str,
        max_input_tokens: Optional[int] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
    ):
        self.proxy_server_url = proxy_server_url
        self.engine_base_url = engine_base_url
        self.model_id = model_id
        self.api_key = api_key
        self.max_input_tokens = max_input_tokens
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._proxied_model_id = None

        self.http_client = httpx.Client()
        return
    
    def set_base_urls(self, base_urls):
        response = self.http_client.post(
            f"{self.proxy_server_url}/set_base_urls",
            json={"base_urls": base_urls}
        )
        return response.json()
    
    async def add_session(self, session_id):
        # note that the base_url should NOT contain /v1
        _cleaned_model_id = self.model_id.replace("/", "_")
        proxied_model_id = f"proxied-{_cleaned_model_id}-{session_id}"
        proxied_model_id = f"model-{encode_model_id(proxied_model_id)}"
        self._proxied_model_id = proxied_model_id

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.proxy_server_url}/add_session",
                json={
                    "session_id": session_id,
                    "proxied_model_id": proxied_model_id,
                    "original_model_id": self.model_id,
                    "base_url": self.engine_base_url,
                    "api_key": self.api_key,
                    "max_input_tokens": self.max_input_tokens,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature
                },
                timeout=30.0,
            )
        return response.json()
    
    def get_status(self):
        try:
            response = self.http_client.get(f"{self.proxy_server_url}/get_status", timeout=60.0)
            return response.json()
        except (httpx.TimeoutException, httpx.HTTPError) as e:
            print(f"[WARNING] get_status failed: {e}")
            return None

    async def abort_session(self, session_id):
        """Abort a session: clean up proxy state without returning data."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.proxy_server_url}/abort_session",
                json={
                    "session_id": session_id,
                    "proxied_model_id": self._proxied_model_id,
                },
                timeout=30.0,
            )
        return response.json()

    async def finish_session(self, session_id):
        # send a request to proxy server to finish the session and gather io_pairs
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.proxy_server_url}/finish_session",
                json={
                    "session_id": session_id,
                    "proxied_model_id": self._proxied_model_id,
                },
                timeout=120.0,  # increased timeout in case of large number of io pairs
            )
        data = response.json()
        # convert to Trajectory.io_pairs format
        io_pairs = []
        error_msgs = []
        for pair in data['io_pairs']:
            request = pair['request']
            response = pair['response']
            if 'error' in response:
                print("Error in response:", response['error']['message'])
                error_msgs.append(response['error']['message'])
                continue
            if 'choices' not in response or len(response['choices']) == 0:
                print(f"Malformed response with no choices: {response=}")
                error_msgs.append("Malformed response with no choices")
                continue
            text_output = response['choices'][0]['message']['content']
            io_pairs.append({
                "engine_input": request,
                "text_output": text_output,
                "engine_output": response,
            })
        return {
            "io_pairs": io_pairs,
            "error_msgs": error_msgs,
        }


def run_vllm_proxy_server(
    proxy_server_ip: str,
    proxy_server_port: int,
    log_file: Optional[str] = None
):
    log_config = None
    
    if log_file:
        # 1. Create a deep copy to keep the original template clean
        log_config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
        log_config["disable_existing_loggers"] = False
        
        # 2. Reconfigure handlers for file output
        for handler_name in ["default", "access"]:
            handler = log_config["handlers"][handler_name]
            
            # Remove stream-related keys that FileHandler hates
            handler.pop("stream", None)
            handler.pop("strm", None)
            
            # Inject FileHandler specific keys
            handler.update({
                "class": "logging.FileHandler",
                "filename": log_file,
                "mode": "w",
            })
        log_config["root"] = {
            "handlers": ["default"],
            "level": "INFO",
        }
        log_config["loggers"][__name__] = {
            "handlers": ["default"],
            "level": "INFO",
            "propagate": False
        }
        import logging.config
        logging.config.dictConfig(log_config)

    vllm_proxy_server = vLLMEngineProxyServer(
        ip_addr=proxy_server_ip,
        port=proxy_server_port
    )
    
    # 3. Pass the custom log_config to uvicorn.run
    if log_config is not None:
        uvicorn.run(
            vllm_proxy_server.app,
            host=proxy_server_ip,
            port=proxy_server_port,
            log_level="info",
            log_config=log_config # Pass the dictionary here!
        )
    else:
        uvicorn.run(
            vllm_proxy_server.app,
            host=proxy_server_ip,
            port=proxy_server_port,
            log_level="info",
        )
    return


def run_vllm_proxy_server_mp(
    proxy_server_ip: str,
    proxy_server_port: Optional[int] = None,
):
    if proxy_server_port is None:
        proxy_server_port = find_available_port(12000)

    # 3. Create the temp file in the main process
    fd, log_path = tempfile.mkstemp(suffix=".log", prefix="vllm_proxy_")
    os.close(fd) # Close the file descriptor, logging will open it by path
    
    print(f"Redirecting child process logs to: {log_path}")

    process = multiprocessing.Process(
        target=run_vllm_proxy_server,
        args=(proxy_server_ip, proxy_server_port, log_path), # Pass the path
    )
    process.daemon = True
    process.start()
    
    time.sleep(3)
    assert process.is_alive()
    logger.info(f"vLLM proxy server launched at {proxy_server_ip}:{proxy_server_port}")
    print(f"vLLM proxy server launched at {proxy_server_ip}:{proxy_server_port}")
    return proxy_server_ip, proxy_server_port, log_path



"""example usage for manual debugging
export OPFORGE_VLLM_PROXY_PUBLIC_IP=172.179.xxx.xxx # llms inside azure VM use this IP to connect to the LLM
export OPFORGE_VLLM_PROXY_PUBLIC_PORT=10008
export OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL=1 # (optional) enable /v1/responses to chat/completions bridge via LiteLLM
python openforgerl/proxy/vllm_proxy.py 10008
"""
if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "12699"
    proxy_server_ip = "0.0.0.0"
    proxy_server_port = int(port)
    run_vllm_proxy_server(proxy_server_ip, proxy_server_port)
    # run_vllm_proxy_server_mp(proxy_server_ip, proxy_server_port)
    # input("Type anything here to exit..\n")
