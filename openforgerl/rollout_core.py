import importlib
import json
import openai
import numpy as np
import uuid
import asyncio
import time
import copy
import traceback
import backoff
from tqdm.asyncio import tqdm_asyncio
from PIL import Image
from typing import Any, Optional, Type
from pydantic import BaseModel, ValidationError
from contextlib import contextmanager
from codetiming import Timer
from openai.types.chat.chat_completion import ChatCompletion

from openforgerl.orchard_compat import SandboxClient, AsyncSandboxClient
from openforgerl.errors import EnvError
from openforgerl.proxy.vllm_proxy import vLLMEngineProxyClient
from openforgerl.llm_utils import pil_image_to_base64_str, base64_str_to_pil_image, trim_messages


def _timer(name: str, timing_raw: dict[str, float]):
    """Inner function that handles the core timing logic.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


@contextmanager
def marked_timer(
    name: str,
    timing_raw: dict[str, float],
    color: str = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
):
    """Context manager for timing with platform markers.

    This utility function measures the execution time of code within its context,
    accumulates the timing information, and adds platform markers for profiling.
    This function is a default implementation when hardware profiler is not available.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.
        color (Optional[str]): Color for the marker. Defaults to None.
        domain (Optional[str]): Domain for the marker. Defaults to None.
        category (Optional[str]): Category for the marker. Defaults to None.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    yield from _timer(name, timing_raw)


@contextmanager
def env_call_guard(stage: str, timing_raw):
    try:
        with marked_timer(stage, timing_raw):
            yield
    except Exception as e:
        raise EnvError(f"Failed during {stage}: {e}", stage=stage) from e


# Retry-able transient infra errors. Match against lowercased error message.
#   - "cannot connect" / "connection refused": env_server not listening yet
#     (image just pulled, container starting up). Common during make.
#   - "could not get pod ip": orchestrator queried k8s for pod IP and got
#     None. This happens when the node had a brief network/IMDS hiccup,
#     forcing the pod into Terminating with status.podIP cleared, but the
#     node typically recovers seconds later. Real node failures still
#     bubble up after retries are exhausted.
#   - "no route to host" / "connect timeout": pod IP resolved but the
#     sandbox network policy / VNic is mid-update.
_RETRYABLE_INFRA_KEYWORDS = (
    "cannot connect",
    "connect call failed",
    "connection refused",
    "could not get pod ip",
    "no route to host",
    "connect timeout",
)


def _is_retryable_infra_error(msg: str) -> bool:
    msg = (msg or "").lower()
    return any(kw in msg for kw in _RETRYABLE_INFRA_KEYWORDS)


async def _call_with_retry_on_connect(
    sandbox,
    *,
    method: str,
    path: str,
    port: int,
    headers: dict,
    body: str,
    max_retries: int = 8,
    backoff_seconds: float = 2.0,
):
    """Call sandbox.call with retry on transient infra errors:
      - env_server not listening yet (cold start)
      - pod IP transiently None (node IMDS / kubelet hiccup → Terminating →
        recovery; common for AKS Regular nodes hitting host VM maintenance)
      - mid-flight VNic update
    Real HTTP errors (4xx/5xx from env_server) propagate immediately so
    application-level bugs don't get masked by infra retry."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            result = await sandbox.call(
                method=method,
                path=path,
                port=port,
                headers=headers,
                body=body,
            )
            if getattr(result, "failed", False):
                err = result.error or result.stderr or ""
                if _is_retryable_infra_error(err):
                    last_exc = RuntimeError(err or "infra failure")
                    print(
                        f"[infra-retry] {path} attempt {attempt+1}/{max_retries}: "
                        f"{err[:120]} — waiting {backoff_seconds:.1f}s",
                        flush=True,
                    )
                    await asyncio.sleep(backoff_seconds)
                    continue
            return result
        except Exception as e:
            if _is_retryable_infra_error(str(e)):
                last_exc = e
                print(
                    f"[infra-retry] {path} attempt {attempt+1}/{max_retries}: "
                    f"{str(e)[:120]} — waiting {backoff_seconds:.1f}s",
                    flush=True,
                )
                await asyncio.sleep(backoff_seconds)
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError(f"sandbox.call retry exhausted for {path}")


def _format_env_error_payload(payload: Any) -> str:
    """Best-effort extraction of a useful error message from sandbox.call payloads."""
    if isinstance(payload, dict):
        if "detail" in payload:
            return str(payload["detail"])
        content_type = payload.get("content_type")
        inner = payload.get("data")
        if content_type == "application/json" and isinstance(inner, str):
            try:
                parsed = json.loads(inner)
            except Exception:
                return inner
            return _format_env_error_payload(parsed)
        if isinstance(inner, dict):
            return _format_env_error_payload(inner)
        if isinstance(inner, str) and inner.strip():
            return inner
    if isinstance(payload, str) and payload.strip():
        return payload
    return repr(payload)


def _unwrap_env_call_result(result: Any, stage: str, required_keys: Optional[list[str]] = None) -> dict[str, Any]:
    """Validate sandbox.call output for env_server endpoints and return decoded payload."""
    required_keys = required_keys or []

    if getattr(result, "failed", False):
        err = result.error or result.stderr or "sandbox.call failed"
        raise EnvError(f"{stage} request failed before reaching env_server: {err}", stage=stage)

    status_code = getattr(result, "exit_code", None)
    payload = result.data

    if status_code is None:
        raise EnvError(f"{stage} returned no HTTP status code", stage=stage)

    if not (200 <= status_code < 300):
        detail = _format_env_error_payload(payload)
        raise EnvError(f"{stage} returned HTTP {status_code}: {detail}", stage=stage)

    if not isinstance(payload, dict):
        raise EnvError(f"{stage} returned unexpected payload type {type(payload).__name__}: {payload!r}", stage=stage)

    missing = [key for key in required_keys if key not in payload]
    if missing:
        detail = _format_env_error_payload(payload)
        raise EnvError(
            f"{stage} missing keys {missing}; payload={detail}",
            stage=stage,
        )

    return payload


class CreateClientArgs(BaseModel):
    base_url: str
    api_key: str


class CreateSandboxArgs(BaseModel):
    image: str
    block_network: bool = False
    cpu: str = '4'
    memory: str = '4Gi'
    ephemeral_storage: str = '10Gi'
    timeout: int = 300
    use_entrypoint: bool = True
    agent_port: Optional[int] = None


class MetaRewardConfig(BaseModel):
    penalize_speed_coeff: float = 0.0
    penalize_unfinished_generation: bool = False
    penalize_qwen_tctag_in_content: bool = False
    penalize_no_valid_tool_call: bool = False
    penalize_short_trajectory: bool = False

    def compute_speed_penalty(self, time_sec: float, traj_len: int):
        n_units = int(time_sec / 20.0) + 1.0 * traj_len
        if self.penalize_speed_coeff == 0.0:
            return 0.0
        return self.penalize_speed_coeff * n_units
    
    def compute_unfinished_gen_penalty(self, engine_output: dict | ChatCompletion, penalty: float = -0.1):
        if isinstance(engine_output, ChatCompletion):
            finish_reason = engine_output.choices[0].finish_reason
        else:
            finish_reason = engine_output['choices'][0]['finish_reason']
        if finish_reason == 'length':
            return penalty
        return 0.0
    
    def compute_qwen_tctag_in_content_penalty(self, engine_output: dict | ChatCompletion, penalty: float = -1.0):
        if isinstance(engine_output, ChatCompletion):
            content = engine_output.choices[0].message.content
        else:
            content = engine_output['choices'][0]['message']['content']
        content = content or ""
        if '<tool_call>' in content or '</tool_call>' in content:
            return penalty
        return 0.0
    
    def compute_no_valid_tool_call_penalty(self, engine_output: dict | ChatCompletion, penalty: float = -1.0):
        if isinstance(engine_output, ChatCompletion):
            if not engine_output.choices:
                return penalty
            message = engine_output.choices[0].message
            tool_calls = message.tool_calls or []
        else:
            choices = engine_output.get('choices') or []
            if not choices:
                return penalty
            message = choices[0].get('message') or {}
            tool_calls = message.get('tool_calls') or []
        if not tool_calls:
            return penalty
        return 0.0
    
    def compute_short_trajectory_penalty(self, trajectory_length: int, threshold: int = 6, penalty: float = -2.0):
        if trajectory_length < threshold:
            return penalty
        return 0.0


class EnvInstanceConfig(BaseModel):
    create_client_args: CreateClientArgs
    create_sandbox_args: CreateSandboxArgs
    env_server_port: int
    env_make_config: dict
    env_reset_config: dict
    meta_reward_config: MetaRewardConfig = MetaRewardConfig()


class DirectEnvInstanceConfig(BaseModel):
    """Config for envs that wrap a sandbox directly (no env_server).

    Benchmark-agnostic: `env_factory_fn_path` is a dotted module path
    (e.g. "openforgeenvs.terminal_bench.env"). At runtime the module is loaded
    via importlib and the callable is invoked as:

        env = callable(sandbox, **env_factory_kwargs)

    Each benchmark provides its own factory function.

    Usage (e.g., terminal-bench):
        DirectEnvInstanceConfig(
            create_client_args=CreateClientArgs(...),
            create_sandbox_args=CreateSandboxArgs(image=task_image, use_entrypoint=False, ...),
            env_factory_fn_path="openforgeenvs.terminal_bench.env",
            env_factory_fn_name="create_env",
            env_factory_kwargs={"task_dir": "/path/to/task", "task_image": "registry/img:tag", ...},
            make_config={...},
        )
    """
    create_client_args: CreateClientArgs
    create_sandbox_args: CreateSandboxArgs
    env_factory_fn_path: str   # dotted module path, e.g. "openforgeenvs.terminal_bench.env"
    env_factory_fn_name: str   # e.g. "create_env"
    env_factory_kwargs: dict = {}
    env_make_config: dict
    env_reset_config: dict = {}
    meta_reward_config: MetaRewardConfig = MetaRewardConfig()

    def load_env_factory(self):
        """Import and return the env factory callable."""
        module = importlib.import_module(self.env_factory_fn_path)
        return getattr(module, self.env_factory_fn_name)


class PipelineLLMBasicConfig(BaseModel):
    # minimum llm args
    model_id: str
    base_url: str
    api_key: str
    max_input_tokens: int
    max_tokens: int
    temperature: float


class PipelineEnvInstanceConfig(BaseModel):
    """Config for envs that wrap a sandbox + an agent directly (no env_server).

    Benchmark-agnostic: `env_factory_fn_path` is a dotted module path
    (e.g. "openforgeenvs.terminal_bench.env"). At runtime the module is loaded
    via importlib and the callable is invoked as:

        env = callable(sandbox, **env_factory_kwargs)

    Each benchmark provides its own factory function.

    Usage (e.g., terminal-bench):
        DirectEnvInstanceConfig(
            create_client_args=CreateClientArgs(...),
            create_sandbox_args=CreateSandboxArgs(image=task_image, use_entrypoint=False, ...),
            env_factory_fn_path="openforgeenvs.terminal_bench.env",
            env_factory_fn_name="create_env",
            env_factory_kwargs={"task_dir": "/path/to/task", "task_image": "registry/img:tag", ...},
            env_run_config={...},
        )
    """
    create_client_args: CreateClientArgs
    create_sandbox_args: CreateSandboxArgs
    env_run_config: dict
    env_factory_fn_path: str   # dotted module path, e.g. "openforgeenvs.terminal_bench.env"
    env_factory_fn_name: str   # e.g. "create_env"
    env_factory_kwargs: dict = {}
    meta_reward_config: MetaRewardConfig = MetaRewardConfig()

    def load_env_factory(self):
        """Import and return the env factory callable."""
        module = importlib.import_module(self.env_factory_fn_path)
        return getattr(module, self.env_factory_fn_name)
    
    def model_post_init(self, *args, **kwargs) -> None:
        super().model_post_init(*args, **kwargs)
        assert 'llm_args' in self.env_run_config, \
            f"missing llm_args in {self.env_run_config}"
        ## make sure llm_args has all the fields mentioned in PipelineLLMBasicConfig
        PipelineLLMBasicConfig.model_validate(self.env_run_config['llm_args'])
        return


SUPPORTED_ENV_CONFIG_CLASSES: list[Type[BaseModel]] = [
    EnvInstanceConfig,
    PipelineEnvInstanceConfig,
    DirectEnvInstanceConfig,
]


def parse_env_config(config_dict: dict) -> BaseModel:
    errors = []

    for cls in SUPPORTED_ENV_CONFIG_CLASSES:
        try:
            return cls.model_validate(config_dict)
        except ValidationError as e:
            errors.append((cls.__name__, e))

    # If none matched, raise a useful error
    error_msgs = "\n\n".join(
        f"{name} failed:\n{err}" for name, err in errors
    )
    raise ValueError(
        f"No config class matched the provided config.\n\n{error_msgs}"
    )


class Trajectory:
    def __init__(
        self,
        tid: str | None = None,
        gid: str | None = None,
        make_config: Optional[dict] = None,
        reset_config: Optional[dict] = None,
        create_sandbox_args: Optional[dict] = None,
        meta_reward_config: Optional[dict] = None
    ):
        self.tid = tid or uuid.uuid4().hex # unique to group all data in this trajectory together
        self.gid = gid or uuid.uuid4().hex # unique to group multiple trajectories together
        self.make_config = make_config or {}
        self.reset_config = reset_config or {}
        self.create_sandbox_args = create_sandbox_args or {}
        self.meta_reward_config = meta_reward_config or {}
        self.data = []
        self.io_pairs = []

        self.timing = {}
        self.error = ''
        self.other_metadata = {} # free to include anything that could be useful here
        return
    
    def get_env_max_steps(self):
        max_steps = 100
        for config in [self.reset_config, self.make_config]:
            if 'max_steps' in config:
                max_steps = config['max_steps']
                break
        return max_steps

    def add_turn(self, data):
        self.data.append(data)
        return
    
    def add_io_pair(self, engine_input, text_output, engine_output, reward: float = 0.0, turn_reward: float = 0.0):
        self.io_pairs.append({
            "engine_input": engine_input,
            "text_output": text_output, # DEPRECATED. Process from engine_output instead for better tool call support
            "engine_output": engine_output,
            "reward": reward, # this will be propagated to all turns
            "turn_reward": turn_reward,  # this will be kept at this turn during reward cal
            "_tid": self.tid,
            "_gid": self.gid,
        })
        return


class ReACTAgent:
    def __init__(
        self,
        max_history=3,
        hist_use_actionable_text=False,
        env_step_feedback=False,
        include_raw_obs_text=False,
        raw_obs_text_length=3500,
        use_thinking_model=False,
        context_num_screenshots=None,
    ):
        self.max_history = max_history
        self.hist_use_actionable_text = hist_use_actionable_text
        # Emit the per-step feedback block ([Previous action result] / [Page] /
        # [Progress] / [Page text]) built from info{error,url,title,step_idx,
        # max_steps,raw_obs}. onlinem2w-molmo's kimi-SFT checkpoint was trained
        # WITH this block, so its training script turns it on.
        #
        # NOTE (divergence from azure-modal rx_dev, which defaults this ON):
        # defaulting OFF here keeps every pre-existing env byte-identical.
        # Several of them (claw_eval, osworld/xvfb, terminal_bench e2e) already
        # publish info['error'], and terminal_bench publishes info['raw_obs'],
        # so an ON-by-default block would silently rewrite their prompts.
        self.env_step_feedback = env_step_feedback
        self.include_raw_obs_text = include_raw_obs_text
        self.raw_obs_text_length = raw_obs_text_length
        self.use_thinking_model = use_thinking_model
        # If set (int >= 1), keep image_url only on the most-recent N user turns
        # and strip images from older turns (their text is preserved). Mirrors
        # OpenWebRL's "retain only the most recent K screenshots" (K=1 in the
        # paper) while keeping full reasoning history. None = keep all images
        # (default; unchanged behavior for molmo / other callers).
        self.context_num_screenshots = context_num_screenshots
        return

    def _truncate_messages(self, messages):
        """
        truncate the messages wit maxh self.max_history turns of history (#turn is defined by #assistant message)
        system messages in the beginning, if exist, will always be kept.

        messages = [<system>, <any>, <any>, <assistant>, <any>, <assistant>, <any>, <any>, <assistant>, <any>]
        - max_history = 0
        truncated = [<system>,                                                                          <any>]
        - max_history = 1
        truncated = [<system>,                                               <any>, <any>, <assistant>, <any>]
        - etc.
        """
        assistant_turn_idx = [i for i, msg in enumerate(messages) if msg['role'] == 'assistant']
        if len(assistant_turn_idx) <= self.max_history:
            return messages
        n_last_assistant_turn_idx = assistant_turn_idx[-(self.max_history+1)]
        truncated = []
        if messages[0]['role'] == 'system':
            truncated.append(messages[0])
        truncated.extend(messages[n_last_assistant_turn_idx+1:])
        return truncated
    
    def format_input_prompt(self, trajectory: Trajectory):
        # returns openai api format
        trajectory_data = trajectory.data
        default_sys_inst = trajectory_data[-1]['info']['prompts']['default']['system_inst']

        openai_messages = [{
            "role": "system", "content": [{
                "type": "text",
                "text": default_sys_inst
            }]
        }]
        for turn_idx, turn in enumerate(trajectory_data):
            if 'observation' in turn:
                obs = turn['observation']
                info = turn.get('info', {}) or {}
                content_list = []
                if isinstance(obs, np.ndarray):
                    obs = Image.fromarray(obs)
                    image_base64 = pil_image_to_base64_str(obs)
                    content_list.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"}
                    })
                elif isinstance(obs, str):
                    content_list.append({
                        "type": "text",
                        "text": obs
                    })
                else:
                    raise NotImplementedError("Only support image observation for now.")

                if self.env_step_feedback:
                    feedback_lines = []
                    if turn_idx > 0:
                        err = (info.get('error') or '').strip()
                        # The env reports info['error']=="ok" (and other benign aliases)
                        # on a SUCCESSFUL step. Treating any non-empty err as FAILED
                        # mislabelled ~97% of successful steps "FAILED: ok", which taught
                        # the model that the action-result feedback is constant noise to
                        # ignore. Only flag genuine failures here.
                        if err and err.lower() not in ('ok', 'none', 'success'):
                            feedback_lines.append(f"[Previous action result] FAILED: {err[:300]}")
                        else:
                            feedback_lines.append("[Previous action result] OK")
                    url = info.get('url', '')
                    title = info.get('title', '')
                    if url or title:
                        feedback_lines.append(f"[Page] {title} | {url}")
                    step_idx = info.get('step_idx')
                    max_steps = info.get('max_steps')
                    if step_idx is not None and max_steps is not None:
                        feedback_lines.append(f"[Progress] step {step_idx}/{max_steps}")
                    if self.include_raw_obs_text:
                        raw_obs = (info.get('raw_obs') or '').strip()
                        if raw_obs:
                            feedback_lines.append(f"[Page text]\n{raw_obs[:self.raw_obs_text_length]}")
                    if feedback_lines:
                        content_list.append({
                            "type": "text",
                            "text": "\n".join(feedback_lines),
                        })

                # append output inst if it is last turn
                if turn_idx == len(trajectory_data) - 1:
                    prompt_cfg = turn['info']['prompts']['default']
                    if self.use_thinking_model:
                        output_inst = (
                            prompt_cfg.get('output_inst_for_thinking_model')
                            or prompt_cfg['output_inst']
                        )
                    else:
                        output_inst = prompt_cfg['output_inst']
                    content_list.append({
                        "type": "text",
                        "text": output_inst
                    })
                openai_messages.append({
                    "role": "user",
                    "content": content_list
                })
            if 'action' in turn:
                if self.hist_use_actionable_text:
                    assert 'actionable_text' in turn, f"{self.hist_use_actionable_text=} but actionable_text not found, got {turn}"
                    action = turn['actionable_text']
                else:
                    action = turn['action']
                openai_messages.append({
                    "role": "assistant",
                    "content": [{
                        "type": "text",
                        "text": action
                    }]
                })
        assert openai_messages[-1]['role'] == 'user', f"The last message should be from user. Got {openai_messages[-1]}"
        truncated_messages = self._truncate_messages(openai_messages)
        truncated_messages = self._cap_screenshots(truncated_messages)
        assert truncated_messages[-1]['role'] == 'user', f"The last message should be from user. Got {truncated_messages[-1]}"
        # NOTE (openforgerl-dev): rx_dev also emitted an optional "_tool_list" key
        # here (gated on native_tools) for the SGLang client-side chat-template
        # engine. That engine is not carried over — vLLM only — so the knob and
        # the key are dropped along with it.
        return {
            "messages": truncated_messages,
        }

    def _cap_screenshots(self, messages):
        """Keep image_url only on the most-recent `context_num_screenshots`
        user turns; strip images from older user turns (text is preserved, with
        a small placeholder so the model knows a screenshot was dropped).

        No-op when context_num_screenshots is None (keep every screenshot).
        The current (last) user turn always retains its image, so the model
        always sees the latest screenshot.
        """
        k = self.context_num_screenshots
        if k is None or k <= 0:
            return messages

        def _has_image(msg):
            content = msg.get('content')
            return isinstance(content, list) and any(
                isinstance(c, dict) and c.get('type') == 'image_url' for c in content
            )

        img_turn_idx = [i for i, m in enumerate(messages)
                        if m.get('role') == 'user' and _has_image(m)]
        keep = set(img_turn_idx[-k:])
        for i in img_turn_idx:
            if i in keep:
                continue
            msg = messages[i]
            # Strict OpenWebRL alignment: just DROP the older screenshot; the
            # turn's textual metadata + env feedback stay (no placeholder text).
            new_content = [c for c in msg['content']
                           if not (isinstance(c, dict) and c.get('type') == 'image_url')]
            # Defensive: never leave a user message with empty content (every
            # real turn carries feedback text, so this rarely triggers).
            if not new_content:
                new_content = [{"type": "text", "text": ""}]
            messages[i] = {**msg, "content": new_content}
        return messages


def _content_or_reasoning(response: Any) -> str:
    """Return the assistant text, robust to thinking models that leave
    ``message.content`` empty.

    Kimi-2.5 (and other reasoning models) can return ``content=None`` when the
    response is truncated mid-``<think>`` (finish_reason="length") or when the
    server routes the whole output into ``reasoning_content``. Returning None to
    env/step fails pydantic validation (HTTP 422) and kills the rollout, so we
    fall back to the reasoning text, then to an empty string. The empty/partial
    text then parses as a normal parse-error step (recoverable) instead of a
    hard crash.
    """
    try:
        msg = response.choices[0].message
    except Exception:
        return ""
    text = getattr(msg, "content", None)
    if text:
        return text
    return getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""


def _ensure_reasoning_content(response: Any) -> None:
    """Normalize the reasoning / chain-of-thought field on a chat completion,
    in place, so it is never silently dropped.

    Different servers expose the model's reasoning under different keys:
        * Kimi-2.5  -> message.reasoning_content
        * Qwen3.5   -> message.reasoning
    Downstream code (trajectory -> SFT conversion, render_utils, rollout_verl)
    reads `message.reasoning_content`. If a server only populated `reasoning`,
    that CoT would be lost. Here we mirror whichever field is present into BOTH
    `reasoning_content` and `reasoning` so the reasoning survives regardless of
    the model/server.
    """
    try:
        choices = response.choices
    except AttributeError:
        return
    for choice in choices or []:
        msg = getattr(choice, "message", None)
        if msg is None:
            continue
        # getattr-with-default is safe even when the field is absent (pydantic
        # raises on bare attribute access for unset extra fields).
        rc = getattr(msg, "reasoning_content", None)
        r = getattr(msg, "reasoning", None)
        val = rc if rc else r
        if not val:
            continue
        for field in ("reasoning_content", "reasoning"):
            if getattr(msg, field, None):
                continue  # already populated; don't clobber
            try:
                setattr(msg, field, val)
            except Exception:
                # pydantic v2 keeps unknown response fields in __pydantic_extra__;
                # write there (falling back to __dict__) so attribute reads see it.
                try:
                    extra = getattr(msg, "__pydantic_extra__", None)
                    if isinstance(extra, dict):
                        extra[field] = val
                    else:
                        object.__setattr__(msg, field, val)
                except Exception:
                    pass


class OpenAIAPIEngine:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_id: str,
        gen_kwargs: dict = {}
    ):
        self.client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
        )
        self.model_id = model_id
        self.gen_kwargs = gen_kwargs or {"max_completion_tokens": 4096, "temperature": 1.0}
        return
    
    @backoff.on_exception(backoff.expo, openai.RateLimitError, max_time=60, max_tries=6)
    def generate(self, gen_input: dict) -> tuple[str, Any]:
        gen_kwargs = copy.deepcopy(self.gen_kwargs)
        max_input_tokens = gen_kwargs.pop('max_input_tokens', None)
        if max_input_tokens is not None:
            gen_input['messages'] = trim_messages(
                gen_input,
                max_input_tokens,
                include_system=True,
                include_first_turn=True
            )
        response = self.client.chat.completions.create(
            model=self.model_id,
            **gen_input,
            **gen_kwargs
        )
        # Safeguard: capture reasoning whether the server named it `reasoning`
        # (Qwen3.5) or `reasoning_content` (Kimi-2.5) so it is never lost.
        _ensure_reasoning_content(response)
        text = _content_or_reasoning(response)
        return text, response


class AsyncOpenAIAPIEngine:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_id: str,
        gen_kwargs: dict = {}
    ):
        self.client = openai.AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
        )
        self.model_id = model_id
        self.gen_kwargs = gen_kwargs or {"max_completion_tokens": 4096, "temperature": 1.0}
        return

    @backoff.on_exception(backoff.expo, openai.RateLimitError, max_time=60, max_tries=6)
    async def generate(self, gen_input: dict) -> tuple[str, Any]:
        gen_kwargs = copy.deepcopy(self.gen_kwargs)
        max_input_tokens = gen_kwargs.pop('max_input_tokens', None)
        if max_input_tokens is not None:
            # trim_messages runs the Qwen-VL processor (image preprocessing + tokenization),
            # which can block 100ms+ per call. Push it to a thread so the asyncio loop
            # serving 16+ concurrent rollouts does not stall — same pattern as vllm_proxy.py.
            gen_input['messages'] = await asyncio.to_thread(
                trim_messages,
                gen_input,
                max_input_tokens,
                True,   # include_system
                True,   # include_first_turn
            )
        response = await self.client.chat.completions.create(
            model=self.model_id,
            **gen_input,
            **gen_kwargs
        )
        # Safeguard: capture reasoning whether the server named it `reasoning`
        # (Qwen3.5) or `reasoning_content` (Kimi-2.5) so it is never lost.
        _ensure_reasoning_content(response)
        text = _content_or_reasoning(response)
        return text, response

    async def aclose(self) -> None:
        try:
            await self.client.close()
        except RuntimeError as exc:
            # Happens during shutdown if the underlying transport was already closed.
            print(f"[WARNING] AsyncOpenAIAPIEngine.aclose skipped: {exc}")
        except Exception as exc:
            print(f"[WARNING] AsyncOpenAIAPIEngine.aclose failed: {exc}")


async def _aclose_llm_engines(llm_engines: list[Any]) -> None:
    close_tasks = []
    for engine in llm_engines:
        aclose = getattr(engine, "aclose", None)
        if callable(aclose):
            close_tasks.append(aclose())
    if close_tasks:
        await asyncio.gather(*close_tasks, return_exceptions=True)

def _rollout_core(
    sandbox,
    llm_engine: OpenAIAPIEngine,
    env_instance_config: EnvInstanceConfig,
    llm_agent: ReACTAgent,
    group_id = None
):
    time.sleep(2) # sleep to ensure sandbox server is up
    timing_raw = {}

    with env_call_guard("env/make", timing_raw):
        result = sandbox.call(
            method="POST",
            path="/make",
            port=env_instance_config.env_server_port,
            headers={"Content-Type": "application/json"},
            body=json.dumps(env_instance_config.env_make_config),
        )
        session_info = result.data
        print(f'obtained session info {session_info} from make!')
        assert 'session' in session_info, f"make API missing session info: {session_info}"

    with env_call_guard("env/reset", timing_raw):
        result = sandbox.call(
            method="POST",
            path="/reset",
            port=env_instance_config.env_server_port,
            headers={"Content-Type": "application/json"},
            body=json.dumps({
                "session_info": session_info['session'],
                "reset_config": env_instance_config.env_reset_config
            }),
        )
        observation = result.data['observation']
        info = result.data['info']
    trajectory = Trajectory(
        gid=group_id,
        make_config=env_instance_config.env_make_config,
        reset_config=env_instance_config.env_reset_config,
        create_sandbox_args=env_instance_config.create_sandbox_args.model_dump(),
        meta_reward_config=env_instance_config.meta_reward_config.model_dump(),
    )
    trajectory.add_turn({
        "observation": observation,
        "info": info,
    })
    input = llm_agent.format_input_prompt(trajectory)

    with env_call_guard("agent/generate", timing_raw):
        gen_text, engine_output = llm_engine.generate(input)

    done = False
    while not done:
        with env_call_guard("env/step", timing_raw):
            result = sandbox.call(
                method="POST",
                path="/step",
                port=env_instance_config.env_server_port,
                headers={"Content-Type": "application/json"},
                body=json.dumps({
                    "session_info": session_info['session'],
                    "action": {"text": gen_text}
                })
            )
            observation = result.data['observation']
            info = result.data['info']
            done = result.data['done']
            reward = result.data['reward']
            _actionable_text = info['actionable_text']

        trajectory.add_io_pair(input, gen_text, engine_output, reward=reward)
        trajectory.add_turn({
            "action": gen_text,
            "actionable_text": _actionable_text,
            "engine_output": engine_output,
        })
        trajectory.add_turn({
            "observation": observation,
            "info": info,
            "done": done,
            "reward": reward
        })
        if not done:
            input = llm_agent.format_input_prompt(trajectory)
            with env_call_guard("agent/generate", timing_raw):
                gen_text, engine_output = llm_engine.generate(input)


    with env_call_guard("env/close", timing_raw):
        result = sandbox.call(
            method="POST",
            path="/close",
            port=env_instance_config.env_server_port,
            headers={"Content-Type": "application/json"},
            body=json.dumps(session_info['session'])
        )
    print("✓ rollout completed")
    trajectory.timing = timing_raw
    return trajectory


async def _rollout_core_async(
    sandbox,
    llm_engine,
    env_instance_config: EnvInstanceConfig,
    llm_agent: ReACTAgent,
    group_id = None
):
    timing_raw = {}

    with env_call_guard("env/make", timing_raw):
        result = await _call_with_retry_on_connect(
            sandbox,
            method="POST",
            path="/make",
            port=env_instance_config.env_server_port,
            headers={"Content-Type": "application/json"},
            body=json.dumps(env_instance_config.env_make_config),
        )
        session_info = _unwrap_env_call_result(result, "env/make", required_keys=["session"])
        print(f'obtained session info {session_info} from make!')

    with env_call_guard("env/reset", timing_raw):
        result = await _call_with_retry_on_connect(
            sandbox,
            method="POST",
            path="/reset",
            port=env_instance_config.env_server_port,
            headers={"Content-Type": "application/json"},
            body=json.dumps({
                "session_info": session_info['session'],
                "reset_config": env_instance_config.env_reset_config
            }),
        )
        payload = _unwrap_env_call_result(result, "env/reset", required_keys=["observation", "info"])
        observation = payload['observation']
        info = payload['info']
    trajectory = Trajectory(
        gid=group_id,
        make_config=env_instance_config.env_make_config,
        reset_config=env_instance_config.env_reset_config,
        create_sandbox_args=env_instance_config.create_sandbox_args.model_dump(),
        meta_reward_config=env_instance_config.meta_reward_config.model_dump(),
    )
    trajectory.add_turn({
        "observation": observation,
        "info": info,
    })

    input = llm_agent.format_input_prompt(trajectory)
    with env_call_guard("agent/generate", timing_raw):
        gen_text, engine_output = await llm_engine.generate(input)

    # env/close is best-effort cleanup (browser resources in pod). A 404 here
    # means the sandbox was already gone (orchestrator restart / TTL), but the
    # trajectory is complete and should not be discarded. Kept in a nested helper
    # so the `finally` below runs it on EVERY exit path — including a mid-loop
    # error (EnvError) or cancellation — so the pod's browser session is freed
    # promptly instead of lingering until the sandbox is reaped at run end / TTL.
    async def _close_env():
        try:
            with marked_timer("env/close", timing_raw):
                result = await sandbox.call(
                    method="POST",
                    path="/close",
                    port=env_instance_config.env_server_port,
                    headers={"Content-Type": "application/json"},
                    body=json.dumps(session_info['session'])
                )
                _unwrap_env_call_result(result, "env/close", required_keys=["session"])
        except Exception as e:
            print(f"Warning: env/close failed (non-critical, trajectory preserved): {e}")

    done = False
    try:
        while not done:
            with env_call_guard("env/step", timing_raw):
                result = await _call_with_retry_on_connect(
                    sandbox,
                    method="POST",
                    path="/step",
                    port=env_instance_config.env_server_port,
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({
                        "session_info": session_info['session'],
                        "action": {"text": gen_text}
                    }),
                    # env/step retries are mostly for the rare "Could not get pod IP"
                    # transient — capped lower than env/make's 8×2s because step
                    # latency budget is tighter (300s orchestrator HTTP cap).
                    max_retries=4,
                    backoff_seconds=2.0,
                )
                payload = _unwrap_env_call_result(result, "env/step", required_keys=["observation", "info", "done", "reward"])
                observation = payload['observation']
                info = payload['info']
                done = payload['done']
                reward = payload['reward']
                _actionable_text = info['actionable_text']

            trajectory.add_io_pair(input, gen_text, engine_output, reward=reward)
            trajectory.add_turn({
                "action": gen_text,
                "actionable_text": _actionable_text,
                "engine_output": engine_output,
            })
            trajectory.add_turn({
                "observation": observation,
                "info": info,
                "done": done,
                "reward": reward
            })
            if not done:
                input = llm_agent.format_input_prompt(trajectory)
                with env_call_guard("agent/generate", timing_raw):
                    gen_text, engine_output = await llm_engine.generate(input)
    finally:
        await _close_env()
    print("✓ rollout completed")
    trajectory.timing = timing_raw
    return trajectory


async def _rollout_core_direct_async(
    env,
    llm_engine,
    env_instance_config: DirectEnvInstanceConfig,
    llm_agent: ReACTAgent,
    group_id=None,
):
    """Core async rollout loop for envs that wrap a sandbox directly (no env_server).

    `env` must implement async methods: make(), reset(), step(action_text), close(),
    each returning an object with a `.data` dict containing the standard keys
    (session, observation, info, reward, done).
    """
    timing_raw = {}

    with env_call_guard("env/make", timing_raw):
        result = await env.make(**env_instance_config.env_make_config)
        session_info = result.data
        print(f'obtained session info {session_info} from make!')
        assert 'session' in session_info, f"make API missing session info: {session_info}"

    with env_call_guard("env/reset", timing_raw):
        result = await env.reset(**env_instance_config.env_reset_config)
        observation = result.data['observation']
        info = result.data['info']

    trajectory = Trajectory(
        gid=group_id,
        make_config=env_instance_config.env_make_config,
        reset_config=env_instance_config.env_reset_config,
        create_sandbox_args=env_instance_config.create_sandbox_args.model_dump(),
        meta_reward_config=env_instance_config.meta_reward_config.model_dump(),
    )
    trajectory.add_turn({
        "observation": observation,
        "info": info,
    })

    input = llm_agent.format_input_prompt(trajectory)
    with env_call_guard("agent/generate", timing_raw):
        gen_text, engine_output = await llm_engine.generate(input)

    done = False
    while not done:
        with env_call_guard("env/step", timing_raw):
            result = await env.step(gen_text)
            observation = result.data['observation']
            info = result.data['info']
            done = result.data['done']
            reward = result.data['reward']
            _actionable_text = info['actionable_text']

        trajectory.add_io_pair(input, gen_text, engine_output, reward=reward)
        trajectory.add_turn({
            "action": gen_text,
            "actionable_text": _actionable_text,
            "engine_output": engine_output,
        })
        trajectory.add_turn({
            "observation": observation,
            "info": info,
            "done": done,
            "reward": reward
        })
        if not done:
            input = llm_agent.format_input_prompt(trajectory)
            with env_call_guard("agent/generate", timing_raw):
                gen_text, engine_output = await llm_engine.generate(input)

    with env_call_guard("env/close", timing_raw):
        await env.close()
    print("✓ rollout completed")
    trajectory.timing = timing_raw
    return trajectory


def _find_new_obs_since_last_output(prompt_messages, last_output):
    """last_output might result in multiple tool responses (if it has multiple tool calls)
    this function finds the latest env output AFTER that last_output, and processes it for preview.
    It returns the latest image observation, if present, together with all text observations.

    Args:
        prompt_messages (_type_): full context at turn i
        last_output (_type_): assistant generation at turn i-1

    Raises:
        ValueError: _description_

    Returns:
        dict: new observation since last_output in prompt_messages, with:
            - img_obs: latest image as np.ndarray if present, otherwise None
            - text_obs: concatenated text observations as a string
    """
    if last_output is None:
        messages_to_process = [prompt_messages[-1]]
    else:
        ### best case, can match the last output to a message in prompt_messages and only process messages after that
        match_role = last_output['choices'][0]['message']['role']
        assert match_role == 'assistant', f"Last output role is {match_role}, expected 'assistant'"
        
        match_content = last_output['choices'][0]['message']['content']
        _match_tcs = last_output['choices'][0]['message'].get('tool_calls') or []
        match_tcids = [tc['id'] for tc in _match_tcs]
        if not match_content and not match_tcids:
            messages_to_process = [prompt_messages[-1]]
        else:
            match_found = False
            messages_to_process = []
            for msg in reversed(prompt_messages):
                _msg_tcs = msg.get('tool_calls') or []
                _msg_tcids = [tc['id'] for tc in _msg_tcs]
                if msg.get('content', '') == match_content and _msg_tcids == match_tcids:
                    match_found = True
                    break
                messages_to_process.append(msg)
            messages_to_process.reverse()
            if not match_found:
                messages_to_process = [prompt_messages[-1]]

    concated_obs_content_list = []
    for msg in messages_to_process:
        if isinstance(msg['content'], str):
            concated_obs_content_list.append({
                "role": msg['role'],
                "type": "text",
                "text": msg['content']
            })
        else:
            for item in msg['content']:
                if item["type"] == "text":
                    concated_obs_content_list.append({
                        "role": msg['role'],
                        "type": "text",
                        "text": item["text"]
                    })
                elif item["type"] == "image_url":
                    url = item["image_url"]["url"]
                    img = base64_str_to_pil_image(url)
                    concated_obs_content_list.append({
                        "role": msg['role'],
                        "type": "image",
                        "image_np": np.array(img)
                    })
                else:
                    raise ValueError(f"Unsupported content type: {item['type']}")
    
    # if there is an image, just return that image
    _imgs = []
    _texts = []
    for content in concated_obs_content_list:
        if content["type"] == "image":
            _imgs.append(content["image_np"])
        else:
            _texts.append(f"# Role: {content['role']}\n# Content:\n{content['text']}")

    return {
        'img_obs': _imgs[-1] if _imgs else None,
        'text_obs': "\n".join(_texts) if _texts else ''
    }


def _create_traj_data_from_io_pairs(io_pairs):
    if len(io_pairs) == 0:
        return []

    traj_data = []
    prev_engine_output = None
    for idx, pair in enumerate(io_pairs):
        prompt_messages = pair['engine_input']['messages']
        tools = pair['engine_input'].get('tools', [])

        nobs_content = _find_new_obs_since_last_output(
            prompt_messages, prev_engine_output
        )
        
        # all text
        if tools:
            nobs_content['text_obs'] = (
                f"# Tools\n{json.dumps(tools)}\n\n"
                f"{nobs_content['text_obs']}"
            ).strip()
        reward = pair['reward']
        # we are 1-off since this reward is actually future reward
        if idx == 0:
            reward = 0.0
            obs_turn = {
                "observation": nobs_content,
                "info": {},
            }
        else:
            reward = io_pairs[idx - 1]['reward']
            obs_turn = {
                "observation": nobs_content,
                "info": {},
                "reward": reward,
                "done": False
            }

        # process action
        _engine_output = pair['engine_output']
        if isinstance(_engine_output, ChatCompletion):
            _engine_output = pair['engine_output'].model_dump()
        output_messages = _engine_output['choices'][0]['message']
        text_action = output_messages['content']
        turn_reward = pair['turn_reward']
        action_turn = {
            "action": text_action, # DEPRECATED. Process actionable text from engine_output instead for better tool call support
            "engine_output": pair['engine_output'],
            "turn_reward": turn_reward
        }
        traj_data.append(obs_turn)
        traj_data.append(action_turn)

        prev_engine_output = pair['engine_output']
    traj_data.append({
        "observation": {
            "img_obs": None,
            "text_obs": "trajectory terminated"
        },
        "info": {},
        "reward": io_pairs[-1]['reward'],
        "done": True
    })
    return traj_data


async def _rollout_core_pipeline_async(
    env,
    llm_engine_proxy_client: vLLMEngineProxyClient,
    env_instance_config: PipelineEnvInstanceConfig,
    group_id=None,
    build_traj_data: bool = True,
):
    """Core async rollout loop for envs that wrap a sandbox directly (no env_server).

    `env` must implement async methods: make(), reset(), step(action_text), close(),
    each returning an object with a `.data` dict containing the standard keys
    (session, observation, info, reward, done).
    """
    timing_raw = {}

    # assumes the llm_proxy server is up and running
    trajectory = Trajectory(
        gid=group_id,
        make_config=env_instance_config.env_run_config,
        reset_config=env_instance_config.env_run_config,
        create_sandbox_args=env_instance_config.create_sandbox_args.model_dump(),
        meta_reward_config=env_instance_config.meta_reward_config.model_dump(),
    )
    global_unique_id = trajectory.tid + "_" + trajectory.gid
    with env_call_guard("pipeline/start_proxy", timing_raw):
        proxied_llm_args = await llm_engine_proxy_client.add_session(global_unique_id)

    pipeline_run_config = copy.deepcopy(env_instance_config.env_run_config)
    pipeline_run_config['llm_args'].update(proxied_llm_args)
    terminal_reward = 0.0
    total_time = 0.0
    try:
        with env_call_guard("pipeline/run", timing_raw):
            result = await env.run(**pipeline_run_config)
            trajectory.other_metadata['env_run_raw_result'] = result.data
            # assumes reward & time/step is included as result
            terminal_reward = result.data['reward']
            total_time = result.data['total_time']
    except BaseException:
        try:
            await llm_engine_proxy_client.abort_session(global_unique_id)
        except Exception as abort_err:
            print(f"[WARNING] abort_session failed for {global_unique_id}: {abort_err}")
        raise

    with env_call_guard("pipeline/gather_data", timing_raw):
        session_data = await llm_engine_proxy_client.finish_session(global_unique_id)
        io_pairs = session_data['io_pairs']

    meta_reward_config = env_instance_config.meta_reward_config
    # penalty only happens to successful rollouts
    if terminal_reward > 0.1:
        terminal_reward += meta_reward_config.compute_speed_penalty(total_time, len(io_pairs))
        if meta_reward_config.penalize_short_trajectory:
            terminal_reward += meta_reward_config.compute_short_trajectory_penalty(len(io_pairs))

    for i, data in enumerate(io_pairs):
        reward = 0.0
        turn_reward = 0.0
        if i == len(io_pairs) - 1:
            reward = terminal_reward
        if meta_reward_config.penalize_unfinished_generation:
            turn_reward += meta_reward_config.compute_unfinished_gen_penalty(data['engine_output'])
        if meta_reward_config.penalize_qwen_tctag_in_content:
            turn_reward += meta_reward_config.compute_qwen_tctag_in_content_penalty(data['engine_output'])
        if meta_reward_config.penalize_no_valid_tool_call:
            turn_reward += meta_reward_config.compute_no_valid_tool_call_penalty(data['engine_output'])
        trajectory.add_io_pair(
            engine_input=data['engine_input'],
            text_output=data['text_output'],
            engine_output=data['engine_output'],
            reward=reward,
            turn_reward=turn_reward
        )
    if build_traj_data:
        traj_data = _create_traj_data_from_io_pairs(trajectory.io_pairs)
        # call add function in case there is any post-processing needed for the trajectory data
        for data in traj_data:
            trajectory.add_turn(data)
    print("✓ rollout completed")
    trajectory.timing = timing_raw
    return trajectory


def rollout_single_sync(
    llm_engine: OpenAIAPIEngine,
    env_instance_config: EnvInstanceConfig,
    llm_agent: ReACTAgent,
    group_id = None
):
    client_args = env_instance_config.create_client_args.model_dump()
    with SandboxClient(**client_args) as client:
        print("Creating sandbox synchronously...")
        sandbox_args = env_instance_config.create_sandbox_args.model_dump()
        _start_time = time.time()
        with client.create_sandbox(**sandbox_args) as sandbox:
            print(f"✓ Sandbox created: {sandbox.sandbox_id}")
            _sandbox_time = time.time() - _start_time
            trajectory = _rollout_core(
                sandbox=sandbox,
                llm_engine=llm_engine,
                env_instance_config=env_instance_config,
                llm_agent=llm_agent,
                group_id=group_id
            )
            trajectory.timing['sandbox/create'] = _sandbox_time
        print("✓ Rollout completed successfully")
    return trajectory


async def rollout_single_async(
    llm_engine,
    env_instance_config: EnvInstanceConfig,
    llm_agent: ReACTAgent,
    group_id = None
):
    client_args = env_instance_config.create_client_args.model_dump()
    async with AsyncSandboxClient(**client_args) as client:

        try:
            print("Creating sandbox asynchronously...")
            sandbox_args = env_instance_config.create_sandbox_args.model_dump()
            _start_time = time.time()
            async with await client.create_sandbox(**sandbox_args) as sandbox:
                print(f"✓ Sandbox created: {sandbox.sandbox_id}")
                _sandbox_time = time.time() - _start_time
                trajectory = await _rollout_core_async(
                    sandbox=sandbox,
                    llm_engine=llm_engine,
                    env_instance_config=env_instance_config,
                    llm_agent=llm_agent,
                    group_id=group_id
                )
                trajectory.timing['sandbox/create'] = _sandbox_time
            print("✓ Rollout completed successfully")
        except EnvError as e:
            traceback.print_exc()
            print(f"Error during async rollout: {e}")

            trajectory = Trajectory(
                gid=group_id,
                make_config=env_instance_config.env_make_config,
                reset_config=env_instance_config.env_reset_config,
                create_sandbox_args=env_instance_config.create_sandbox_args.model_dump(),
                meta_reward_config=env_instance_config.meta_reward_config.model_dump(),
            )
            trajectory.timing[f'error/{e.stage}'] = 1
            trajectory.error = traceback.format_exc()
    return trajectory


async def _rollout_single_direct_async(
    llm_engine,
    env_instance_config: DirectEnvInstanceConfig,
    llm_agent: ReACTAgent,
    group_id=None,
):
    """Full-lifecycle rollout for direct-sandbox envs (no env_server).

    Creates the sandbox, constructs the env via env_factory, runs the rollout,
    and cleans up the sandbox.
    """
    client_args = env_instance_config.create_client_args.model_dump()
    async with AsyncSandboxClient(**client_args) as client:
        try:
            sandbox_args = env_instance_config.create_sandbox_args.model_dump()
            _start_time = time.time()
            async with await client.create_sandbox(**sandbox_args) as sandbox:
                print(f"✓ Sandbox created: {sandbox.sandbox_id}")
                _sandbox_time = time.time() - _start_time

                factory_fn = env_instance_config.load_env_factory()
                env = factory_fn(sandbox, **env_instance_config.env_factory_kwargs)
                trajectory = await _rollout_core_direct_async(
                    env=env,
                    llm_engine=llm_engine,
                    env_instance_config=env_instance_config,
                    llm_agent=llm_agent,
                    group_id=group_id,
                )
                trajectory.timing['sandbox/create'] = _sandbox_time
            print("✓ Rollout completed successfully")
        except EnvError as e:
            traceback.print_exc()
            print(f"Error during direct rollout: {e}")
            trajectory = Trajectory(
                gid=group_id,
                make_config=env_instance_config.env_make_config,
                reset_config=env_instance_config.env_reset_config,
                create_sandbox_args=env_instance_config.create_sandbox_args.model_dump(),
                meta_reward_config=env_instance_config.meta_reward_config.model_dump(),
            )
            trajectory.timing[f'error/{e.stage}'] = 1
            trajectory.error = traceback.format_exc()
    return trajectory


async def _rollout_single_pipeline_async(
    llm_engine_proxy_client,
    env_instance_config: PipelineEnvInstanceConfig,
    group_id=None,
    build_traj_data: bool = True,
):
    """Full-lifecycle rollout for direct-sandbox envs (no env_server).

    Creates the sandbox, constructs the env via env_factory, runs the rollout,
    and cleans up the sandbox.
    """
    client_args = env_instance_config.create_client_args.model_dump()
    async with AsyncSandboxClient(**client_args) as client:
        try:
            sandbox_args = env_instance_config.create_sandbox_args.model_dump()
            _start_time = time.time()
            async with await client.create_sandbox(**sandbox_args) as sandbox:
                print(f"✓ Sandbox created: {sandbox.sandbox_id}")
                _sandbox_time = time.time() - _start_time

                factory_fn = env_instance_config.load_env_factory()
                env = factory_fn(sandbox, **env_instance_config.env_factory_kwargs)
                trajectory = await _rollout_core_pipeline_async(
                    env=env,
                    llm_engine_proxy_client=llm_engine_proxy_client,
                    env_instance_config=env_instance_config,
                    group_id=group_id,
                    build_traj_data=build_traj_data,
                )
                trajectory.timing['sandbox/create'] = _sandbox_time
            print("✓ Rollout completed successfully")
        except EnvError as e:
            traceback.print_exc()
            print(f"Error during pipeline rollout: {e}")
            trajectory = Trajectory(
                gid=group_id,
                make_config=env_instance_config.env_run_config,
                reset_config=env_instance_config.env_run_config,
                create_sandbox_args=env_instance_config.create_sandbox_args.model_dump(),
                meta_reward_config=env_instance_config.meta_reward_config.model_dump(),
            )
            trajectory.timing[f'error/{e.stage}'] = 1
            trajectory.error = traceback.format_exc()
    return trajectory


async def _with_task_timeout(coro, timeout, env_config, group_id):
    """Wrap a rollout coro with a timeout; return an error Trajectory on timeout."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        print(f"[WARNING] rollout timed out after {timeout}s (gid={group_id})")
        if isinstance(env_config, PipelineEnvInstanceConfig):
            make_cfg = env_config.env_run_config
            reset_cfg = env_config.env_run_config
        else:
            make_cfg = env_config.env_make_config
            reset_cfg = getattr(env_config, 'env_reset_config', {})
        traj = Trajectory(
            gid=group_id,
            make_config=make_cfg,
            reset_config=reset_cfg,
            create_sandbox_args=env_config.create_sandbox_args.model_dump(),
        )
        traj.timing['error/rollout_maxtime_reached'] = 1
        traj.error = f"Task timed out after {timeout}s"
        return traj


async def rollout_async(
    llm_engines: list[AsyncOpenAIAPIEngine | vLLMEngineProxyClient],
    env_instance_configs: list[EnvInstanceConfig | DirectEnvInstanceConfig | PipelineEnvInstanceConfig],
    llm_agents: list[ReACTAgent],
    group_ids: list[str],
    show_progress: bool = False,
    per_task_timeout: Optional[float] = None,
    build_pipeline_traj_data: bool = True,
    max_concurrency: Optional[int] = None,
):
    assert len(env_instance_configs) == len(llm_agents) == len(group_ids), \
        f"Unequal length: {len(env_instance_configs)=}, {len(llm_agents)=}, {len(group_ids)=}"

    # Optional concurrency cap. Without it, ALL train_batch_size*group_size
    # trajectories fire at once — at large batch this storms the vLLM rollout
    # endpoint (mass httpx ConnectTimeout) and the k8s sandbox pool. The
    # semaphore gates how many trajectories are in flight; it is acquired
    # BEFORE the per-task timeout starts, so queued tasks don't burn their
    # budget while waiting.
    _sem = asyncio.Semaphore(max_concurrency) if (max_concurrency and max_concurrency > 0) else None

    async def _gated(coro):
        if _sem is None:
            return await coro
        async with _sem:
            return await coro

    if _sem is not None:
        print(f"rollout_async: capping concurrency at {max_concurrency} (of {len(group_ids)} trajectories)")

    _start_time = time.time()
    rollout_tasks = []
    for env_config, llm_agent, llm_engine, gid in zip(env_instance_configs, llm_agents, llm_engines, group_ids):
        if isinstance(env_config, PipelineEnvInstanceConfig):
            coro = _rollout_single_pipeline_async(
                llm_engine,
                env_config,
                group_id=gid,
                build_traj_data=build_pipeline_traj_data,
            )
        elif isinstance(env_config, DirectEnvInstanceConfig):
            coro = _rollout_single_direct_async(llm_engine, env_config, llm_agent, group_id=gid)
        else:
            coro = rollout_single_async(llm_engine, env_config, llm_agent, group_id=gid)
        if per_task_timeout is not None:
            # cancels the sandbox/rollout task. Very useful during training to avoid hanging/overlong trajs.
            # However, even if http requests are aborted, the ENGINE could still be running
            # So it is best to also call engine-side abort as well if this function is called during RL training
            # please checkout rollout_verl.py for an example
            coro = _with_task_timeout(coro, per_task_timeout, env_config, gid)
        rollout_tasks.append(asyncio.create_task(_gated(coro)))

    if show_progress:
        trajectories = await tqdm_asyncio.gather(*rollout_tasks)
    else:
        trajectories = await asyncio.gather(*rollout_tasks)
    n_non_empty = sum(1 for traj in trajectories if traj.data or traj.io_pairs)
    n_io_pairs = sum(len(traj.io_pairs) for traj in trajectories)
    n_traj_data_turns = sum(len(traj.data) for traj in trajectories)
    _elasped_time = time.time() - _start_time
    print(
        f"✓ {len(trajectories)} with {n_non_empty=} rollouts completed in {_elasped_time:.2f} seconds"
    )
    print(
        "[MEM] rollout_async "
        f"build_pipeline_traj_data={build_pipeline_traj_data} "
        f"io_pairs={n_io_pairs}; {n_traj_data_turns=}; bd=({build_pipeline_traj_data})",
        flush=True,
    )
    return trajectories


async def rollout_single_dummy_async(
    llm_engine,
    env_instance_config: dict,
    llm_agent: ReACTAgent,
    group_id = None
):
    timing_raw = {}
    trajectory = Trajectory(gid=group_id)

    raw_prompt = env_instance_config['raw_prompt']
    ## convert any image to url for LLM engine
    raw_prompt_copy = copy.deepcopy(raw_prompt)
    for turn in raw_prompt_copy:
        content = turn["content"]
        if isinstance(content, list):
            new_content = []
            for item in content:
                item_type = item['type']
                if item_type == 'text':
                    new_content.append(item)
                elif item_type == 'image':
                    item_data = item['image']
                    if isinstance(item_data, Image.Image):
                        image_base64 = pil_image_to_base64_str(item_data)
                        item_url = f"data:image/png;base64,{image_base64}"
                        new_content.append({
                            "type": "image_url",
                            "image_url": {"url": item_url}
                        })
                    else:
                        new_content.append(item)
                else:
                    raise ValueError(f"Unsupported content type: {item_type}")
            turn["content"] = new_content
        else:
            assert isinstance(content, str), \
                f"Expected content to be either str or list, got {type(content)}"
    ## end of conversion
            
    trajectory.add_turn({
        "observation": raw_prompt_copy,
        "info": env_instance_config,
    })

    engine_input = raw_prompt_copy
    with env_call_guard("agent/generate", timing_raw):
        gen_text, engine_output = await llm_engine.generate(engine_input)

    done = True
    from verl.utils.reward_score import default_compute_score
    reward = default_compute_score(
        env_instance_config['data_source'],
        gen_text,
        env_instance_config['reward_model']['ground_truth']
    )
    trajectory.add_io_pair(engine_input, gen_text, engine_output, reward=reward)
    trajectory.add_turn({
        "action": gen_text,
        "engine_output": engine_output,
    })
    trajectory.add_turn({
        "observation": 'DONE',
        "info": env_instance_config,
        "done": True,
        "reward": reward
    })
    trajectory.timing = timing_raw
    return trajectory


async def rollout_dummy_async(
    llm_engines: list[AsyncOpenAIAPIEngine],
    env_instance_configs: list[dict],
    llm_agents: list[ReACTAgent],
    group_ids: list[str]
):
    assert len(env_instance_configs) == len(llm_agents) == len(group_ids), \
        f"Unequal length: {len(env_instance_configs)=}, {len(llm_agents)=}, {len(group_ids)=}"

    _start_time = time.time()
    rollout_tasks = []
    for env_config, llm_agent, llm_engine, gid in zip(env_instance_configs, llm_agents, llm_engines, group_ids):
        task = asyncio.create_task(rollout_single_dummy_async(
            llm_engine, env_config, llm_agent, group_id=gid
        ))
        rollout_tasks.append(task)
    trajectories = await asyncio.gather(*rollout_tasks)
    n_non_empty = sum(1 for traj in trajectories if traj.data)
    _elasped_time = time.time() - _start_time
    print(f"✓ {len(trajectories)} with {n_non_empty=} rollouts completed in {_elasped_time:.2f} seconds")
    return trajectories
