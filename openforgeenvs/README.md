# Environment Customization Guide

This guide covers the **`DirectEnvInstanceConfig`** style (like
`onlinem2w-molmo`), where the engine's agent loop steps the env and the
container exposes a `reset`/`step` HTTP API. The simpler and more flexible
alternative is **`PipelineEnvInstanceConfig`** — a blackbox env that owns the
whole episode and only needs an `env.py` with a `create_env(sandbox)` factory
and a `run(**env_run_config)` method (see `claw_eval/e2e/codex/env_synth.py` or
`osworld/e2e/xvfb/env.py`); in that style none of the files below are needed.
Both modes are defined in `openforgerl/rollout_core.py`.

Prepare the following files

```bash
Dockerfile
build_push.sh
env_server.py # which likely involves changeing env.py, projection.py, and prompts.py
```

> Note: due to serialization issues (due to pickle), please use `numpy==1.26.4` in your environment. We are working on to remove version dependency issues due to pickle.


To test the APIs locally:
```
# by default (NO_PUSH=0) it will build and push the image to azure container registry
# to only build the image without pushing (e.g., do some local testing), set NO_PUSH=1
NO_PUSH=0 openforgeenvs/your_env/build_push.sh
# assuming the env_server is running at port 9999
docker run -p 9999:9999 --rm <xxxx>.azurecr.io/your_env-env:latest
```

Once your confortable:
```
openforgeenvs/your_env/build_push.sh
```


## Main Interfaces to Implement

Main types
```
session: dict, which contains current rollout metadata such as unique session id, pod name, etc.
    - *(required) session_id*: str, unique identifier for the current session/rollout. You can use uuid.uuid4() to generate a unique id for each rollout.
    - *(optional but recommended) start_time*: str, timestamp for when the rollout starts. You can use datetime.now() to get the current time.
    - *(optional but recommended) last_updated_time*: str, timestamp for when the session info was last updated. This can be useful for tracking session activity and debugging.

obs: np.ndarray or str

info: dict, which should contain at least the following keys:
    - *(required) actionable_text*: str, section of LLM's output text where actionable commands is found (e.g., usually its just the post-thinking text)
    - *(optional but recommended) prompts*: dict, default system/output instructions for the LLM about the environment. This will be required for ReACTAgent, but optional if you have your own agent implementations.
    - *(optional) raw_obs*: str, raw observation text (e.g., full terminal buffer). This is used to support custom agent designs that has its own observation processing logics

done: bool, whether the task is done

reward: float, reward for the current step. Usually -0.1 for every interminate step, and +10.0 for terminal step that successfully completes the task, but you can design your own reward function.
```

Main functional interfaces:
```python
def make -> tuple[session, obs, info]
def step -> tuple[session, obs, info, reward, done]
def reset() -> tuple[session, obs, info]
def close() -> session
```