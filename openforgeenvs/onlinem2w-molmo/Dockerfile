FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates \
    libnss3 libxss1 libasound2 libatk-bridge2.0-0 libgtk-3-0 libgbm1 \
    libxkbcommon0 libxcomposite1 libxrandr2 libxdamage1 libxfixes3 \
    libdrm2 libatspi2.0-0 fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# openforgerl package (orchestrator client + serialization helpers).
COPY pyproject.toml ./azure-modal/pyproject.toml
COPY openforgerl ./azure-modal/openforgerl
WORKDIR /app/azure-modal
RUN pip install --no-cache-dir -e .

# Env package itself.
WORKDIR /app
COPY openforgeenvs/onlinem2w-molmo/ ./env/
WORKDIR /app/env
RUN pip install --no-cache-dir -e .

# Make molmoweb's bare imports resolve as top-level modules.
ENV PYTHONPATH=/app/env:/app/env/molmoweb

# Pin the browser-use cloud viewport to a fixed size (1280x720) inside the sandbox.
# browser_env.py reads BROWSERUSE_PIN_VIEWPORT AT IMPORT (module-level global) and
# the sandbox-creation path has NO runtime env passthrough, so the trainer-side
# `export BROWSERUSE_PIN_VIEWPORT=1` never reaches this pod. Baking it into the image
# is the only way to make pinning take effect during training. Pinning caps every
# screenshot to the viewport (~900 vision tokens vs the unbounded full-window
# screenshots that overflow max_prompt_length). Override at build time with
# `--build-arg BROWSERUSE_PIN_VIEWPORT=0` if you ever need the old behavior.
ARG BROWSERUSE_PIN_VIEWPORT=1
ENV BROWSERUSE_PIN_VIEWPORT=${BROWSERUSE_PIN_VIEWPORT}

# Skip --with-deps: it tries to apt-get ttf-unifont/ttf-ubuntu-font-family which
# don't exist on Debian trixie (python:3.11-slim base). Our explicit apt-get
# above already covers chromium's runtime libs.
RUN python -m playwright install chromium

EXPOSE 9999
CMD ["python", "-m", "env_server"]
