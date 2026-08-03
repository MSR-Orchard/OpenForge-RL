FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    faketime \
    file \
    git \
    jq \
    less \
    lsof \
    netcat-openbsd \
    procps \
    ripgrep \
    sqlite3 \
    unzip \
    zip \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
    beautifulsoup4 \
    fastapi \
    httpx \
    lxml \
    matplotlib \
    numpy \
    pandas \
    pillow \
    pydantic \
    pytest \
    pyyaml \
    requests \
    uv \
    uvicorn

RUN mkdir -p /app
WORKDIR /app

# install nvm & Codex CLI with Responses API support
SHELL ["/bin/bash", "-c"]
ENV NVM_DIR="/root/.nvm"

RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.5/install.sh | bash \
    && source "$NVM_DIR/nvm.sh" \
    && nvm install v24.16.0 \
    && nvm use v24.16.0 \
    && npm install -g @openai/codex@0.139.0


ENV PATH="/root/.local/bin:${PATH}"
CMD ["sleep", "infinity"]
