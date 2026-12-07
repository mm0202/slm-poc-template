FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_TORCH_BACKEND=cu128 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/root/.local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

RUN uv python install 3.12 && uv venv /opt/venv --python 3.12

WORKDIR /workspace
COPY docker/requirements-eval.in /tmp/requirements-eval.in
RUN uv pip install --no-cache --torch-backend=cu128 --index-strategy unsafe-best-match -r /tmp/requirements-eval.in