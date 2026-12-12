FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_TORCH_BACKEND=cu128 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/root/.local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

RUN uv python install 3.12 \
    && uv venv /opt/venv-train --python 3.12 \
    && uv venv /opt/venv-eval --python 3.12

WORKDIR /workspace
COPY docker/requirements-train.in /tmp/requirements-train.in
COPY docker/requirements-eval.in /tmp/requirements-eval.in

RUN uv pip install --python /opt/venv-train/bin/python --no-cache --torch-backend=cu128 --index-strategy unsafe-best-match -r /tmp/requirements-train.in \
    && uv pip install --python /opt/venv-eval/bin/python --no-cache --torch-backend=cu128 --index-strategy unsafe-best-match -r /tmp/requirements-eval.in

COPY docker/requirements-hpo.in /tmp/requirements-hpo.in
RUN uv venv /opt/venv-hpo --python 3.12 \
    && uv pip install --python /opt/venv-hpo/bin/python --no-cache -r /tmp/requirements-hpo.in