FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=${USER_UID}

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_TORCH_BACKEND=cu128 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/home/${USERNAME}/.local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

RUN uv python install 3.12 && uv venv /opt/venv --python 3.12

WORKDIR /workspace
COPY docker/requirements-eval.in /tmp/requirements-eval.in
RUN uv pip install --no-cache --torch-backend=cu128 --index-strategy unsafe-best-match -r /tmp/requirements-eval.in

RUN groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
    && mkdir -p /home/${USERNAME}/.cache /opt/hf_cache /opt/optuna/artifacts \
    && chown -R ${USERNAME}:${USERNAME} /home/${USERNAME} /opt/hf_cache /opt/optuna /opt/uv

USER ${USERNAME}