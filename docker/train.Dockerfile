FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=${USER_UID}

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_TORCH_BACKEND=cu128 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    PATH="/home/${USERNAME}/.local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential curl ca-certificates sudo gnupg \
    && install -d /usr/share/postgresql-common/pgdg \
    && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
    && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt jammy-pgdg main" > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update && apt-get install -y --no-install-recommends postgresql-client-16 \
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

RUN groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && mkdir -p /home/${USERNAME}/.cache /home/${USERNAME}/.codex /home/${USERNAME}/.gemini /opt/hf_cache /opt/optuna/artifacts \
    && chown -R ${USERNAME}:${USERNAME} /home/${USERNAME} /opt/hf_cache /opt/optuna /opt/uv

USER ${USERNAME}