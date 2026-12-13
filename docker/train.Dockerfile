FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=${USER_UID}
ARG TRAIN_REQ_FILE=docker/requirements-train.in
ARG EVAL_REQ_FILE=docker/requirements-eval.in
ARG HPO_REQ_FILE=docker/requirements-hpo.in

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
    && uv venv /opt/venv-eval --python 3.12 \
    && uv venv /opt/venv-hpo --python 3.12

WORKDIR /workspace

COPY ${TRAIN_REQ_FILE} /tmp/requirements-train.txt
RUN uv pip install --python /opt/venv-train/bin/python --no-cache -r /tmp/requirements-train.txt \
    && rm -f /tmp/requirements-train.txt

COPY ${EVAL_REQ_FILE} /tmp/requirements-eval.txt
RUN uv pip install --python /opt/venv-eval/bin/python --no-cache -r /tmp/requirements-eval.txt \
    && rm -f /tmp/requirements-eval.txt

COPY ${HPO_REQ_FILE} /tmp/requirements-hpo.txt
RUN uv pip install --python /opt/venv-hpo/bin/python --no-cache -r /tmp/requirements-hpo.txt \
    && rm -f /tmp/requirements-hpo.txt

RUN groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && mkdir -p /home/${USERNAME}/.cache /home/${USERNAME}/.codex /home/${USERNAME}/.gemini /opt/hf_cache /opt/optuna/artifacts \
    && chown -R ${USERNAME}:${USERNAME} /home/${USERNAME} /opt/hf_cache /opt/optuna /opt/uv

USER ${USERNAME}
