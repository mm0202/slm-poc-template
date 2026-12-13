#!/usr/bin/env bash
set -euo pipefail

if id -u vscode >/dev/null 2>&1; then
    sudo chown -R vscode:vscode /home/vscode/.codex /home/vscode/.gemini /home/vscode/.cache || true
fi

HF_CACHE_TARGET="${HF_HOME:-/opt/hf_cache}"
if [ "$(id -u)" -eq 0 ]; then
    mkdir -p "${HF_CACHE_TARGET}"
elif [ ! -d "${HF_CACHE_TARGET}" ] || [ ! -w "${HF_CACHE_TARGET}" ]; then
    sudo mkdir -p "${HF_CACHE_TARGET}"
    sudo chown -R "$(id -u):$(id -g)" "${HF_CACHE_TARGET}" || true
fi

if [ "$(id -u)" -eq 0 ]; then
    mkdir -p /opt/optuna/artifacts
    chmod -R a+rwX /opt/optuna
else
    sudo mkdir -p /opt/optuna/artifacts
    sudo chmod -R a+rwX /opt/optuna
fi

if command -v git >/dev/null 2>&1; then
    if ! git config --global --get-all safe.directory 2>/dev/null | grep -qxF /workspace; then
        git config --global --add safe.directory /workspace
    fi
fi

if [ -f pyproject.toml ]; then
    if [ -e .venv ]; then
        venv_python_target="$(readlink .venv/bin/python 2>/dev/null || true)"
        if [ ! -w .venv ] || [[ "${venv_python_target}" == /root/* ]]; then
            if [ "$(id -u)" -eq 0 ]; then
                rm -rf .venv
            else
                sudo rm -rf .venv
            fi
        fi
    fi
    uv sync --extra dev --extra eval
else
    echo "DevContainer の準備が完了しました。README.md の手順に従い、make check で環境を確認してください。"
fi
