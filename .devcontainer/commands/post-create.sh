#!/usr/bin/env bash
set -euo pipefail

if id -u vscode >/dev/null 2>&1; then
    sudo chown -R vscode:vscode /home/vscode/.codex /home/vscode/.gemini /home/vscode/.cache || true
fi

if [ "$(id -u)" -eq 0 ]; then
    mkdir -p /opt/optuna/artifacts
    chmod -R a+rwX /opt/optuna
else
    sudo mkdir -p /opt/optuna/artifacts
    sudo chmod -R a+rwX /opt/optuna
fi

if [ -f pyproject.toml ]; then
    uv sync --extra dev --extra eval
else
    echo "DevContainer ready. Hand DESIGN.md to the coding agent."
fi
