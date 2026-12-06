#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python scripts/verify_data.py
export GIT_COMMIT=$(git rev-parse HEAD)
docker compose up --build --abort-on-container-exit --exit-code-from experiment
docker compose up -d mlflow
printf 'MLflow UI: http://localhost:5000\n'
