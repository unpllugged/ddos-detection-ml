$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/verify_data.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$env:GIT_COMMIT = (git rev-parse HEAD)
docker compose up --build --abort-on-container-exit --exit-code-from experiment
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
docker compose up -d mlflow
Write-Host 'MLflow UI: http://localhost:5000'
