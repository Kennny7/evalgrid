# Stop EvalGrid Docker Compose containers cleanly while keeping persistent volumes
$ErrorActionPreference = "Stop"
docker compose --profile full --profile gpu down
Write-Host "EvalGrid containers stopped. Persistent data volumes were preserved." -ForegroundColor Green
