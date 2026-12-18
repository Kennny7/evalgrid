# Start EvalGrid FULL scalable Docker stack including Prometheus, Grafana, Langfuse, and ELK
$ErrorActionPreference = "Stop"

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker Desktop engine is not running. Start Docker Desktop first, then re-run this script." -ForegroundColor Red
    exit 1
}

Write-Host "Starting EvalGrid FULL stack (core + Prometheus + Grafana + Langfuse + Elasticsearch + Logstash + Kibana)..." -ForegroundColor Cyan
docker compose --profile full up -d --build

Write-Host ""
Write-Host "EvalGrid Full Stack URLs:" -ForegroundColor Green
Write-Host "  Angular Console UI : http://localhost:34200"
Write-Host "  FastAPI Swagger    : http://localhost:38000/docs"
Write-Host "  Grafana Dashboards : http://localhost:33001"
Write-Host "  Prometheus         : http://localhost:39090"
Write-Host "  Langfuse Traces    : http://localhost:33000"
Write-Host "  Kibana Logs        : http://localhost:35601"
Write-Host "  MinIO Console      : http://localhost:39001"
