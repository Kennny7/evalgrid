# Start EvalGrid core scalable Docker stack (Windows PowerShell)
$ErrorActionPreference = "Stop"

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker Desktop engine is not running. Start Docker Desktop first, then re-run this script." -ForegroundColor Red
    exit 1
}

Write-Host "Starting EvalGrid core stack (TimescaleDB, PgBouncer, YugabyteDB, Redis Streams, MinIO, etcd, Milvus, API, Worker, Angular UI)..." -ForegroundColor Cyan
docker compose up -d --build

Write-Host ""
Write-Host "EvalGrid Core Stack URLs:" -ForegroundColor Green
Write-Host "  Angular Console UI : http://localhost:34200"
Write-Host "  FastAPI Swagger    : http://localhost:38000/docs"
Write-Host "  MinIO Console      : http://localhost:39001"
Write-Host "  YugabyteDB UI      : http://localhost:37000"
Write-Host "  Milvus Metrics     : http://localhost:39091/healthz"
