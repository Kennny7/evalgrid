# Build standalone Windows CLI executable & Scoop/Chocolatey zip archive
$ErrorActionPreference = "Stop"

$Version = "0.1.0"
uv run python scripts/build_executable.py

$SrcExe = Get-ChildItem -Path "dist" -Filter "evalgrid-*-windows.exe" | Select-Object -First 1
if (-not $SrcExe) {
    Write-Host "Expected Windows binary not found in dist/" -ForegroundColor Red
    exit 1
}

$OutExe = "dist\evalgrid.exe"
Copy-Item $SrcExe.FullName $OutExe -Force

$ZipPath = "dist\evalgrid-v$Version-windows-x64.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
Compress-Archive -Path $OutExe, "LICENSE", "README.md" -DestinationPath $ZipPath

$Hash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash
Write-Host "Built $OutExe and $ZipPath" -ForegroundColor Green
Write-Host "SHA256 ($ZipPath): $Hash"
