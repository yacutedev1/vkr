# Smoke по docs/ROADMAP.md (фаза B)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "=== roadmap_smoke job ==="
python -m sim_runtime job docs/jobs/roadmap_smoke.json

Write-Host "=== HTML report ==="
python -m sim_runtime report --out reports

Write-Host "Open reports\index.html"