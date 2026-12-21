# Эксперименты для ВКР: бенчмарки + avoid_obstacles DR train (один ПК).
# Запуск: powershell -ExecutionPolicy Bypass -File scripts\run_vkr_experiments.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$out = "thesis_out"
New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Host "=== benchmark stand_balance ==="
python -m g1_env.cli --task stand_balance --steps 100 --envs 2,4 `
  -o "$out\benchmark_stand.json"

Write-Host "=== benchmark avoid_obstacles (props DR via seed) ==="
python -m g1_env.cli --task avoid_obstacles --steps 80 --envs 2,4 `
  -o "$out\benchmark_avoid.json"

Write-Host "=== SVG plots ==="
python -m g1_env.plot_runner "$out"

Write-Host "=== distributed train avoid_obstacles + DR ==="
python -m g1_orchestrate local -m "docs\jobs\job_avoid_obstacles_dr.json"

Write-Host "Done. Artifacts in $out and orchestrate_out_avoid/"