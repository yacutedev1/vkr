# Build standalone Windows onedir bundle for Sim Lab (PyInstaller + PyTorch CPU).
#
#   powershell -ExecutionPolicy Bypass -File scripts\build_sim_lab_windows_exe.ps1

[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
Set-Location $RepoRoot

Write-Host "[sim-lab] Repo: $RepoRoot"

function Find-Python {
    $candidates = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            $exe = & py -3 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { $candidates += $exe.Trim() }
        } catch {}
    }
    foreach ($name in @("python", "python3")) {
        if (Get-Command $name -ErrorAction SilentlyContinue) {
            try {
                $exe = & $name -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $exe) { $candidates += $exe.Trim() }
            } catch {}
        }
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) { return $c }
    }
    return $null
}

$Python = Find-Python
if (-not $Python) {
    Write-Error "Python 3.10+ not found."
}

Write-Host "[sim-lab] Using Python: $Python"
& $Python -c "import sys; assert sys.version_info >= (3, 10), sys.version"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$VenvDir = Join-Path $RepoRoot ".venv-build-simlab"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

if ($Clean -and (Test-Path $VenvDir)) {
    Write-Host "[sim-lab] Removing $VenvDir ..."
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path $VenvPy)) {
    Write-Host "[sim-lab] Creating build venv at .venv-build-simlab ..."
    & $Python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not $SkipInstall) {
    Write-Host "[sim-lab] Installing package (demo+ppo) + CPU torch + PyInstaller ..."
    & $VenvPy -m pip install -U pip wheel
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $VenvPy -m pip install --default-timeout=120 torch --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $VenvPy -m pip install --default-timeout=120 --index-url https://pypi.org/simple `
        ".[demo,ppo]" pyinstaller
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

foreach ($dir in @("build\sim_lab", "dist\sim_lab")) {
    $path = Join-Path $RepoRoot $dir
    if (Test-Path $path) {
        Write-Host "[sim-lab] Cleaning $path ..."
        Remove-Item -Recurse -Force $path
    }
}

$Spec = Join-Path $RepoRoot "packaging\sim_lab.spec"
Write-Host "[sim-lab] Running PyInstaller (onedir) ..."
& $VenvPy -m PyInstaller --noconfirm --clean $Spec
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Exe = Join-Path $RepoRoot "dist\sim_lab\sim_lab.exe"
if (-not (Test-Path $Exe)) {
    Write-Error "Expected output missing: $Exe"
}

$LaunchBat = Join-Path $RepoRoot "dist\Launch_Sim_Lab.bat"
@"
@echo off
rem Sim Lab (Ant + G1). Сначала распакуйте zip полностью.
rem 1) Launch_Sim_Lab.bat
rem 2) Вкладка Обучение -> Сценарий защиты
rem 3) G1 демо / Twin по необходимости
cd /d "%~dp0sim_lab"
if "%~1"=="" (
  echo Запуск Sim Lab...
  sim_lab.exe ui
) else (
  sim_lab.exe %*
)
if errorlevel 1 pause
"@ | Set-Content -Encoding ASCII $LaunchBat

Write-Host ""
Write-Host "[sim-lab] OK"
Write-Host "  EXE:      $Exe"
Write-Host "  Shortcut: $LaunchBat"
Write-Host ""
Write-Host "UI:"
Write-Host "  dist\sim_lab\sim_lab.exe ui"
Write-Host "  или: dist\Launch_Sim_Lab.bat"
Write-Host ""
Write-Host "CLI smoke:"
Write-Host "  dist\sim_lab\sim_lab.exe --help"
