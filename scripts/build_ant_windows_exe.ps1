# Build standalone Windows onedir bundle for ant_train (PyInstaller + PyTorch CPU).
#
#   powershell -ExecutionPolicy Bypass -File scripts\build_ant_windows_exe.ps1

[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
Set-Location $RepoRoot

Write-Host "[ant-train] Repo: $RepoRoot"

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

Write-Host "[ant-train] Using Python: $Python"
& $Python -c "import sys; assert sys.version_info >= (3, 10), sys.version"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$VenvDir = Join-Path $RepoRoot ".venv-build-ant"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

if ($Clean -and (Test-Path $VenvDir)) {
    Write-Host "[ant-train] Removing $VenvDir ..."
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path $VenvPy)) {
    Write-Host "[ant-train] Creating build venv at .venv-build-ant ..."
    & $Python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not $SkipInstall) {
    Write-Host "[ant-train] Installing package (ppo) + CPU torch + PyInstaller ..."
    & $VenvPy -m pip install -U pip wheel
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $VenvPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    # Non-editable so ant_assets/ant.xml lands in site-packages for PyInstaller.
    & $VenvPy -m pip install ".[ppo]" pyinstaller
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

foreach ($dir in @("build\ant_train", "dist\ant_train")) {
    $path = Join-Path $RepoRoot $dir
    if (Test-Path $path) {
        Write-Host "[ant-train] Cleaning $path ..."
        Remove-Item -Recurse -Force $path
    }
}

$Spec = Join-Path $RepoRoot "packaging\ant_train.spec"
Write-Host "[ant-train] Running PyInstaller (onedir) ..."
& $VenvPy -m PyInstaller --noconfirm --clean $Spec
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Exe = Join-Path $RepoRoot "dist\ant_train\ant_train.exe"
if (-not (Test-Path $Exe)) {
    Write-Error "Expected output missing: $Exe"
}

$LaunchBat = Join-Path $RepoRoot "dist\Launch_Ant_Train.bat"
@"
@echo off
rem Ant PPO (без Python). Сначала распакуйте zip полностью.
cd /d "%~dp0ant_train"
if "%~1"=="" (
  echo Запуск demo: короткое обучение + MuJoCo viewer...
  ant_train.exe --demo
) else (
  ant_train.exe %*
)
if errorlevel 1 pause
"@ | Set-Content -Encoding ASCII $LaunchBat

$DemoBat = Join-Path $RepoRoot "dist\Run_Ant_Demo.bat"
@"
@echo off
cd /d "%~dp0ant_train"
ant_train.exe --demo
if errorlevel 1 pause
"@ | Set-Content -Encoding ASCII $DemoBat

Write-Host ""
Write-Host "[ant-train] OK"
Write-Host "  EXE:      $Exe"
Write-Host "  Shortcut: $LaunchBat"
Write-Host ""
Write-Host "Headless smoke:"
Write-Host "  dist\ant_train\ant_train.exe --timesteps 512 --envs 1 --steps-per-rollout 32 --out dist\ant_smoke_out"
Write-Host ""
Write-Host "Viewer (после обучения):"
Write-Host "  dist\ant_train\ant_train.exe --watch dist\ant_smoke_out\ant_ppo.pt"