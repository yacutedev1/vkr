# Build standalone Windows onedir bundle for g1_demo (PyInstaller).
# One command → dist\g1_demo\g1_demo.exe (+ dist\Launch_G1_Demo.bat).
#
# Prerequisites (builder machine only — end users do NOT need Python):
#   - Windows 10/11 x64
#   - Python 3.10+ on PATH (py launcher or python)
#   - Visual C++ redistributable usually already present; MuJoCo wheel bundles its DLLs
#
# Usage (from repo root or any cwd):
#   powershell -ExecutionPolicy Bypass -File scripts\build_windows_exe.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\build_windows_exe.ps1 -Clean

[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
Set-Location $RepoRoot

Write-Host "[g1-demo] Repo: $RepoRoot"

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
    Write-Error "Python 3.10+ not found. Install from https://www.python.org/downloads/ and re-run."
}

Write-Host "[g1-demo] Using Python: $Python"
& $Python -c "import sys; assert sys.version_info >= (3, 10), sys.version"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$VenvDir = Join-Path $RepoRoot ".venv-build"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

if ($Clean -and (Test-Path $VenvDir)) {
    Write-Host "[g1-demo] Removing $VenvDir ..."
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path $VenvPy)) {
    Write-Host "[g1-demo] Creating build venv at .venv-build ..."
    & $Python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not $SkipInstall) {
    Write-Host "[g1-demo] Installing package + PyInstaller into build venv ..."
    & $VenvPy -m pip install -U pip wheel
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    # Non-editable install so package data (MJCF/STL) lands in site-packages.
    & $VenvPy -m pip install ".[demo]" pyinstaller
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

foreach ($dir in @("build", "dist\g1_demo")) {
    $path = Join-Path $RepoRoot $dir
    if (Test-Path $path) {
        Write-Host "[g1-demo] Cleaning $path ..."
        Remove-Item -Recurse -Force $path
    }
}

$Spec = Join-Path $RepoRoot "packaging\g1_demo.spec"
Write-Host "[g1-demo] Running PyInstaller (onedir) ..."
& $VenvPy -m PyInstaller --noconfirm --clean $Spec
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Exe = Join-Path $RepoRoot "dist\g1_demo\g1_demo.exe"
if (-not (Test-Path $Exe)) {
    Write-Error "Expected output missing: $Exe"
}

$LaunchBat = Join-Path $RepoRoot "dist\Launch_G1_Demo.bat"
@"
@echo off
rem Double-click shortcut for the standalone G1 demo (no Python required).
rem IMPORTANT: Extract the zip first. Do NOT run from inside the .zip in Explorer.
rem Важно: сначала распакуйте архив. Не запускайте exe изнутри .zip в проводнике.
cd /d "%~dp0g1_demo"
start "" "g1_demo.exe" %*
"@ | Set-Content -Encoding ASCII $LaunchBat

Write-Host ""
Write-Host "[g1-demo] OK"
Write-Host "  EXE:     $Exe"
Write-Host "  Shortcut:$LaunchBat"
Write-Host ""
Write-Host "Smoke-test (headless):"
Write-Host "  dist\g1_demo\g1_demo.exe --mode snapshot -o dist\smoke.png"
Write-Host ""
Write-Host "Distribute to colleagues: zip the whole dist\g1_demo folder"
Write-Host "  (+ optional Launch_G1_Demo.bat). Recipients need no Python."
Write-Host "  Recipients must EXTRACT the zip before running (not from inside Explorer zip view)."
