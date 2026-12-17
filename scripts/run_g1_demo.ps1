# Double-click / PowerShell launcher for the G1 visual demo on Windows.
# Creates .venv next to the repo root on first run and installs .[demo] when needed.
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "[g1-demo] Repo: $RepoRoot"

function Find-BootstrapPython {
    $candidates = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            $exe = & py -3 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { $candidates += $exe.Trim() }
        } catch { }
    }
    foreach ($name in @("python", "python3")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { $candidates += $cmd.Source }
    }
    foreach ($exe in $candidates) {
        if ($exe -and (Test-Path $exe)) { return $exe }
    }
    return $null
}

if (-not (Test-Path $VenvPy)) {
    Write-Host "[g1-demo] Creating virtualenv at .venv ..."
    $bootstrap = Find-BootstrapPython
    if (-not $bootstrap) {
        Write-Error "[g1-demo] Python 3.10+ not found. Install from https://www.python.org/downloads/ and enable PATH, then re-run."
    }
    Write-Host "[g1-demo] Using Python: $bootstrap"
    & $bootstrap -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "[g1-demo] failed to create .venv" }
}

if (-not (Test-Path $VenvPy)) {
    throw "[g1-demo] missing $VenvPy"
}

Write-Host "[g1-demo] Checking package install ..."
& $VenvPy -c "import g1_demo, dearpygui" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[g1-demo] Installing editable package with demo extras ..."
    & $VenvPy -m pip install -U pip
    if ($LASTEXITCODE -ne 0) { throw "[g1-demo] pip upgrade failed" }
    & $VenvPy -m pip install -e ".[demo]"
    if ($LASTEXITCODE -ne 0) { throw "[g1-demo] pip install -e `".[demo]`" failed" }
}

Write-Host "[g1-demo] Starting demo ..."
& $VenvPy -m g1_demo @args
exit $LASTEXITCODE
