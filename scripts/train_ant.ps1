param(
    [int]$Timesteps = 100000,
    [int]$Envs = 8,
    [string]$View = "",
    [int]$ViewEvery = 0,
    [string]$Out = "ant_train_out"
)

Set-Location $PSScriptRoot\..
python -m ant_train --timesteps $Timesteps --envs $Envs --out $Out `
    $(if ($View) { "--view" }) $View `
    $(if ($ViewEvery -gt 0) { "--view-every" }) $ViewEvery
Write-Host "curve: $Out\learning_curve.svg"