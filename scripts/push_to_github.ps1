# Push this project to GitHub (run after: gh auth login)
$ErrorActionPreference = "Stop"
$Gh = "$env:LOCALAPPDATA\gh-cli\bin\gh.exe"
if (-not (Test-Path $Gh)) { $Gh = "gh" }

Set-Location $PSScriptRoot\..

& $Gh auth status
if ($LASTEXITCODE -ne 0) {
    Write-Host "Run first: gh auth login"
    exit 1
}

$repoName = "biomedical-spectral-fingerprint-engine"
& $Gh repo create $repoName --public --source=. --remote=origin --push --description "Raman spectral fingerprint engine for pathogen and water-quality classification"

Write-Host "Done. View at:"
& $Gh repo view --web
