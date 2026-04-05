$venvPath = Join-Path $PSScriptRoot '.venv'
if (-not (Test-Path $venvPath)) {
    throw "Virtual environment not found at $venvPath"
}

$resolvedVenv = (Resolve-Path $venvPath).Path
$env:VIRTUAL_ENV = $resolvedVenv
$env:Path = "$resolvedVenv\Scripts;$env:Path"

Write-Host "Activated virtual environment: $resolvedVenv"
Write-Host "Python: $((Get-Command python).Source)"
