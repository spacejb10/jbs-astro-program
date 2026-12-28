# Installs a private Python 3.13 and the required packages inside this folder.
# Needs no administrator rights and changes nothing outside this folder, except that uv may be
# installed for the current user through winget when neither uv nor Python is present.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.runtime\python'
$env:UV_CACHE_DIR = Join-Path $root '.runtime\cache'
$env:UV_LINK_MODE = 'copy'

function Find-Uv {
    $local = Join-Path $root '.runtime\uv\Scripts\uv.exe'
    if (Test-Path -LiteralPath $local) { return $local }
    $command = Get-Command uv -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    return $null
}

function Assert-Success([string]$what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)." }
}

$uv = Find-Uv
if (-not $uv) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        Write-Host 'Preparing the installer...'
        & py -3 -m venv (Join-Path $root '.runtime\uv'); Assert-Success 'Creating the installer environment'
        & (Join-Path $root '.runtime\uv\Scripts\python.exe') -m pip install --quiet uv; Assert-Success 'Installing uv'
    } elseif (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host 'Installing uv (a small Python installer) with winget...'
        & winget install --id astral-sh.uv --exact --scope user --accept-source-agreements --accept-package-agreements
        Assert-Success 'Installing uv'
        $env:Path = [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + $env:Path
    }
    $uv = Find-Uv
}
if (-not $uv) { throw 'Could not find or install uv. Install it from https://docs.astral.sh/uv/ and run this again.' }

Write-Host 'Installing Python 3.13 for this application...'
& $uv python install 3.13 --no-bin; Assert-Success 'Installing Python'
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & $uv venv .venv --python 3.13 --python-preference only-managed; Assert-Success 'Creating the environment'
}
Write-Host 'Installing packages (about 750 MB in total)...'
& $uv pip install --python .venv\Scripts\python.exe -r requirements.txt; Assert-Success 'Installing packages'
& .venv\Scripts\python.exe -c 'import numpy, scipy, astropy, sep, PySide6, pyqtgraph'; Assert-Success 'Checking the installation'
Write-Host 'Setup finished.'
