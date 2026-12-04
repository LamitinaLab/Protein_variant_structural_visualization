$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.python'
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.cache/uv'
uv python install 3.12 --no-bin
if ($LASTEXITCODE -ne 0) { throw 'Workspace Python installation failed.' }
uv venv --python 3.12 .venv
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& .venv/Scripts/python.exe -m ipykernel install --prefix .venv --name protein-variants --display-name 'Protein variants (.venv Python 3.12)'
if ($LASTEXITCODE -ne 0) { throw 'Kernel registration failed.' }
