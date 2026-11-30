# Creates a fresh Python 3.11 .venv for SHELF and installs everything it needs.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$pkgs = @("-r", "requirements.txt", "streamlit", "pytest", "nbformat")

if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "Using uv..."
    uv venv --clear --python 3.11 .venv
    uv pip install --python .venv\Scripts\python.exe @pkgs
} else {
    Write-Host "uv not found; using the Python launcher (py -3.11)..."
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3.11 -m venv --clear .venv }
    else { python -m venv --clear .venv }
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install @pkgs
}
.venv\Scripts\python.exe --version
Write-Host "SHELF environment ready."
