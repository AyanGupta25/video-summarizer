$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Set up the virtual environment first. See README.md.'
}
& $projectPython -m streamlit run app/main.py --server.address 127.0.0.1 --server.port 8503 --browser.gatherUsageStats false
exit $LASTEXITCODE
