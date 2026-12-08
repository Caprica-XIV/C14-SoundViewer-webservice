# Compile C14-webservice.exe (dist\C14-webservice.exe).
# Prérequis : python -m venv .venv ; .venv\Scripts\python -m pip install -r requirements-dev.txt
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "venv introuvable : créer .venv et installer requirements-dev.txt" }

& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "tests en échec, compilation annulée" }

# --collect-data soundcard : fichiers *.py.h lus par soundcard au démarrage (backend de secours)
& $py -m PyInstaller --onefile --noconsole --clean --noconfirm --collect-data soundcard --name C14-webservice webservice.py
if ($LASTEXITCODE -ne 0) { throw "échec PyInstaller" }
Get-Item dist\C14-webservice.exe | Select-Object Name, @{n = "Mo"; e = { [math]::Round($_.Length / 1MB, 1) } }
