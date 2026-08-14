$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Test-Path "venv\Scripts\Activate.ps1") {
    . "venv\Scripts\Activate.ps1"
} elseif (Test-Path ".venv\Scripts\Activate.ps1") {
    . ".venv\Scripts\Activate.ps1"
}

python src/07_auto_settle.py --days-from 2
python src/05_bankroll.py
