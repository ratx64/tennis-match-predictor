$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Test-Path "venv\Scripts\Activate.ps1") {
    . "venv\Scripts\Activate.ps1"
} elseif (Test-Path ".venv\Scripts\Activate.ps1") {
    . ".venv\Scripts\Activate.ps1"
}

python src/01_data_pull.py
python src/02_features.py
python src/03_train.py --weekly
python src/04_predict_value.py
python src/05_bankroll.py

if (Test-Path "todays_bets.csv") {
    Get-Content todays_bets.csv
} else {
    Write-Host "todays_bets.csv not found"
}
