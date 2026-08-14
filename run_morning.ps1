$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Test-Path "venv\Scripts\Activate.ps1") {
    . "venv\Scripts\Activate.ps1"
} elseif (Test-Path ".venv\Scripts\Activate.ps1") {
    . ".venv\Scripts\Activate.ps1"
}

# Settle overnight matches first (midnight spillover handling)
python src/07_auto_settle.py
python src/05_bankroll.py

python src/01_data_pull.py
python src/02_features.py
python src/03_train.py --weekly
python src/06_backtest.py
python src/04_predict_value.py
python src/05_bankroll.py
