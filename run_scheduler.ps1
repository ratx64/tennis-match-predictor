param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $SchedulerArgs
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Test-Path "venv\Scripts\Activate.ps1") {
    . "venv\Scripts\Activate.ps1"
} elseif (Test-Path ".venv\Scripts\Activate.ps1") {
    . ".venv\Scripts\Activate.ps1"
}

if (-not (Test-Path "logs")) {
    New-Item -ItemType Directory -Path "logs" | Out-Null
}

$stamp = Get-Date -Format "yyyyMMdd"
$logFile = "logs\scheduler_launcher_$stamp.log"

$baseDelay = 15
$maxDelay = 300
$failureCount = 0

while ($true) {
    $now = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$now] starting scheduler with args: $($SchedulerArgs -join ' ')" | Tee-Object -FilePath $logFile -Append

    python src/08_scheduler.py @SchedulerArgs 2>&1 | Tee-Object -FilePath $logFile -Append
    $exitCode = $LASTEXITCODE

    $now = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    if ($exitCode -eq 0) {
        $failureCount = 0
        $delay = $baseDelay
        "[$now] scheduler exited cleanly (code=0); restarting in ${delay}s" | Tee-Object -FilePath $logFile -Append
    } else {
        $failureCount += 1
        $exp = [Math]::Min($failureCount - 1, 4)
        $delay = [int][Math]::Min($maxDelay, $baseDelay * [Math]::Pow(2, $exp))
        "[$now] scheduler exited with code=$exitCode; restart #$failureCount in ${delay}s" | Tee-Object -FilePath $logFile -Append
    }

    Start-Sleep -Seconds $delay
}
