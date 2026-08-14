param(
    [string] $TaskName = "MoneyballTennisBetbotScheduler",
    [switch] $UseCurrentUser,
    [switch] $StartNow
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$schedulerLauncher = Join-Path $PSScriptRoot "run_scheduler.ps1"
if (-not (Test-Path $schedulerLauncher)) {
    throw "run_scheduler.ps1 not found at $schedulerLauncher"
}

$pwsh = (Get-Command powershell.exe -ErrorAction Stop).Source
$actionArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$schedulerLauncher`""
$action = New-ScheduledTaskAction -Execute $pwsh -Argument $actionArgs -WorkingDirectory $PSScriptRoot

$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew `
    -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Days 3650)

if ($UseCurrentUser) {
    $userId = "$env:USERDOMAIN\$env:USERNAME"
    $principal = New-ScheduledTaskPrincipal -UserId $userId -LogonType InteractiveToken -RunLevel Highest
    Write-Host "Installing task for current user: $userId"
} else {
    $principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
    Write-Host "Installing task as SYSTEM (recommended for unattended 24/7)."
}

$task = New-ScheduledTask -Action $action -Trigger $trigger -Principal $principal -Settings $settings
Register-ScheduledTask -TaskName $TaskName -InputObject $task -Force | Out-Null

Write-Host "Installed Scheduled Task: $TaskName"
Write-Host "Launcher: $schedulerLauncher"
Write-Host "Command: $pwsh $actionArgs"

if ($StartNow) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Task started."
}
