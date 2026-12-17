# Run scripts/20_publish_forecast.py every evening. Run this file once:
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_forecast.ps1
# To stop it:
#   Unregister-ScheduledTask -TaskName "Mumbai PM2.5 forecast"
#
# 19:17 is after the forecast's 19:00 issue time. 21:47 is a second try, which
# stops at once if the first one worked. If the laptop was off or asleep, the
# run starts when it is next on.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\pythonw.exe"
$script = Join-Path $root "scripts\20_publish_forecast.py"
if (-not (Test-Path $python)) { throw "Not found: $python" }

$action = New-ScheduledTaskAction -Execute $python -Argument "`"$script`"" -WorkingDirectory $root
$triggers = @(
    (New-ScheduledTaskTrigger -Daily -At "19:17"),
    (New-ScheduledTaskTrigger -Daily -At "21:47")
)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -RunOnlyIfNetworkAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName "Mumbai PM2.5 forecast" -Action $action -Trigger $triggers `
    -Settings $settings -Description "Publishes tomorrow's citywide PM2.5 forecast." -Force | Out-Null
Get-ScheduledTask -TaskName "Mumbai PM2.5 forecast" | Get-ScheduledTaskInfo |
    Select-Object TaskName, NextRunTime
