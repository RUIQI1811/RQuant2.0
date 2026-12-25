<#
Keeps the training PC working on its own: starts the job runner (job_queue.py) whenever this user is signed in, which
also reopens the Claude desktop app, and turns sleep off on mains power. Needs no administrator rights. Safe to run
again. See docs/job-queue.md.

  powershell -ExecutionPolicy Bypass -File scripts\ops\install_windows.ps1 [-Python <python.exe>] [-Uninstall]
#>
param(
    [string]$Python = "$env:USERPROFILE\miniconda3\envs\rquant\python.exe",
    [string]$TaskName = 'RQuant job runner',
    [switch]$Uninstall
)
$ErrorActionPreference = 'Stop'

if ($Uninstall) {
    # Jobs that are running finish; nothing new starts. Sleep stays off: change it in Windows Settings > Power.
    Stop-ScheduledTask -TaskName $TaskName
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Removed the task '$TaskName'"
    return
}

if ($PSScriptRoot -like '*\.claude\worktrees\*') { throw 'Run this from the main checkout: worktrees get deleted.' }
$pythonw = Join-Path (Split-Path $Python) 'pythonw.exe'   # no console window
if (-not (Test-Path $pythonw)) { throw "Not found: $pythonw (pass -Python)" }
$script = Join-Path $PSScriptRoot 'job_queue.py'

# Every 5 minutes, and ignored while the runner is alive: that covers sign-in, crashes and reboots with one trigger.
# (A logon trigger would need administrator rights.)
$action = New-ScheduledTaskAction -Execute $pythonw -Argument "`"$script`" run" -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 5)
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -Priority 5   # 7, the default, slows disk I/O
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName

Write-Output 'Sleep settings before the change (0x0 = never):'
powercfg /query SCHEME_CURRENT SUB_SLEEP | Select-String 'STANDBYIDLE|HIBERNATEIDLE|0x[0-9a-f]{8}$'
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0

Write-Output "Installed the task '$TaskName'"
