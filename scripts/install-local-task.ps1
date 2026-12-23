# Register an opt-in task for the CURRENT user's interactive Windows logon.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Run,
    [ValidateRange(1024,65535)][int]$DbPort = 5434,
    [switch]$StartNow,
    [switch]$Replace
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Existing lock-compatible Python virtual environment required.' }
$runPath = (Resolve-Path -LiteralPath $Run).Path
if (!(Test-Path -LiteralPath (Join-Path $runPath 'range_report.json'))) { throw 'Select the original Phase 7.5 run.' }
$name = 'QuantIntel Local Research'
$existing = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
if ($existing -and ($existing.State -eq 'Running' -or !$Replace)) {
    throw 'Task exists. Stop it first and explicitly use -Replace.'
}
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$arguments = '-m quantintel.local_supervisor --run "' + $runPath + '" --db-port ' + $DbPort
$action = New-ScheduledTaskAction -Execute $python -Argument $arguments -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Starts the original QuantIntel research collector, dashboard and operations monitor at user logon.' -Force:$Replace | Out-Null
Write-Host "Registered $name for $user. Docker Desktop must be available in this user session."
if ($StartNow) { Start-ScheduledTask -TaskName $name }
