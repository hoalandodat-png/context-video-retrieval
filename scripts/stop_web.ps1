# Dừng đúng tiến trình Uvicorn của dự án chạy ngầm trên Windows.
[CmdletBinding(SupportsShouldProcess)]
param([ValidateRange(1, 65535)][int]$Port = 8000)

$ErrorActionPreference = 'Stop'
$venvPython = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe')).Path
$listener = Get-NetTCPConnection -State Listen -LocalAddress '127.0.0.1' -LocalPort $Port -ErrorAction SilentlyContinue
if (-not $listener) {
    Write-Output "No local server listening on port $Port."
    return
}

$server = Get-CimInstance -ClassName Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
$launcher = Get-CimInstance -ClassName Win32_Process -Filter "ProcessId = $($server.ParentProcessId)"
$command = "\s-m\s+uvicorn\s+sir\.api:app\s+--host\s+127\.0\.0\.1\s+--port\s+$Port\s*$"
if ($server.Name -ne 'python.exe' -or $server.CommandLine -notmatch $command -or
    ($server.ExecutablePath -ne $venvPython -and
     ($launcher.ExecutablePath -ne $venvPython -or $launcher.CommandLine -notmatch $command))) {
    throw "Port $Port is not owned by this project's Uvicorn server."
}

if ($PSCmdlet.ShouldProcess("Scene Intelligence Retrieval (PID $($server.ProcessId), port $Port)", "Stop")) {
    Stop-Process -Id $server.ProcessId
    Write-Output "Stopped Scene Intelligence Retrieval on port $Port."
}
