# IrodoriPallette サーバー停止
$AppRoot = Split-Path -Parent $PSScriptRoot
$ConfigPath = Join-Path $AppRoot "config.json"
$Port = 7862
if (Test-Path $ConfigPath) {
    try {
        $Config = Get-Content $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($Config.port) { $Port = $Config.port }
    } catch { }
}
$PidFile = Join-Path $AppRoot "runtime\server.pid"
$TargetPids = @()
if (Test-Path $PidFile) {
    $FilePid = Get-Content $PidFile
    if ($FilePid) { $TargetPids += [int]$FilePid }
}
# PIDファイルと実際の待ち受けプロセスが食い違う場合に備え、ポートからも特定する
$conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($conn) { $TargetPids += $conn.OwningProcess }
$TargetPids = $TargetPids | Select-Object -Unique

$Stopped = $false
foreach ($TargetPid in $TargetPids) {
    $Proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if ($Proc) {
        Stop-Process -Id $TargetPid -Force
        Write-Host "停止しました (PID $TargetPid)"
        $Stopped = $true
    }
}
if (-not $Stopped) { Write-Host "起動中のサーバーはありません" }
Remove-Item $PidFile -ErrorAction SilentlyContinue
