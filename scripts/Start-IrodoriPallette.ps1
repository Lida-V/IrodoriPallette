# IrodoriPallette サーバー起動(モデルロード完了を待ってブラウザを開く)
$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
# 初回は config.example.json から config.json を作る(config.json は各自のローカル設定でGit管理外)
$ConfigPath = Join-Path $AppRoot "config.json"
if (-not (Test-Path $ConfigPath)) {
    Copy-Item (Join-Path $AppRoot "config.example.json") $ConfigPath
    Write-Host "config.json を config.example.json から作成しました。必要に応じて編集してください。"
}
$Config = Get-Content $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
$Python = Join-Path $Config.irodoriRepo ".venv\Scripts\python.exe"
$Port = if ($Config.port) { $Config.port } else { 7862 }
$RuntimeDir = Join-Path $AppRoot "runtime"
New-Item -ItemType Directory -Force $RuntimeDir | Out-Null
$PidFile = Join-Path $RuntimeDir "server.pid"
$StatusUrl = "http://127.0.0.1:$Port/api/status"

function Get-ServerPid {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) { return $conn.OwningProcess }
    return $null
}

function Get-EngineStatus {
    try { return Invoke-RestMethod $StatusUrl -TimeoutSec 2 } catch { return $null }
}

if (-not (Test-Path $Python)) {
    Write-Error "Irodori-TTSのvenvが見つかりません: $Python"
}

# 既にサーバーが応答している場合(前回の停止漏れを含む)は、そのまま使う
$Existing = Get-EngineStatus
if ($Existing) {
    $ServerPid = Get-ServerPid
    if ($ServerPid) { $ServerPid | Set-Content $PidFile }
    Write-Host "既に起動中です (PID $ServerPid)。ブラウザを開きます。"
    Start-Process "http://127.0.0.1:$Port"
    exit 0
}

$OutLog = Join-Path $RuntimeDir "server.log"
$ErrLog = Join-Path $RuntimeDir "server.err.log"
$Proc = Start-Process -FilePath $Python `
    -ArgumentList @("-m", "uvicorn", "main:app", "--app-dir", "`"$AppRoot\server`"", "--host", "127.0.0.1", "--port", "$Port") `
    -WorkingDirectory $AppRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog
Write-Host "サーバー起動 (起動PID $($Proc.Id))。モデルロードを待機中..."

$Ready = $false
$DeadChecks = 0
for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Seconds 1
    $Status = Get-EngineStatus
    if ($Status) {
        if ($Status.state -eq "ready") { $Ready = $true; break }
        if ($Status.state -eq "error") {
            Write-Warning "エンジンエラー: $($Status.detail)(ログ: $ErrLog)"
            break
        }
        Write-Host "  $($Status.detail)"
        $DeadChecks = 0
        continue
    }
    # 応答がない間は、待ち受けプロセスか起動プロセスのどちらかが生きていれば継続する
    $ServerPid = Get-ServerPid
    $LauncherAlive = [bool](Get-Process -Id $Proc.Id -ErrorAction SilentlyContinue)
    if ($ServerPid -or $LauncherAlive) {
        $DeadChecks = 0
    } else {
        $DeadChecks++
        if ($DeadChecks -ge 5) {
            Write-Warning "サーバープロセスが終了しました。ログを確認してください: $ErrLog"
            exit 1
        }
    }
}

# 実際に待ち受けているサーバーのPIDを記録する(venvの起動プロセスとは異なるため)
$ServerPid = Get-ServerPid
if ($ServerPid) { $ServerPid | Set-Content $PidFile } else { $Proc.Id | Set-Content $PidFile }

Start-Process "http://127.0.0.1:$Port"
if ($Ready) { Write-Host "準備完了 → http://127.0.0.1:$Port" }
else { Write-Host "ロード継続中のままブラウザを開きました → http://127.0.0.1:$Port" }
