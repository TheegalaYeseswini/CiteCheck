$ErrorActionPreference = "Stop"
$root = "D:\CiteCheck"
$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) { throw "cloudflared is required. Install it from https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/" }
$server = Join-Path $root "tools\llama-cpp\bin\llama-server.exe"
$model = Join-Path $root "data\models\Qwen3-8B-Q4_K_M.gguf"
$cache = Join-Path $root "data\cache"
New-Item -ItemType Directory -Path $cache -Force | Out-Null
$keyPath = Join-Path $cache "render-llama-api-key.txt"
if (-not (Test-Path -LiteralPath $keyPath)) { $bytes=New-Object byte[] 32; $rng=[Security.Cryptography.RandomNumberGenerator]::Create(); $rng.GetBytes($bytes); $rng.Dispose(); [System.IO.File]::WriteAllText($keyPath, [BitConverter]::ToString($bytes).Replace("-","").ToLowerInvariant()) }
$key = (Get-Content -LiteralPath $keyPath -Raw).Trim()
$llamaLog = Join-Path $cache "render-llama-server.log"
$tunnelLog = Join-Path $cache "render-cloudflared.log"`n$tunnelErrLog = Join-Path $cache "render-cloudflared-error.log"
$serverProc = Start-Process -FilePath $server -ArgumentList @("-m",$model,"-ngl","99","-c","8192","--host","127.0.0.1","--port","18080","--api-key",$key,"--no-webui") -RedirectStandardOutput $llamaLog -WindowStyle Hidden -PassThru
$tunnelProc = $null
try {
  $ready = $false
  for ($i=0; $i -lt 180; $i++) {
    if ($serverProc.HasExited) { throw "llama-server stopped. Check data\cache\render-llama-server.log" }
    try { $null=Invoke-RestMethod "http://127.0.0.1:18080/health" -TimeoutSec 2; $ready=$true; break } catch { Start-Sleep -Seconds 1 }
  }
  if (-not $ready) { throw "llama-server did not become ready" }
  $tunnelProc=Start-Process -FilePath $cloudflared -ArgumentList @("tunnel","--url","http://127.0.0.1:18080","--no-autoupdate") -RedirectStandardOutput $tunnelLog -RedirectStandardError $tunnelErrLog -WindowStyle Hidden -PassThru
  $url=$null
  for ($i=0; $i -lt 90; $i++) {
    if ($tunnelProc.HasExited) { throw "cloudflared stopped. Check data\cache\render-cloudflared.log" }
    if (Test-Path -LiteralPath $tunnelLog) { $match=Select-String -Path @($tunnelLog,$tunnelErrLog) -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1; if($match){$url=$match.Matches[0].Value;break} }
    Start-Sleep -Seconds 1
  }
  if (-not $url) { throw "Tunnel URL was not found in the log. Check data\cache\render-cloudflared.log" }
  [System.IO.File]::WriteAllText((Join-Path $cache "render-llama-base-url.txt"),$url)
  Write-Host "Inference URL for Render: $url"
  Write-Host "API key is saved in data\cache\render-llama-api-key.txt. Add both values as Render environment secrets; do not share the key."
  Write-Host "Keep this window and your PC running while the public site is in use. Press Ctrl+C to stop both services."
  while (-not $serverProc.HasExited -and -not $tunnelProc.HasExited) { Start-Sleep -Seconds 3 }
} finally {
  if ($tunnelProc -and -not $tunnelProc.HasExited) { Stop-Process -Id $tunnelProc.Id -Force }
  if (-not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force }
}

