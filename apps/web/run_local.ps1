$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
$env:LLAMA_BASE_URL = "http://127.0.0.1:18080"
$env:BGE_MODEL_PATH = Join-Path $root "data\cache\huggingface\hub\models--BAAI--bge-small-en-v1.5\snapshots\21761068410549f68530088eff9e528c8ef0d0b3"
$env:CITECHECK_USE_EMBEDDINGS = "true"
$server = Join-Path $root "tools\llama-cpp\bin\llama-server.exe"
$model = Join-Path $root "data\models\Qwen3-8B-Q4_K_M.gguf"
$log = Join-Path $root "data\cache\web-llama-server.log"
if (!(Test-Path $server)) { throw "llama-server.exe was not found at $server. Follow the README setup instructions." }
if (!(Test-Path $model)) { throw "Qwen model was not found at $model. Follow the README setup instructions." }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $log) | Out-Null
$proc = Start-Process -FilePath $server -ArgumentList @("-m",$model,"-ngl","99","-c","8192","--host","127.0.0.1","--port","18080","--no-webui") -RedirectStandardOutput $log -WindowStyle Hidden -PassThru
try {
  $ready = $false
  for ($i = 0; $i -lt 180; $i++) {
    if ($proc.HasExited) { throw "llama-server exited. See data\cache\web-llama-server.log" }
    try { $null = Invoke-RestMethod "http://127.0.0.1:18080/health" -TimeoutSec 2; $ready = $true; break } catch { Start-Sleep -Seconds 1 }
  }
  if (-not $ready) { throw "llama-server did not become ready" }
  Write-Host "CiteCheck is running at http://127.0.0.1:8000. Press Ctrl+C to stop."
  & (Join-Path $root ".venv\Scripts\python.exe") -m uvicorn apps.web.main:app --host 127.0.0.1 --port 8000 --workers 1
} finally {
  if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id }
}
