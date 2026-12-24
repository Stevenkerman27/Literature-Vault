# start-chrome.ps1 - start Chrome with the existing AIAA cookie profile and a
# localhost-only DevTools port, bypassing the system proxy so the direct
# campus IP (institutional subscription) is used.
#
# Usage:  .\start-chrome.ps1        then:  node download.js 10.2514/1.C038430
param(
  [int]$Port = 9222,
  [string]$Profile = 'D:\3D\Projects\web\chrome-profile',
  [string]$Chrome = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
)
$ErrorActionPreference = 'Stop'
try {
  $v = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/json/version" -TimeoutSec 2
  Write-Host "[ok] port $Port already listening"
  exit 0
} catch { }
if (-not (Test-Path $Chrome)) { Write-Error "chrome.exe not found: $Chrome"; exit 1 }
if (-not (Test-Path (Join-Path $Profile 'Default'))) { Write-Error "profile not found: $Profile"; exit 1 }
$args = @(
  "--remote-debugging-port=$Port",
  "--user-data-dir=$Profile",
  '--no-first-run',
  '--no-default-browser-check',
  '--no-proxy-server',
  'https://arc.aiaa.org/'
)
Start-Process -FilePath $Chrome -ArgumentList $args
for ($i = 0; $i -lt 30; $i++) {
  Start-Sleep -Milliseconds 800
  try {
    $v = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/json/version" -TimeoutSec 2
    Write-Host "[ok] Chrome ready on port $Port"
    Write-Host '[next] node download.js 10.2514/1.C038430'
    exit 0
  } catch { }
}
Write-Error "port $Port not listening. Close other Chrome windows using this profile and retry."
exit 1
