param(
    [Parameter(Mandatory = $true)]
    [int]$Day,

    [Parameter(Mandatory = $true)]
    [string]$Port,

    [string]$Tag = "demo",

    [string]$HubUrl = "http://127.0.0.1:8000",

    [string]$A1Url = "http://127.0.0.1:8001"
)

$ErrorActionPreference = "Stop"
$ProjDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjDir

Write-Host "=== Team 02 Live Demo Check (Day $Day, Port $Port) ===" -ForegroundColor Cyan

# 1. Verify Assignment 1 battery server health
try {
    $a1 = Invoke-RestMethod -Uri "$A1Url/health" -TimeoutSec 5
    Write-Host "A1 server OK: $($a1 | ConvertTo-Json -Compress)" -ForegroundColor Green
} catch {
    Write-Error "Assignment 1 server unreachable at $A1Url/health. Start it first: cd edge_ai_assignment1; python -m uvicorn app.main:app --host 127.0.0.1 --port 8001"
}

# 2. Verify Hub health points to real Assignment 1 server (not mock)
try {
    $hub = Invoke-RestMethod -Uri "$HubUrl/health" -TimeoutSec 5
    Write-Host "Hub OK: $($hub | ConvertTo-Json -Compress)" -ForegroundColor Green
    if ($hub.a1 -ne $A1Url) {
        Write-Warning "Hub A1 backend is '$($hub.a1)' (expected '$A1Url')."
    }
} catch {
    Write-Error "Hub unreachable at $HubUrl/health. Start it first with A1_URL=$A1Url, A1_MOCK=0, HUB_LM=none."
}

# 3. Generate the instructor's unseen day if not already generated
$dayStr = if ($Day -eq 1) { "scene_02.npz" } else { "scene_02_day$Day.npz" }
if (-not (Test-Path $dayStr)) {
    Write-Host "Generating unseen Day $Day scene..." -ForegroundColor Yellow
    python door_scene.py --team 2 --day $Day
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 4. Run full 300 s real-time hardware demo with frozen FINAL_CONFIG.json settings
Write-Host "Running Day $Day with frozen PTQ8 SRAM+SIMD, circle_need=3, real A1 hub..." -ForegroundColor Cyan
python play_scene.py `
    --team 2 `
    --day $Day `
    --port $Port `
    --hub $HubUrl `
    --word-place sram `
    --gesture-place sram `
    --word-kernel simd `
    --gesture-kernel simd `
    --set word_hop=10 word_thr=0.8 word_need=2 word_cool=1.0 gest_hop=10 gest_thr=0.8 gest_need=2 circle_need=3 gest_cool=2.0 awake=6.0 `
    --tag $Tag `
    --note "Team 02 live demo run, frozen FINAL_CONFIG.json (PTQ8 SRAM+SIMD, circle_need=3)"
exit $LASTEXITCODE
