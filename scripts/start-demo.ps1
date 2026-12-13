$ErrorActionPreference = "Stop"
$temporary = $false
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    docker info --format '{{.OSType}}' | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Start Docker Desktop in Linux container mode first." }
    if (-not $env:KUBERAG_API_KEY) {
        $bytes = New-Object byte[] 32
        $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
        $env:KUBERAG_API_KEY = [Convert]::ToBase64String($bytes)
        Write-Host "Using a temporary shared key for this Compose run."
        $temporary = $true
    }
    docker compose config --quiet
    if ($LASTEXITCODE -ne 0) { throw "Check the Gemini and Qdrant settings in .env." }
    docker compose build
    if ($LASTEXITCODE -ne 0) { throw "Image build failed." }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    docker compose up --no-build -d --wait --wait-timeout 240
    if ($LASTEXITCODE -ne 0) { docker compose ps -a; throw "Containers did not become healthy." }
    Write-Host "Time to healthy (seconds)" $timer.Elapsed.TotalSeconds
    docker compose exec -T frontend python container_smoke.py
    if ($LASTEXITCODE -ne 0) { throw "Smoke test failed." }
    $ids = docker compose ps -q
    if ($ids) { docker stats --no-stream --format "{{.Name}} {{.MemUsage}}" $ids }
    Write-Host "Chat: http://localhost:18501   Health: http://localhost:18000/health"
} finally {
    if ($temporary) { Remove-Item Env:KUBERAG_API_KEY }
    Pop-Location
}
