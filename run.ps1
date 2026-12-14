
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$Python = Join-Path $PSScriptRoot "venv\Scripts\python.exe"

$Backend = $null
$Frontend = $null

try {

    if (!(Test-Path $Python)) {
        throw "Python virtual environment not found."
    }

    if (!(Test-Path ".env")) {
        throw ".env file not found."
    }

    if (!(Test-Path "data\knowledge.db")) {
        throw "Knowledge database not found."
    }

    foreach ($Port in @(8001, 8501)) {

        $Listener = Get-NetTCPConnection `
            -LocalPort $Port `
            -State Listen `
            -ErrorAction SilentlyContinue

        if ($Listener) {
            throw "Port $Port is already in use. Stop the existing server first."
        }
    }

    Write-Host "Starting AI Tech Consultant..." -ForegroundColor Cyan

    $Backend = Start-Process `
        -FilePath $Python `
        -ArgumentList @(
            "-m", "uvicorn", "api:app",
            "--host", "127.0.0.1",
            "--port", "8001"
        ) `
        -PassThru `
        -NoNewWindow

    Write-Host "Checking Knowledge Brain..."

    $Ready = $false

    for ($i = 0; $i -lt 60; $i++) {

        $Backend.Refresh()

        if ($Backend.HasExited) {
            throw "Knowledge Brain exited unexpectedly."
        }

        try {

            $Health = Invoke-RestMethod `
                -Uri "http://127.0.0.1:8001/health" `
                -TimeoutSec 2

            if ($Health.status -eq "healthy") {
                $Ready = $true
                break
            }

        } catch {
            Start-Sleep -Seconds 1
        }
    }

    if (!$Ready) {
        throw "Knowledge Brain failed to become ready."
    }

    Write-Host "Knowledge Brain ready." -ForegroundColor Green

    $Frontend = Start-Process `
        -FilePath $Python `
        -ArgumentList @(
            "-m", "streamlit", "run", "app.py",
            "--server.address", "127.0.0.1",
            "--server.port", "8501",
            "--server.headless", "true"
        ) `
        -PassThru `
        -NoNewWindow

    Start-Sleep -Seconds 3

    Start-Process "http://127.0.0.1:8501"

    Write-Host ""
    Write-Host "AI Tech Consultant is running." -ForegroundColor Green
    Write-Host "Task 1: Knowledge Brain"
    Write-Host "Task 2: AI Inbox Agent"
    Write-Host "Task 3: AI Technical Consultant"
    Write-Host ""
    Write-Host "Press Ctrl+C to stop."

    while ($true) {

        $Backend.Refresh()
        $Frontend.Refresh()

        if ($Backend.HasExited -or $Frontend.HasExited) {
            throw "An application service stopped."
        }

        Start-Sleep -Seconds 2
    }

} finally {

    foreach ($Process in @($Frontend, $Backend)) {

        if ($null -ne $Process) {

            $Process.Refresh()

            if (!$Process.HasExited) {
                Stop-Process -Id $Process.Id `
                    -ErrorAction SilentlyContinue
            }
        }
    }

    Write-Host "Application stopped."
}
