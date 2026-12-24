# Launches both FastAPI (port 8000) and Next.js (port 3000) in separate PowerShell windows for local testing.
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting AI Service (FastAPI) on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\ai-service'; .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "Starting Web App (Next.js) on http://localhost:3000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\web-app'; npm run dev"

Write-Host "`nBoth services launched! Open http://localhost:3000 in your browser." -ForegroundColor Yellow
