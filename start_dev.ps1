# 一键同时启动 Chess-Tutor 后端 (8000) 与前端 (5173)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting Chess-Tutor Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\backend'; .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000"

Write-Host "Starting Chess-Tutor Frontend on http://localhost:5173 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\frontend'; npm run dev"
