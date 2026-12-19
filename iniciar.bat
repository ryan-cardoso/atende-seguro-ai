@echo off
setlocal
chcp 65001 >nul
title AtendeSeguro AI - Servidor Local
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo ============================================================
  echo [ERRO] Ambiente virtual .venv nao encontrado.
  echo ============================================================
  echo Crie o ambiente e instale as dependencias:
  echo   py -3.12 -m venv .venv
  echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

echo ============================================================
echo   AtendeSeguro AI - Copiloto de Triagem, RAG e Trava Humana
echo ============================================================
echo.
echo Iniciando servidor local em http://127.0.0.1:8000 ...
echo O navegador padrao sera aberto automaticamente quando a API responder.
echo Pressione CTRL+C para encerrar o servidor.
echo.

start "" /b powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i = 0; $i -lt 80; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Milliseconds 500 }"

".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000

if errorlevel 1 (
  echo.
  echo [ERRO] O servidor encerrou com falha. Verifique as mensagens acima.
  pause
)

endlocal
