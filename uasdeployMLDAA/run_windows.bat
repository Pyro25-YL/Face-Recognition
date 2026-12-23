@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul || (echo Install Python 3.13 dahulu. & pause & exit /b 1)
where node >nul 2>nul || (echo Install Node.js 18 atau lebih baru. & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
if not exist "node_modules\express" (
  call npm ci || goto fail
)
start "FaceScan - Model API" cmd /k ".venv\Scripts\python.exe backend\app.py"
start "FaceScan - Frontend" cmd /k "npm start"
timeout /t 5 /nobreak >nul
start "" http://localhost:3000
echo Tunggu sampai kedua model terhubung. Tutup kedua terminal untuk berhenti.
pause
exit /b 0
:fail
echo Setup gagal. Periksa koneksi internet, versi Python 3.13, dan Node.js.
pause
exit /b 1
