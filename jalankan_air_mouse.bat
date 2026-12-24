@echo off
title Air Mouse Studio - Kontrol Mouse dengan Kamera
cd /d "%~dp0"
echo ==========================================================
echo   Menjalankan Air Mouse Studio...
echo   F8 = Aktif/Pause Mouse ^| F9 = Ganti Mode
echo   Ctrl+Shift+Q = Emergency Stop
echo ==========================================================
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv tidak ditemukan.
    echo Buat dulu dengan: python -m venv .venv
    pause
    exit /b 1
)
".venv\Scripts\python.exe" main.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo [INFO] Program berhenti dengan kode %ERRORLEVEL%.
    pause
)
