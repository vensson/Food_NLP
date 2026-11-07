@echo off
chcp 65001 >nul
echo ========================================================
echo   KHỞI CHẠY BACKEND FASTAPI & SMARTFOOD AI
echo ========================================================
cd /d "%~dp0"
set PYTHONPATH=%~dp0
call .venv\Scripts\activate.bat
python run_server.py
pause
