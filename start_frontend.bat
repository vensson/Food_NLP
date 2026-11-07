@echo off
chcp 65001 >nul
echo ========================================================
echo   KHỞI CHẠY FRONTEND REACT + VITE (SMARTFOOD AI)
echo ========================================================
cd /d "%~dp0frontend"
npm run dev
pause

