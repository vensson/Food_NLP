@echo off
chcp 65001 >nul
echo ========================================================
echo   ĐANG KHỞI CHẠY ĐỒNG THỜI BACKEND VÀ FRONTEND...
echo ========================================================
start "SmartFood Backend (FastAPI)" cmd /c "%~dp0start_backend.bat"
timeout /t 3 /nobreak >nul
start "SmartFood Frontend (Vite)" cmd /c "%~dp0start_frontend.bat"
echo.
echo Đã khởi động xong cả 2 cửa sổ!
echo • Backend: http://127.0.0.1:8000/docs
echo • Frontend: http://localhost:5173
echo ========================================================
pause

