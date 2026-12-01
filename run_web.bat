@echo off
REM Pindah direktori aktif ke folder tempat file run_web.bat berada
cd /d "%~dp0"

REM Pastikan virtual environment .venv sudah tersedia
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv tidak ditemukan.
    pause
    exit /b 1
)

echo Menjalankan Web Deteksi Emosi Wajah & Grad-CAM di http://127.0.0.1:8000 ...

REM Tunggu 2 detik di background lalu buka browser ke alamat server lokal
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"

REM Menyalakan server Uvicorn (FastAPI) memakai Python dari .venv
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
