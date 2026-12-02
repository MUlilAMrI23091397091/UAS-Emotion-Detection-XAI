@echo off
REM Pindah direktori aktif ke folder tempat file run_web.bat berada
cd /d "%~dp0"

REM Pastikan virtual environment .venv sudah tersedia
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv tidak ditemukan.
    pause
    exit /b 1
)

echo Menjalankan Web Deteksi Emosi Wajah dan Grad-CAM di http://127.0.0.1:8000 ...
echo Tunggu sebentar, browser akan terbuka otomatis setelah server siap...

REM Menunggu endpoint /api/health siap di background, lalu membuka browser otomatis
start "" /b ".venv\Scripts\python.exe" -c "import time,urllib.request,webbrowser; exec('for _ in range(60):\n try:\n  urllib.request.urlopen(\"http://127.0.0.1:8000/api/health\",timeout=1)\n  webbrowser.open(\"http://127.0.0.1:8000\")\n  break\n except Exception:\n  time.sleep(0.5)')"

REM Menyalakan server Uvicorn (FastAPI) memakai Python dari .venv
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
