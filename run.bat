@echo off
setlocal
cd /d "%~dp0"

if not exist "weights\stnet_final.pth" (
    echo Bobot STNet tidak ditemukan.
    echo Simpan file stnet_final.pth di folder weights.
    pause
    exit /b 1
)

if not exist "requirements.txt" (
    echo File requirements.txt tidak ditemukan.
    pause
    exit /b 1
)

set "PYTHON_COMMAND="
where py >nul 2>nul
if not errorlevel 1 set "PYTHON_COMMAND=py -3"

if not defined PYTHON_COMMAND (
    where python >nul 2>nul
    if not errorlevel 1 set "PYTHON_COMMAND=python"
)

if not defined PYTHON_COMMAND (
    echo Python tidak ditemukan. Pasang Python, lalu coba lagi.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Menyiapkan virtual environment...
    call %PYTHON_COMMAND% -m venv .venv
    if errorlevel 1 goto setup_error
    set "INSTALL_REQUIREMENTS=1"
) else (
    .venv\Scripts\python.exe -c "import cv2, flask, numpy, timm, torch" >nul 2>nul
    if errorlevel 1 set "INSTALL_REQUIREMENTS=1"
)

if defined INSTALL_REQUIREMENTS (
    echo Memasang dependensi proyek...
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 goto setup_error
)

echo.
echo Clear Shadow berjalan di http://127.0.0.1:5000/
echo Tekan Ctrl+C untuk menghentikan aplikasi.
echo.
.venv\Scripts\python.exe -m flask --app backend.app run
exit /b %errorlevel%

:setup_error
echo.
echo Persiapan gagal. Periksa koneksi internet dan instalasi Python.
pause
exit /b 1
