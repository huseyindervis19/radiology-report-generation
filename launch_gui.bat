@echo off
setlocal
cd /d "%~dp0"

set "PYTHONUNBUFFERED=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    python launch_gui.py
) else (
    python launch_gui.py
)

if errorlevel 1 (
    echo.
    echo [HATA] Uygulama bir hata ile kapandi (Kod: %ERRORLEVEL%).
    echo Gerekli kutuphaneler icin: pip install -r requirements_sci.txt
    pause
)
endlocal
