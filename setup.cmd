@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if /i "%~1"=="cuda" goto cuda
if not "%~1"=="" (
    echo Usage: setup.cmd [cuda]
    exit /b 2
)
python -m scripts.install
exit /b %errorlevel%

:cuda
python -m scripts.install --cuda
exit /b %errorlevel%
