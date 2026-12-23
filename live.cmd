@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if not defined PLATE_DEVICE set "PLATE_DEVICE=auto"
set "RUNTIME=.venv-win"
if /i not "%PLATE_DEVICE%"=="cpu" if exist ".venv-win-cuda\ready" if exist ".venv-win-cuda\Scripts\python.exe" set "RUNTIME=.venv-win-cuda"
if not exist "%RUNTIME%\ready" goto missing
if not exist "%RUNTIME%\Scripts\python.exe" goto missing
if not exist config.json (
    echo Create config.json using config.example.json and set your camera settings.
    exit /b 1
)
if not defined PLATE_OCR set "PLATE_OCR=hybrid"
"%RUNTIME%\Scripts\python.exe" -m plate_reader serve --device "%PLATE_DEVICE%" --ocr "%PLATE_OCR%" --rectify %*
exit /b %errorlevel%

:missing
echo Run setup.cmd first.
exit /b 1
