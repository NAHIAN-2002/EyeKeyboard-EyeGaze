@echo off
setlocal
cd /d "%~dp0"
title EyeKeyboard

rem ===== EyeKeyboard launcher for Windows =====
rem   start.bat --mock --windowed     try it with the mouse (no webcam)
rem   start.bat                       real eye tracking
rem Everything after start.bat is passed on to keyboard_app.py  (start.bat --help)

rem ---- 1. find Python 3.10 / 3.11 / 3.12 ----
set "PYCMD="
py -3.12 --version >nul 2>&1
if not errorlevel 1 set "PYCMD=py -3.12"
if defined PYCMD goto havepython
py -3.11 --version >nul 2>&1
if not errorlevel 1 set "PYCMD=py -3.11"
if defined PYCMD goto havepython
py -3.10 --version >nul 2>&1
if not errorlevel 1 set "PYCMD=py -3.10"
if defined PYCMD goto havepython
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1
if not errorlevel 1 set "PYCMD=python"
if defined PYCMD goto havepython

echo.
echo EyeKeyboard needs Python 3.10, 3.11 or 3.12, and none was found.
echo Install Python 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
echo then double-click start.bat again. (Python 3.13 or newer does NOT work with the face tracker.)
goto fail

:havepython
echo Using Python: %PYCMD%

rem ---- 2. private Python environment in the .venv folder (first run only) ----
if exist ".venv\Scripts\python.exe" goto havevenv
echo Creating the Python environment (first run only)...
%PYCMD% -m venv .venv
if errorlevel 1 goto fail

:havevenv
set "VPY=.venv\Scripts\python.exe"
if not exist "%VPY%" goto fail

rem ---- 3. install the requirements (first run only; needs internet; takes several minutes) ----
if exist ".venv\.requirements-ok-v1" goto run
echo Installing requirements. This can take several minutes the first time...
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto fail
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo ok> ".venv\.requirements-ok-v1"

rem ---- 4. start ----
:run
"%VPY%" keyboard_app.py %*
if errorlevel 1 goto fail
goto end

:fail
echo.
echo ===== Something went wrong. Please read the messages above. =====
echo For help run check_setup.bat and send its output (setup_report.txt) to whoever is helping you.
echo.
pause
exit /b 1

:end
endlocal
