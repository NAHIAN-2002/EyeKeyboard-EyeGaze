@echo off
setlocal
cd /d "%~dp0"
rem Checks Python, packages, camera, face tracking and speech, and writes setup_report.txt
set "VPY=.venv\Scripts\python.exe"
if exist "%VPY%" goto run
set "VPY=python"
:run
"%VPY%" check_setup.py %*
echo.
pause
endlocal
