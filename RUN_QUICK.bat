@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -m extension.run_all --profile quick
if errorlevel 1 (
    echo.
    echo Error: confirm Python 3 is installed and terminal is in this folder.
)
pause
