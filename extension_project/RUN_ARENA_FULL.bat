@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -m extension.run_all --profile full
pause
