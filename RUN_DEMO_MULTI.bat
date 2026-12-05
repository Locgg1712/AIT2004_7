@echo off
cd /d "%~dp0"
py -m extension.demo --layout ext_multi_20 --agent AlphaBeta --depth 2 --max-moves 60 --show-every 5
pause
