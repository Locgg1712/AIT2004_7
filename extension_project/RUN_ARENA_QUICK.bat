@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -m extension.benchmark_arena --profile quick
py -m extension.plot_results
py -m extension.generate_report
pause
