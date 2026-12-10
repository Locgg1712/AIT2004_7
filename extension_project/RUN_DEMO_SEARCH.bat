@echo off
cd /d "%~dp0"
py pacman.py -l ext_search_30 -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic
pause
