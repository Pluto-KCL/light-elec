@echo off
setlocal
cd /d "%~dp0"
python -B arena.py --studio
if errorlevel 1 pause
endlocal
