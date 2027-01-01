@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
python -B mc71.py --master 71001 --n 2 --jobs 4 --example 001-440-head-R --open
if errorlevel 1 pause
endlocal
