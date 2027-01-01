@echo off
setlocal
cd /d "%~dp0"
set "SIMDRIVE=c"
where gcc.exe >nul 2>nul
if errorlevel 1 set "SIMDRIVE=python"
echo V6.1 - Running 3 paired blocks, 63 games. Controller = %SIMDRIVE%
python -B mc61.py --n 3 --jobs 4 --drive %SIMDRIVE% --open
if errorlevel 1 pause
endlocal
