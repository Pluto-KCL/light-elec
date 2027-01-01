@echo off
setlocal
cd /d "%~dp0"
set "SIMDRIVE=c"
where gcc.exe >nul 2>nul
if errorlevel 1 set "SIMDRIVE=python"
echo V6.2 offline simulation. Controller = %SIMDRIVE%
python -B mc62.py --n 3 --jobs 4 --widths 440 --example 001-440-joint-R --drive %SIMDRIVE% --open
if errorlevel 1 pause
endlocal
