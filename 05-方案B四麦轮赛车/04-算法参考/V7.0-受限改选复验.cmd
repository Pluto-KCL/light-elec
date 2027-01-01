@echo off
setlocal
cd /d "%~dp0"
set "SIMDRIVE=c"
where gcc.exe >nul 2>nul
if errorlevel 1 set "SIMDRIVE=python"
echo V7.0 offline simulation. Controller = %SIMDRIVE%
python -B recheck70.py --n 2 --jobs 4 --widths 440 --example 001-440-guard-R --drive %SIMDRIVE% --open
if errorlevel 1 pause
endlocal
