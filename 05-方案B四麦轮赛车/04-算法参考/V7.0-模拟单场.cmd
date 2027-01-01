@echo off
setlocal
cd /d "%~dp0"
set "SIMDRIVE=c"
where gcc.exe >nul 2>nul
if errorlevel 1 set "SIMDRIVE=python"
echo V7.0 offline simulation. Controller = %SIMDRIVE%
python -B arena70.py --matchup duel7 --width 440 --seed 2027 --drive %SIMDRIVE% --open
if errorlevel 1 pause
endlocal
