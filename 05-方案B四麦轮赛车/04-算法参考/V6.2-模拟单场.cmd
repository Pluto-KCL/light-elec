@echo off
setlocal
cd /d "%~dp0"
set "SIMDRIVE=c"
where gcc.exe >nul 2>nul
if errorlevel 1 set "SIMDRIVE=python"
echo V6.2 offline simulation. Controller = %SIMDRIVE%
python -B arena62.py --matchup duel --width 440 --seed 2027 --drive %SIMDRIVE% --open
if errorlevel 1 pause
endlocal
