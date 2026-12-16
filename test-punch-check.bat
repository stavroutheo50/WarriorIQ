@echo off
REM Would the video punch check help kickboxing? Scores your hand-marked Kick Light fight without it, then with it.
REM Drag that fight's video onto this .bat. Nothing in the analysis or the website changes.
REM Run it while no fight is being analysed.
REM Result: two tables in the window (send a screenshot) and logs\punch-check-kickboxing.txt.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if "%~1"=="" (echo Drag the fight video onto this file. & pause & exit /b 1)
if not exist logs mkdir logs
echo WITHOUT the video punch check (what your reports do now):> logs\punch-check-kickboxing.txt
"%PY%" tools\benchmark_dense_strikes.py --fight 2ec6d55ac83f_1_s2 >> logs\punch-check-kickboxing.txt
echo.>> logs\punch-check-kickboxing.txt
echo WITH the video punch check:>> logs\punch-check-kickboxing.txt
"%PY%" tools\benchmark_dense_strikes.py --video --any-sport --fight 2ec6d55ac83f_1_s2 --video-file "%~1" >> logs\punch-check-kickboxing.txt
type logs\punch-check-kickboxing.txt
pause
