@echo off
REM Cuts the scoreboard strip and the sound's loudness out of fight videos (a few MB each).
REM Drag one or more broadcast fight videos onto this .bat (for example 1, 2 and Athens).
REM Nothing is installed, analysed or sent; it takes a minute or two per video.
REM Result: one logs\fight-signals-<folder>-<file>.zip per video. Send those files in the chat.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if "%~1"=="" (echo Drag the fight videos onto this file. & pause & exit /b 1)
:next
if "%~1"=="" goto done
"%PY%" tools\fight_signals.py "%~1"
shift
goto next
:done
explorer "%cd%\logs"
pause
