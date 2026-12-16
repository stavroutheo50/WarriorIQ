@echo off
REM Cuts the scoreboard strip and the sound's loudness out of your hand-marked Kick Light fight (a few MB).
REM Drag the fight's video onto this .bat. Nothing is installed, analysed or sent; it takes a minute or two.
REM Result: logs\fight-signals-2ec6d55ac83f_1_s2.zip. Send that file in the chat.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if "%~1"=="" (echo Drag the fight video onto this file. & pause & exit /b 1)
"%PY%" tools\fight_signals.py dataset\public\own_fights\2ec6d55ac83f_1_s2 "%~1"
if exist logs\fight-signals-2ec6d55ac83f_1_s2.zip explorer /select,"%cd%\logs\fight-signals-2ec6d55ac83f_1_s2.zip"
pause
