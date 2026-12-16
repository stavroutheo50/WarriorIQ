@echo off
REM Cuts 60 moments of your hand-marked Kick Light fight into pictures, so Claude can judge them without the video.
REM Drag the fight's video onto this .bat. Nothing is installed, analysed or sent; it takes a minute or two.
REM Result: logs\strike-moments-2ec6d55ac83f_1_s2.zip (about 5 MB). Send that file in the chat.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if "%~1"=="" (echo Drag the fight video onto this file. & pause & exit /b 1)
"%PY%" tools\ai_strike_key.py dataset\public\own_fights\2ec6d55ac83f_1_s2 "%~1" --export-pictures --limit 60
if exist logs\strike-moments-2ec6d55ac83f_1_s2.zip explorer /select,"%cd%\logs\strike-moments-2ec6d55ac83f_1_s2.zip"
pause
