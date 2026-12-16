@echo off
REM Cuts your hand-marked Kick Light fight into short clips on picture sheets, so Claude can mark the strikes
REM itself and be checked against your 86 marks. Your marks are not put in the file.
REM Drag the fight's video onto this .bat. Nothing is installed, analysed or sent; it takes a few minutes.
REM Result: logs\strike-clips-2ec6d55ac83f_1_s2.zip (about 20 MB). Send that file in the chat.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if "%~1"=="" (echo Drag the fight video onto this file. & pause & exit /b 1)
"%PY%" tools\strike_clips.py dataset\public\own_fights\2ec6d55ac83f_1_s2 "%~1" --start 80
if exist logs\strike-clips-2ec6d55ac83f_1_s2.zip explorer /select,"%cd%\logs\strike-clips-2ec6d55ac83f_1_s2.zip"
pause
