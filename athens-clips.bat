@echo off
REM Cuts the Athens fight into sharp picture sheets, so two independent readers can build a strike answer key
REM for a second fight. It reuses the tracking your PC already made when it analysed Athens (job athens_hd):
REM nothing is analysed again, installed or sent. Drag the Athens video onto this .bat; it takes a few minutes.
REM Result: logs\strike-clips-athens_hd-sharp.zip (sheets plus the tracking). Send that file in the chat.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if "%~1"=="" (echo Drag the Athens fight video onto this file. & pause & exit /b 1)
"%PY%" tools\strike_clips.py "%~1" --job athens_hd --sharp --include-track
if exist logs\strike-clips-athens_hd-sharp.zip explorer /select,"%cd%\logs\strike-clips-athens_hd-sharp.zip"
pause
