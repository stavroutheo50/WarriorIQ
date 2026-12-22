@echo off
REM Picture sheets of more of your own fights, for strike answer keys (owner, 2026-12-22).
REM Drag the videos of fights 2, 3, 4 and 5 onto this file (all at once is fine).
REM Each video is matched to the analysis this PC already made of that exact file; customers'
REM analyses never match and are never exported. Nothing is analysed again, installed or sent.
REM Result: logs\strike-clips-<fight>-sharp.zip for each video, and logs\more-fights.txt.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if "%~1"=="" (echo Drag your fight videos onto this file. & pause & exit /b 1)
"%PY%" tools\strike_clips.py %* --from-videos --sharp --include-track
explorer "%cd%\logs"
pause
