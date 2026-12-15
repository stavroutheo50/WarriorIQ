@echo off
REM How fast this PC decodes a fight video, processor vs graphics card, and whether a colour fix makes their pictures match (about two minutes).
REM Drag a fight video onto this .bat. Nothing is analysed or changed.
REM Run it while no fight is being analysed.
REM Result: the table in the window (send a screenshot) and logs\decode-profile.txt.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" tools\profile_decode.py %1
pause
