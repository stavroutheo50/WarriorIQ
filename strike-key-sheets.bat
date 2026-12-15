@echo off
REM Make picture sheets of fight moments for Claude to judge in the chat. Free: no AI key or credits needed.
REM Drag the fight video (fight.mp4) onto this .bat. Takes about a minute.
REM When the folder opens, select all the sheets (Ctrl+A) and drag them into the chat with Claude.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" tools\strike_key_sheets.py %1
pause
