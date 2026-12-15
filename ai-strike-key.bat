@echo off
REM AI answer key for strike counting: ask an AI vision model about each counted strike and some quiet moments.
REM Drag BOTH the export zip from the admin strike-marks page AND the fight's video onto this .bat together.
REM It shows how many pictures it will send and the rough cost, and asks before sending anything.
REM Needs ANTHROPIC_API_KEY or OPENAI_API_KEY in .env. Answers never change a report.
REM Result: the table in the window (send a screenshot); answers saved as ai_key.json beside the fight's data.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" tools\ai_strike_key.py %*
pause
