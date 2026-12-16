@echo off
REM Free AI answer key, on this PC: a vision model in Ollama looks at moments of your hand-marked Kick Light fight,
REM and the result says how often it agrees with your marks. Nothing is sent anywhere and nothing is paid.
REM Needs Ollama (free, https://ollama.com). The first run downloads the model once (about 6 GB).
REM Drag the fight's video onto this .bat while no fight is being analysed (the model needs the graphics card).
REM It asks about 60 moments per run; run it again to carry on. Answers never change a report.
REM Result: the table in the window (send a screenshot).
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if "%~1"=="" (echo Drag the fight video onto this file. & pause & exit /b 1)
where ollama >nul 2>nul || (echo Ollama is not installed. Install it from https://ollama.com, then run this again. & pause & exit /b 1)
set "WARRIORIQ_STRIKE_KEY_PROVIDER=local"
if "%WARRIORIQ_STRIKE_KEY_MODEL%"=="" set "WARRIORIQ_STRIKE_KEY_MODEL=qwen3-vl:8b-instruct"
echo Getting the model (only downloads the first time)...
ollama pull %WARRIORIQ_STRIKE_KEY_MODEL% || (echo Could not get the model. & pause & exit /b 1)
"%PY%" tools\ai_strike_key.py dataset\public\own_fights\2ec6d55ac83f_1_s2 "%~1" --limit 60 --yes
pause
