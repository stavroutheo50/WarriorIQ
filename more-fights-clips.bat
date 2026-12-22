@echo off
REM Picture sheets of more of your own fights, for strike answer keys (owner, 2026-12-22).
REM Double-click it: it finds your fight videos in Downloads, Videos and Desktop by itself (or drag
REM videos onto it). Fights already exported (their zip is in logs) are not done again.
REM Fights analysed through the website: first click "Download track" for each on the website's
REM Admin > Mark strikes page (it saves strike-track-<job>.zip in Downloads); this file finds those too.
REM Each video is matched to the analysis of that exact file; customers'
REM analyses never match and are never exported. Nothing is analysed again, installed or sent.
REM Result: logs\strike-clips-<fight>-sharp.zip for each video, and logs\more-fights.txt.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" tools\strike_clips.py %* --from-videos --sharp --include-track
explorer "%cd%\logs"
pause
