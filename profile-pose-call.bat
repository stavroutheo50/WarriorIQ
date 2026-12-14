@echo off
REM Double-click to see where the pose call's time goes (about 2 minutes on the GPU).
REM It times the pose tracker on the first ~20 seconds of a fight video.
REM Drag the video file onto this .bat (use an original phone video of a fight).
REM Nothing is analysed or changed. Run it while no fight is being analysed.
REM Result: logs\pose-call-profile.txt - send that file.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" tools\profile_pose_call.py %1
pause
