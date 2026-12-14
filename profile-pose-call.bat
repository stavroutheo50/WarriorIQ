@echo off
REM See where the pose call's time goes: own size, full HD, 4K, and with the joint model (about 4 minutes).
REM It times the pose tracker on the first ~20 seconds of a fight video.
REM Drag any fight video onto this .bat; it is also tested enlarged to full HD and 4K.
REM Nothing is analysed or changed. Run it while no fight is being analysed.
REM Result: the table in the window (send a screenshot) and logs\pose-call-profile.txt.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" tools\profile_pose_call.py %1
pause
