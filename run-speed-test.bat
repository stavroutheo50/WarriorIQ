@echo off
REM Double-click to test two speed-ups on this PC (about an hour on the GPU).
REM Each hand-marked clip is analysed with the speed-up off and on, timed, and
REM scored for who is who. A speed-up is only switched on for real fights if it
REM is faster AND who-is-who does not get worse.
REM   WARRIORIQ_FAST_CAMERA_MOTION - camera-motion tracking on a smaller picture (20 ms a frame now)
REM   WARRIORIQ_BATCH_JOINTS       - both fighters' joints in one GPU call (21 ms a frame now)
REM The worker is paused while it runs and started again afterwards.
REM Results: logs\identity-benchmark.txt - send that file, or the TOTAL lines and the seconds column.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run_identity_test.ps1" -Settings WARRIORIQ_FAST_CAMERA_MOTION,WARRIORIQ_BATCH_JOINTS
pause
