@echo off
REM Double-click to test a speed switch on this PC (about 30-40 minutes on the GPU).
REM Each hand-marked clip is analysed with the switch off and on, timed, and
REM scored for who is who. It is only switched on for real fights if it is
REM faster AND who-is-who does not get worse.
REM   WARRIORIQ_FAST_CAMERA_MOTION - estimate the camera's movement on a
REM       smaller picture (a quarter of each side instead of a half). Camera
REM       motion was 12-30 ms of every analysed frame on this PC. Not tested
REM       properly yet: the first test hit a bug, fixed in PR #336.
REM Already tested:
REM   2026-12-05 WARRIORIQ_BATCH_JOINTS, same who-is-who, about 2% faster - now on by default.
REM   2026-12-15 WARRIORIQ_FAST_SEARCH, who-is-who 246/268 against 245/268, 7% faster - now on by default.
REM WARRIORIQ_SHORTER_WAIT no longer changes anything: since 2026-12-15 no
REM   analysis goes below 15 frames a second, which leaves it nothing to give.
REM The worker is paused while it runs and started again afterwards.
REM Results: logs\identity-benchmark.txt - send that file, or the TOTAL lines and the seconds column.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run_identity_test.ps1" -Settings WARRIORIQ_FAST_CAMERA_MOTION
pause
