@echo off
REM Double-click to test the shorter wait on this PC (about 30-40 minutes on the GPU).
REM Each hand-marked clip is analysed with the switch off and on, timed, and
REM scored for who is who. It is only switched on for real fights if it is
REM faster AND who-is-who does not get worse.
REM   WARRIORIQ_SHORTER_WAIT - plan each analysis to take 60% of the video's
REM       length instead of all of it, by analysing fewer frames a second
REM       (never fewer than 6). The realtime time limit stays on for this test.
REM Already tested (2026-12-05): WARRIORIQ_BATCH_JOINTS, same who-is-who, about 2% faster - now on by default.
REM WARRIORIQ_FAST_CAMERA_MOTION needs a fresh test since its fix (PR #336):
REM   add it after a comma below to test it too.
REM The worker is paused while it runs and started again afterwards.
REM Results: logs\identity-benchmark.txt - send that file, or the TOTAL lines and the seconds column.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run_identity_test.ps1" -Settings WARRIORIQ_SHORTER_WAIT
pause
