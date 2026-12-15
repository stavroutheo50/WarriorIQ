@echo off
REM Double-click to test a speed switch on this PC (about 30-40 minutes on the GPU).
REM Each hand-marked clip is analysed with the switch off and on, timed, and
REM scored for who is who. It is only switched on for real fights if it is
REM faster AND who-is-who does not get worse.
REM   WARRIORIQ_FAST_SEARCH - run the missing-fighter search on the fast
REM       TensorRT model instead of the slower PyTorch one (2026-12-15: 31 ms
REM       a crop, against 13.5 ms for a whole frame on the fast model).
REM       It also shows whether the graphics card has the memory for it: a
REM       "focus_engine_failed" line in the log means it did not.
REM Already tested (2026-12-05): WARRIORIQ_BATCH_JOINTS, same who-is-who, about 2% faster - now on by default.
REM WARRIORIQ_SHORTER_WAIT no longer changes anything: since 2026-12-15 no
REM   analysis goes below 15 frames a second, which leaves it nothing to give.
REM WARRIORIQ_FAST_CAMERA_MOTION needs a fresh test since its fix (PR #336):
REM   add it after a comma below to test it too (each switch adds 30-40 minutes).
REM The worker is paused while it runs and started again afterwards.
REM Results: logs\identity-benchmark.txt - send that file, or the TOTAL lines and the seconds column.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run_identity_test.ps1" -Settings WARRIORIQ_FAST_SEARCH
pause
