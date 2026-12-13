@echo off
rem Starts (or resumes) the ablation run queue in this window. Safe to run twice:
rem a second instance exits at once (queue.lock). Used by the schtasks logon task.
title delay-data queue
cd /d "%~dp0..\..\..\.."
"C:\Users\user\.local\bin\uv.exe" run python exp\Tab_exp\ablations\queue\run_queue.py
echo.
echo queue exited with code %errorlevel% - see exp\Tab_exp\ablations\queue\queue_status.md
pause
