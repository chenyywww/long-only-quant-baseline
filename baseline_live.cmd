@echo off
rem Long-only baseline, BTC/JPY paper trading. Decides every hour at :00:30 UTC.
rem Logs: reports\baseline_live\decisions.jsonl, daily.json, errors.jsonl
cd /d "%~dp0"
".venv\Scripts\python.exe" -m baseline.paper %* >> "reports\baseline_live\stdout.log" 2>&1
