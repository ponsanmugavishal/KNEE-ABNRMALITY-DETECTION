@echo off
cd /d "%~dp0"
echo Starting the standalone KneeNet workspace...
echo Open http://127.0.0.1:7861 in your browser after startup.
python workstation.py
pause
