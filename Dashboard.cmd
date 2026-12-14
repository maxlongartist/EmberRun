@echo off
cd /d "%~dp0"
echo Open http://127.0.0.1:8765/ in your browser. Press Ctrl+C to stop.
env\Scripts\python.exe server.py --resident 130 --threads 4
