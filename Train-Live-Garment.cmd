@echo off
cd /d "%~dp0"
echo Open http://127.0.0.1:8796/ to train a live garment.
python launch.py --studio
if errorlevel 1 pause
