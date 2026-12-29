@echo off
setlocal
cd /d "%~dp0"
set "FORME_ANCHOR=1"
python launch.py
if errorlevel 1 pause
