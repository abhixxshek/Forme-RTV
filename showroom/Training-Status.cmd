@echo off
cd /d "%~dp0.."
.rtv\Scripts\python.exe RTV-main\training_status.py
pause
