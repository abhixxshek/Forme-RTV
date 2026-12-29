@echo off
setlocal
cd /d "%~dp0.."
if not defined SHOWROOM_PORT set "SHOWROOM_PORT=8787"
python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['SHOWROOM_PORT']+'/',timeout=2)" >nul 2>&1
if errorlevel 1 start "Forme QR showroom" /min python showroom\app.py
.rtv\Scripts\python.exe -u RTV-main\native_mirror.py --fast %*
if errorlevel 1 pause
