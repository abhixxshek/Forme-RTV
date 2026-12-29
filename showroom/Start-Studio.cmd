@echo off
setlocal
cd /d "%~dp0.."
python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/',timeout=2)" >nul 2>&1
if errorlevel 1 start "Forme showroom" /min python showroom\app.py
python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8796/',timeout=2)" >nul 2>&1
if errorlevel 1 start "Forme Garment Studio" /min python showroom\studio.py
python -c "import time; time.sleep(2)"
start "" http://127.0.0.1:8796/

