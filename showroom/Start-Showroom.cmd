@echo off
setlocal
if /i "%~1"=="fast" set "RTV_FPN_TRT=16"
cd /d "%~dp0"
if exist "..\.rtv\Scripts\python.exe" if exist "..\RTV-main\models\model_final_162be9.pkl" (
    start "RTV GPU" /min "..\.rtv\Scripts\python.exe" -u "..\RTV-main\mirror_worker.py"
)
python app.py
pause
