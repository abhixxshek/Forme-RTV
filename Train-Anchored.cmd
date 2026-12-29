@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\.rtv\packages"
set "PY=%CD%\.rtv\Scripts\python.exe"
set "SRC=%~dp0RTV-main"
set "OUT=%SRC%\checkpoints\anchor_v1"
"%PY%" -c "import torch; print(torch.cuda.get_device_name())" || goto failed
if not exist "training-data\expand\00005\raw.mp4" goto failed
"%PY%" -u "%SRC%\expand_data.py" || goto failed
"%PY%" -u "%SRC%\expand_teacher.py" || goto failed
if not exist "%OUT%\pilot.pt" (
    "%PY%" -u "%SRC%\train_anchor.py" || goto failed
    if exist "%OUT%\stop" exit /b 0
    copy /y "%OUT%\candidate.pt" "%OUT%\pilot.pt" >nul || goto failed
)
"%PY%" -u "%SRC%\train_anchor.py" --refine || goto failed
if exist "%OUT%\stop" exit /b 0
"%PY%" -u "%SRC%\export_anchor.py" || goto failed
"%PY%" -u "%SRC%\anchor_review.py" || goto failed
echo Review test.json and holdout.jpg in "%OUT%" before installing the new model.
pause
exit /b 0
:failed
echo Training stopped. Check the prepared dataset, GPU and error above.
pause
exit /b 1
