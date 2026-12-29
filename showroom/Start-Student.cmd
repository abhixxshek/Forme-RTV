@echo off
setlocal
cd /d "%~dp0.."
if not exist "RTV-main\checkpoints\conditioned_v1\live\export.json" (
    echo Build the student engines before starting the preview.
    pause
    exit /b 1
)
set "SHOWROOM_STUDENT=1"
set "SHOWROOM_PORT=8817"
set "SHOWROOM_TLS_PORT=8818"
call showroom\Start-Native.cmd %*
