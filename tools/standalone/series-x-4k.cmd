@echo off
powershell.exe -NoProfile -File "%~dp0bin\launch.ps1" -Performance4K %*
if errorlevel 1 (
    echo Launch failed. See logs\play.log and logs\stdout.log.
    pause
    exit /b 1
)
exit /b 0
