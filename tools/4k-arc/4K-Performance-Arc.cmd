@echo off
powershell.exe -NoProfile -File "%~dp0bin\launch-arc.ps1" %*
if errorlevel 1 (
    echo Launch failed. Check the arc logs.
    pause
    exit /b 1
)
