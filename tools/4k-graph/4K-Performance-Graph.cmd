@echo off
powershell.exe -NoProfile -File "%~dp0bin\launch-graph.ps1" %*
if errorlevel 1 (
    echo Launch failed. Check the graph logs.
    pause
    exit /b 1
)
