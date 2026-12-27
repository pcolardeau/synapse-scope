@echo off
rem Opens Synapse Scope for the models that Ollama runs on this computer.
title Synapse Scope
cd /d "%~dp0"
if not exist "dist-local\synapse-local.exe" (
    echo Building Synapse Scope. This happens once and takes a few minutes.
    cargo xtask build-local || goto failed
)
"dist-local\synapse-local.exe" %* || goto failed
exit /b 0

:failed
echo.
echo Synapse Scope could not start. The reason is above.
pause
exit /b 1
