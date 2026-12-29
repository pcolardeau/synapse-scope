@echo off
rem Opens Synapse Scope for the models that Ollama runs on this computer.
title Synapse Scope
cd /d "%~dp0"
if not exist "dist-local\synapse-local.exe" (
    echo Building Synapse Scope. This happens once and takes a few minutes.
    cargo xtask build-local || goto failed
)
rem Kept to 4 processor threads, so that a reply does not load every core. Ollama is not limited.
set "limit=/affinity F"
if %NUMBER_OF_PROCESSORS% LSS 4 set "limit="
start "" /b /wait %limit% "dist-local\synapse-local.exe" %*
if not "%errorlevel%"=="0" goto failed
exit /b 0

:failed
echo.
echo Synapse Scope could not start. The reason is above.
pause
exit /b 1
