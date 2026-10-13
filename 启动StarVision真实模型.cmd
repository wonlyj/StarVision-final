@echo off
setlocal EnableExtensions

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch-starvision-real.ps1"
set "STARVISION_EXIT_CODE=%ERRORLEVEL%"

if not "%STARVISION_EXIT_CODE%"=="0" pause
exit /b %STARVISION_EXIT_CODE%
