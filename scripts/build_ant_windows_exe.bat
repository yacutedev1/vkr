@echo off
setlocal EnableExtensions
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_ant_windows_exe.ps1" %*
exit /b %ERRORLEVEL%