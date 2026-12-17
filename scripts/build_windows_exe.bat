@echo off
setlocal EnableExtensions
rem Wrapper: one double-click / cmd line → PowerShell build script.
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_windows_exe.ps1" %*
exit /b %ERRORLEVEL%
