@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0local-sglang.ps1" stop
if errorlevel 1 pause
