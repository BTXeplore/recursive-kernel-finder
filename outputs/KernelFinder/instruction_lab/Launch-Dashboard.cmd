@echo off
setlocal
cd /d "%~dp0.."
py -B -m instruction_lab.build_dashboard >nul 2>&1
start "" "%~dp0dashboard.html"
