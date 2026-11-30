@echo off
python "%~dp0local_chat.py" stop
if errorlevel 1 pause
