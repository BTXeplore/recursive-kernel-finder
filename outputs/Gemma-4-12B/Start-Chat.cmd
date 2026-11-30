@echo off
python "%~dp0local_chat.py" start --open
if errorlevel 1 pause
