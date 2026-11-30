@echo off
setlocal
pushd "%~dp0"
if "%~1"=="" (
    python -X utf8 finder.py run --until-covered --advance
) else (
    python -X utf8 finder.py %*
)
set "finderExit=%ERRORLEVEL%"
echo Results: "%~dp0state\findings.md"
popd
if "%~1"=="" pause
exit /b %finderExit%
