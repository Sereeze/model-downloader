@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

set "PY_EXE=python"
if exist "D:\Python\python.exe" set "PY_EXE=D:\Python\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PY_EXE=%~dp0.venv\Scripts\python.exe"

echo Starting xiandaob / model_downloader Web Console ...
"%PY_EXE%" -B "%~dp0backend\main.py" --open-browser %*
if errorlevel 1 pause
