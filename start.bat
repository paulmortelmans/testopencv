@echo off
REM Start de app. De eerste keer worden de benodigde pakketten geinstalleerd.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtuele omgeving aanmaken...
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo Python niet gevonden. Installeer Python 3.10+ via https://www.python.org
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
".venv\Scripts\python.exe" main.py
if errorlevel 1 pause
