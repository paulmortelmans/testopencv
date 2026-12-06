@echo off
REM Start de web-app voor profielherkenning: http://127.0.0.1:5000 (opent vanzelf in de browser).
REM De eerste keer worden de benodigde pakketten geinstalleerd. Instellingen: .env (zie .env.example).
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
)
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
".venv\Scripts\python.exe" -m webapp
if errorlevel 1 pause
