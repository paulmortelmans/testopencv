@echo off
REM Vergelijk voorbewerkingen voor scherpe contouren.
REM Sleep een foto op dit bestand, of start het zonder foto voor de demo.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Start eerst start.bat een keer, die installeert de pakketten.
    pause
    exit /b 1
)
if "%~1"=="" (
    ".venv\Scripts\python.exe" onderzoek\contouren_vergelijken.py --demo
    if exist "demo_contouren\overzicht.png" start "" "demo_contouren\overzicht.png"
) else (
    ".venv\Scripts\python.exe" onderzoek\contouren_vergelijken.py "%~1"
    if exist "%~dpn1_contouren\overzicht.png" start "" "%~dpn1_contouren\overzicht.png"
)
pause
