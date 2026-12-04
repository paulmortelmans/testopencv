@echo off
REM Bouwt dist\FotoVerbeteren\FotoVerbeteren.exe met PyInstaller.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv 2>nul || python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
".venv\Scripts\python.exe" -m pip install pyinstaller
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --windowed --name FotoVerbeteren main.py
echo.
echo Klaar: dist\FotoVerbeteren\FotoVerbeteren.exe
pause
