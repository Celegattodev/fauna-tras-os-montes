@echo off
rem Abre a interface de triagem (gui.py) com o ambiente do MegaDetector.
cd /d "%~dp0"
if not exist ".venv-md\Scripts\pythonw.exe" (
    echo Ferramenta ainda nao instalada neste PC: rode instalar.bat primeiro.
    pause
    exit /b 1
)
start "" ".venv-md\Scripts\pythonw.exe" gui.py
