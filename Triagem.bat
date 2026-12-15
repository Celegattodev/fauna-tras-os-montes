@echo off
rem Abre a interface de triagem (gui.py) com o ambiente do MegaDetector.
cd /d "%~dp0"
if not exist ".venv-md\Scripts\pythonw.exe" (
    echo Ambiente .venv-md nao encontrado. Veja o README, passo 4.
    pause
    exit /b 1
)
start "" ".venv-md\Scripts\pythonw.exe" gui.py
