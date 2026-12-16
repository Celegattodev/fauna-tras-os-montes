@echo off
rem Instala a ferramenta de triagem neste PC (uma vez so): ambiente Python, bibliotecas e modelos.
rem Precisa do Python 3.12 do python.org (marque "Add python.exe to PATH" e deixe o "py launcher").
rem Rodar de novo nao estraga nada: so instala o que falta.
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 goto sem_python
py -3.12 -c "import tkinter" >nul 2>nul
if errorlevel 1 goto sem_python

if not exist ".venv-md\Scripts\python.exe" (
    echo [1/3] Criando o ambiente .venv-md ...
    py -3.12 -m venv .venv-md
    if errorlevel 1 goto erro
) else (
    echo [1/3] Ambiente .venv-md ja existe.
)

echo [2/3] Instalando as bibliotecas (pode levar alguns minutos) ...
".venv-md\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv-md\Scripts\python.exe" -m pip install -r requirements-ferramenta.txt --quiet
if errorlevel 1 goto erro

echo [3/3] Preparando os modelos ...
".venv-md\Scripts\python.exe" scripts\instalar_modelos.py
if errorlevel 1 goto erro

echo.
echo Instalacao concluida. Para usar: dois cliques em Triagem.bat
pause
exit /b 0

:sem_python
echo Nao encontrei o Python 3.12.
echo Instale-o de https://www.python.org/downloads/ (versao 3.12, Windows installer 64-bit),
echo marcando "Add python.exe to PATH", e rode este arquivo de novo.
pause
exit /b 1

:erro
echo.
echo A instalacao parou com erro (mensagem acima). Corrija e rode instalar.bat de novo.
pause
exit /b 1
