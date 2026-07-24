@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo Activated .venv — Python:
python --version
cmd /k
