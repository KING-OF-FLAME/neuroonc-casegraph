@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py
    exit /b %errorlevel%
)

echo Local virtual environment not found at .venv\Scripts\python.exe
echo Create it first with:
echo   py -m venv .venv
echo   .venv\Scripts\activate
echo   pip install -e .[dev]
exit /b 1
