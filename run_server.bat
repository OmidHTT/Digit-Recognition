@echo off
cd /d "%~dp0"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
python -m pip install -q fastapi uvicorn pillow numpy
python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
echo.
echo Server is starting on http://127.0.0.1:8000
python -m uvicorn app:app --host 127.0.0.1 --port 8000
pause