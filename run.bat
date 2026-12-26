@echo off
rem Double-click to start Video Summariser. Installs everything first if needed.
setlocal
cd /d "%~dp0"
title Video Summariser

".venv\Scripts\python.exe" -c "import streamlit, youtube_transcript_api" >nul 2>nul
if errorlevel 1 (
    echo First run: installing. This can take a few minutes...
    call "%~dp0install.bat" --quiet
    if errorlevel 1 ( pause & exit /b 1 )
)

echo.
echo  Starting Video Summariser at http://localhost:8501
echo  Your browser opens automatically. Close this window to stop the app.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
