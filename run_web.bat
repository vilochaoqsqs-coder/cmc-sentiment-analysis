@echo off
chcp 65001 >nul
echo =========================================================
echo   KHOI DONG WEB DASHBOARD - CMC SENTIMENT ANALYSIS
echo =========================================================
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app.py
) else (
    python -m streamlit run app.py
)
pause
