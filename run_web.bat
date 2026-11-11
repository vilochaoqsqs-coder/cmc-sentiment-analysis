@echo off
chcp 65001 >nul
echo =========================================================
echo   KHOI DONG WEB DASHBOARD - CMC SENTIMENT ANALYSIS
echo =========================================================
cd /d "%~dp0"
python -m streamlit run app.py
pause


