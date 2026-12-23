@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
 echo Сначала выполните команды установки из README.txt
 pause
 exit /b
)
call .venv\Scripts\activate.bat
streamlit run app.py
pause
