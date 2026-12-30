@echo off
rem Opens the dashboard in the browser. Close this window to stop it.
cd /d "%~dp0"
netstat -an | %SystemRoot%\System32\findstr.exe /r /c:"127.0.0.1:8510 .*LISTENING" >nul && (start "" http://127.0.0.1:8510 & exit /b)
python -m streamlit run dashboard.py
pause
