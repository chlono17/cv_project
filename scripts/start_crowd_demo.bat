@echo off
REM 手機錄製網頁的本機展示：在 Windows 上雙擊啟動 crowd_server.py（通行碼 demo，只聽 127.0.0.1）。說明見 docs/crowd_browser_demo.md
chcp 65001 >nul
cd /d "%~dp0\.."
set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"
echo 使用的 Python：%PY%
"%PY%" -c "import numpy, pandas, sklearn, matplotlib, PIL" 2>nul || "%PY%" -m pip install numpy pandas scikit-learn matplotlib pillow
echo.
echo 啟動錄製網頁伺服器（這個視窗不要關；結束時按 Ctrl+C）
echo 給 Claude in Chrome 操作時請開 http://localhost:8765/?t=demo
"%PY%" scripts\crowd_server.py --token demo
pause
