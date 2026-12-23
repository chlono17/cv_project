@echo off
REM 審核工具（Windows）：雙擊後列出待審片段 → 輸入 id 畫出骨架 GIF 並打開 → 選擇核准或退回。說明見 docs/crowd_package_readme.md
chcp 65001 >nul
cd /d "%~dp0\.."
set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"
echo 使用的 Python：%PY%
"%PY%" -c "import matplotlib, PIL" 2>nul || "%PY%" -m pip install matplotlib pillow
echo.
"%PY%" scripts\crowd_review.py list
echo.
set "ID="
set /p ID=輸入要審的 id（直接按 Enter 結束）：
if "%ID%"=="" goto end
"%PY%" scripts\crowd_review.py render %ID% || goto end
start "" "outputs\crowd\review\%ID%.gif"
echo.
echo GIF 已打開。檢查：比動作的手在對的一側、手指線條連續、肩膀灰線一直在、動作像這個詞。
set "ACT="
set /p ACT=核准輸入 a，退回輸入 r，先不決定直接按 Enter：
if /i "%ACT%"=="a" goto approve
if /i "%ACT%"=="r" goto reject
goto end
:approve
set "WHO="
set /p WHO=你的代號：
"%PY%" scripts\crowd_review.py approve %ID% --reviewer "%WHO%"
goto end
:reject
set "WHO="
set /p WHO=你的代號：
set "WHY="
set /p WHY=退回原因：
"%PY%" scripts\crowd_review.py reject %ID% --reviewer "%WHO%" --reason "%WHY%"
:end
pause
