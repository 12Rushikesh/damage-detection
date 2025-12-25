@echo off
cls
echo ============================================================
echo     YOLO + PPO RL AGENT - AUTO START SYSTEM
echo ============================================================

:: 1) Activate virtual environment
echo.
echo [1] Activating virtual environment...
call D:\Rushikesh\project\venv_yolo310\Scripts\activate.bat

if %errorlevel% neq 0 (
    echo ERROR: Could not activate virtual environment!
    pause
    exit /b
)

echo Virtual environment activated successfully.

:: 2) Run AUTO-AGENT in background
echo.
echo [2] Starting Auto-Agent (background trainer)...
start "AUTO_AGENT" cmd /k "python auto_agent.py"

:: 3) Run STREAMLIT APP
echo.
echo [3] Starting Streamlit Annotator App...
start "STREAMLIT_APP" cmd /k "streamlit run app_streamlit.py"

echo.
echo ============================================================
echo                 SYSTEM STARTED SUCCESSFULLY!
echo     Streamlit app should open automatically in browser.
echo ============================================================
echo.
pause
