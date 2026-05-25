@echo off
title NetGuard  — LSTM Anomaly Detection
color 0B
cls

echo.
echo  ================================================================
echo   NetGuard  — LSTM Autoencoder Anomaly Detection System
echo   Dataset : CIC-IoT 2023
echo  ================================================================
echo.

:: ── Check Python ──────────────────────────────────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python not found. Install Python 3.9+ and add it to PATH.
    pause & exit /b
)

:: ── Change to project root ─────────────────────────────────────────────────────
cd /d "%~dp0"

:: ── Install requirements (only if needed) ─────────────────────────────────────
echo  [1/4] Checking dependencies ...
pip install -r requirements.txt --quiet --exists-action i
if errorlevel 1 (
    echo  [WARN] Some packages may not have installed cleanly.
    echo         Run:  pip install -r requirements.txt
)
echo        Dependencies OK.
echo.

:: ── Step menu ─────────────────────────────────────────────────────────────────
set MODELS_DIR=models

:menu
echo  What would you like to do?
echo.
echo    [1] Run FULL pipeline  (preprocess + train + evaluate + launch dashboard)
echo    [2] Preprocess data only
echo    [3] Train model only          (requires Step 2)
echo    [4] Evaluate model only       (requires Steps 2+3)
echo    [5] Launch dashboard only     (requires Steps 2+3+4)
echo    [Q] Quit
echo.
set /p CHOICE="  Enter choice: "

if /i "%CHOICE%"=="1" goto full_pipeline
if /i "%CHOICE%"=="2" goto preprocess
if /i "%CHOICE%"=="3" goto train
if /i "%CHOICE%"=="4" goto evaluate
if /i "%CHOICE%"=="5" goto dashboard
if /i "%CHOICE%"=="Q" goto end
goto menu

:: ── FULL PIPELINE ─────────────────────────────────────────────────────────────
:full_pipeline
echo.
echo  ============================================================
echo   STEP 2/4 — PREPROCESSING
echo  ============================================================
python src/preprocess.py
if errorlevel 1 ( echo  [ERROR] Preprocessing failed. & pause & goto menu )

echo.
echo  ============================================================
echo   STEP 3/4 — TRAINING  (this will take several minutes)
echo  ============================================================
python src/train.py
if errorlevel 1 ( echo  [ERROR] Training failed. & pause & goto menu )

echo.
echo  ============================================================
echo   STEP 4/4 — EVALUATION
echo  ============================================================
python src/evaluate.py
if errorlevel 1 ( echo  [ERROR] Evaluation failed. & pause & goto menu )

goto dashboard

:: ── INDIVIDUAL STEPS ──────────────────────────────────────────────────────────
:preprocess
echo.
echo  [2/4] Running data preprocessing ...
python src/preprocess.py
if errorlevel 1 ( echo  [ERROR] & pause )
goto menu

:train
echo.
echo  [3/4] Training LSTM Autoencoder ...
python src/train.py
if errorlevel 1 ( echo  [ERROR] & pause )
goto menu

:evaluate
echo.
echo  [4/4] Evaluating on test set ...
python src/evaluate.py
if errorlevel 1 ( echo  [ERROR] & pause )
goto menu

:: ── LAUNCH DASHBOARD ──────────────────────────────────────────────────────────
:dashboard
echo.
echo  ============================================================
echo   Launching NetGuard AI Dashboard
echo   Open your browser at:  http://127.0.0.1:8000
echo   Press Ctrl+C to stop the server.
echo  ============================================================
echo.

:: Open browser after 2 seconds
start /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"

:: Start API server
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
goto end

:end
echo.
echo  Goodbye!
pause
