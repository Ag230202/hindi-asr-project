@echo off

echo ==========================================
echo Hindi ASR Pipeline Setup (Windows CMD)
echo ==========================================

:: [1/5] Check Python
echo.
echo [1/5] Checking Python version...
python --version
if %errorlevel% neq 0 (
    echo ERROR: Python not found. Please install Python 3.9+
    pause
    exit /b
)

:: [2/5] Create virtual environment
echo.
echo [2/5] Creating virtual environment...

if exist josh_venv (
    echo Virtual environment already exists
) else (
    python -m venv josh_venv
    echo ✓ Virtual environment created
)

:: [3/5] Activate virtual environment
echo.
echo [3/5] Activating virtual environment...
call josh_venv\Scripts\activate

:: [4/5] Install dependencies
echo.
echo [4/5] Installing dependencies...

python -m pip install --upgrade pip
pip install -r requirements.txt

echo ✓ Dependencies installed

:: [5/5] Create directories
echo.
echo [5/5] Creating directory structure...

if not exist data mkdir data
if not exist data\raw mkdir data\raw
if not exist data\processed mkdir data\processed
if not exist data\cache mkdir data\cache
if not exist models mkdir models
if not exist results mkdir results
if not exist results\error_analysis mkdir results\error_analysis
if not exist results\fixes mkdir results\fixes

echo ✓ Directories created

echo.
echo ==========================================
echo Setup Complete! ✓
echo ==========================================

echo.
echo Next Steps:
echo 1. Add dataset (dataset.json)
echo 2. Run evaluation:
echo    python Scripts\3_evaluate.py

pause