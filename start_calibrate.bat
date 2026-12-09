@echo off
REM Double-click to open the calibration center (all intrinsic and extrinsic methods in one window).
REM Requires Anaconda/Miniconda and the "Pitcher" environment (see README).
REM Runs in this cmd window, so program output stays visible here.

REM First start, or install.bat / environment\ changed, e.g. after git pull: install the
REM packages in this window first. When nothing changed this takes well under a second.
call "%~dp0install.bat" --ensure
if errorlevel 1 (
    pause
    exit /b 1
)

set "CONDA_ACTIVATE="
for %%p in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "%LOCALAPPDATA%\anaconda3") do (
    if not defined CONDA_ACTIVATE if exist "%%~p\Scripts\activate.bat" set "CONDA_ACTIVATE=%%~p\Scripts\activate.bat"
)
if not defined CONDA_ACTIVATE (
    echo Anaconda not found. Open "Anaconda Prompt" and run:
    echo     conda activate Pitcher
    echo     python Src\calibration\calibration_center.py
    pause
    exit /b 1
)

call "%CONDA_ACTIVATE%" Pitcher
if errorlevel 1 (
    echo Cannot activate the Pitcher conda environment.
    pause
    exit /b 1
)
cd /d "%~dp0"
python Src\calibration\calibration_center.py
if errorlevel 1 (
    echo.
    echo The calibration center exited with an error. See the messages above.
    pause
    exit /b 1
)
