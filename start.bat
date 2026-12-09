@echo off
REM Double-click to launch the Pitcher main program.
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
    echo     cd Src\UI_Control
    echo     python main.py
    pause
    exit /b 1
)

call "%CONDA_ACTIVATE%" Pitcher
if errorlevel 1 (
    echo Cannot activate the Pitcher conda environment.
    pause
    exit /b 1
)
REM The program loads configs and models by relative path, so it must run from Src\UI_Control.
cd /d "%~dp0Src\UI_Control"
python main.py
if errorlevel 1 (
    echo.
    echo The main program exited with an error. See the messages above.
    pause
    exit /b 1
)
