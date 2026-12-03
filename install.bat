@echo off
REM One-click install of the "Pitcher" conda environment (README steps 2-4, plus 1 and 5c when
REM the install package is given). Safe to run again: existing packages are kept or repaired.
REM
REM   install.bat                      create/repair the environment and install every package
REM   install.bat "<package folder>"   also copy model weights to Db\pretrain and install PySpin
REM                                    (the unzipped Pitcher install package; you can also drag
REM                                    the folder onto this file). A package folder named
REM                                    Pitcher_* next to this project is found automatically.
REM   install.bat --verify             only check that the environment works
REM
REM Still done by hand (needs administrator rights and a reboot): the Spinnaker 4.0.0.116
REM installers in 01_Spinnaker_4.0.0.116 (README step 5a-b).
setlocal
cd /d "%~dp0"

set "CONDA_ACTIVATE="
for %%p in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "%LOCALAPPDATA%\anaconda3") do (
    if not defined CONDA_ACTIVATE if exist "%%~p\Scripts\activate.bat" set "CONDA_ACTIVATE=%%~p\Scripts\activate.bat"
)
if not defined CONDA_ACTIVATE (
    echo [ERROR] Anaconda / Miniconda not found. Install Anaconda first: https://www.anaconda.com/download
    goto :fail
)

if /i "%~1"=="--verify" goto :verify

set "PKG=%~1"
if not defined PKG for /d %%d in ("%~dp0..\Pitcher_*") do (
    if exist "%%~d\01_Spinnaker_4.0.0.116" set "PKG=%%~fd"
)
if defined PKG if not exist "%PKG%\" (
    echo [ERROR] Install package folder not found: %PKG%
    goto :fail
)

echo.
echo === 1/6 conda environment "Pitcher" ===
call "%CONDA_ACTIVATE%" Pitcher >nul 2>&1
if errorlevel 1 (
    echo Creating the environment from environment\conda_explicit.txt ...
    call "%CONDA_ACTIVATE%" || goto :fail
    call conda create -n Pitcher --file environment\conda_explicit.txt -y || goto :fail
    call "%CONDA_ACTIVATE%" Pitcher || goto :fail
) else (
    echo Already exists, reusing it.
)

echo.
echo === 2/6 pip packages (requirements-lock.txt, --no-deps) ===
python -m pip install --no-deps -r environment\requirements-lock.txt || goto :fail
python -m pip install --no-build-isolation cython_bbox==0.1.5 || goto :fail

echo.
echo === 3/6 OpenMMLab sub-projects (editable) ===
for %%m in (mmpose_main mmyolo_main mmpretrain_main) do (
    pushd "Src\%%m" || goto :fail
    python -m pip install --no-deps --no-build-isolation -e . || (popd & goto :fail)
    popd
)

echo.
echo === 4/6 pypinyin (roster: Chinese name to English name) ===
python -m pip install --no-deps "pypinyin>=0.44" || echo [WARNING] pypinyin not installed: type English names by hand.

echo.
echo === 5/6 install package: model weights and PySpin ===
if not defined PKG (
    echo [SKIP] No install package given. Drag the unzipped Pitcher install package onto
    echo        install.bat to copy the model weights and install PySpin.
    goto :verify_step
)
echo Package: %PKG%
if not exist "Db\pretrain" mkdir "Db\pretrain"
set "FOUND_WEIGHTS="
for /d %%d in ("%PKG%\02_*") do (
    set "FOUND_WEIGHTS=1"
    echo Copying new model weights from %%~nxd ...
    xcopy "%%~d\*.pt*" "Db\pretrain\" /d /y /i || goto :fail
)
if not defined FOUND_WEIGHTS echo [WARNING] No 02_* weights folder in the package.
set "FOUND_WHEEL="
for %%w in ("%PKG%\01_Spinnaker_4.0.0.116\spinnaker_python-4.0.0.116-cp38-*.whl") do (
    set "FOUND_WHEEL=1"
    python -m pip install "%%~w" || goto :fail
)
if not defined FOUND_WHEEL echo [WARNING] spinnaker_python-4.0.0.116 cp38 wheel not found in the package.

:verify_step
echo.
echo === 6/6 check ===
goto :check

:verify
call "%CONDA_ACTIVATE%" Pitcher >nul 2>&1
if errorlevel 1 (
    echo [ERROR] The Pitcher environment does not exist. Run install.bat without --verify first.
    goto :fail
)

:check
python -c "import torch, mmcv, mmdet, mmpose, mmyolo, mmpretrain; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'mmcv', mmcv.__version__)" || goto :fail
python -c "import PySpin; print('PySpin OK')" || echo [WARNING] PySpin cannot be imported: install Spinnaker 4.0.0.116 (README step 5).
python -c "import pypinyin; print('pypinyin OK')" || echo [WARNING] pypinyin missing: English names must be typed by hand.
for %%f in (epoch_210.pth yolo26m.pt) do (
    if not exist "Db\pretrain\%%f" echo [WARNING] Missing model weight Db\pretrain\%%f
)
echo.
echo Done. Expected: torch 2.0.1+cu118 CUDA True mmcv 2.0.1
echo Start the program with start.bat.
if /i not "%~1"=="--verify" pause
exit /b 0

:fail
echo.
echo [FAILED] Installation stopped. See the messages above, and docs\DEVELOPMENT.md
echo          "known environment problems".
if /i not "%~1"=="--verify" pause
exit /b 1
