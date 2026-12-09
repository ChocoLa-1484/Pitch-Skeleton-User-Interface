@echo off
REM One-click install of the "Pitcher" conda environment (README steps 2-4, plus 1 and 5c when
REM the install package is given). Safe to run again: existing packages are kept or repaired.
REM
REM   install.bat                      create/repair the environment and install every package
REM   install.bat "<package folder>"   also copy model weights to Db\pretrain and install PySpin
REM                                    (the unzipped Pitcher install package; you can also drag
REM                                    the folder onto this file). A package folder named
REM                                    Pitcher_* next to this project is found automatically.
REM   install.bat --ensure             install only when needed, and do not pause when it worked.
REM                                    start.bat, start_calibrate.bat and start_flir_preview.bat
REM                                    run this before every start.
REM   install.bat --check              exit code 0 if the environment is installed from the
REM                                    current package lists, 1 if not; installs nothing
REM   install.bat --verify             only check that the environment works
REM
REM A successful install writes environment\install_state.txt: the environment folder and the
REM MD5 of this file and of the two package lists in environment\. When one of them changes
REM (for example after git pull) or the environment folder is gone, --ensure installs again.
REM
REM Without an unzipped Pitcher_* package next to the project, the package itself (model weights
REM and the Spinnaker installers) is downloaded from the Google Drive link in
REM environment\install_package.txt when Db\pretrain\epoch_210.pth or PySpin is missing, and
REM unzipped next to the project. Db\pretrain\yolo26m.pt, the default person detector, is also
REM downloaded on its own when it is still missing.
REM
REM Still done by hand (needs administrator rights and a reboot): the Spinnaker 4.0.0.116
REM installers in 01_Spinnaker_4.0.0.116 (README step 5a-b).
setlocal
cd /d "%~dp0"
set "STATE_FILE=environment\install_state.txt"

set "MODE=install"
set "PKG=%~1"
for %%m in (verify ensure check) do if /i "%~1"=="--%%m" (
    set "MODE=%%m"
    set "PKG="
)

if "%MODE%"=="check" (
    call :up_to_date
    if errorlevel 1 (
        echo The Pitcher environment needs installing.
        exit /b 1
    )
    echo The Pitcher environment is up to date.
    exit /b 0
)
if "%MODE%"=="ensure" (
    call :up_to_date
    if not errorlevel 1 exit /b 0
    echo.
    echo The Pitcher packages are not installed yet, or the package lists changed since the last
    echo install. Installing them first; the program starts by itself when this is done.
    set "MODE=auto"
)

set "CONDA_ACTIVATE="
for %%p in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "%LOCALAPPDATA%\anaconda3") do (
    if not defined CONDA_ACTIVATE if exist "%%~p\Scripts\activate.bat" set "CONDA_ACTIVATE=%%~p\Scripts\activate.bat"
)
if not defined CONDA_ACTIVATE (
    echo [ERROR] Anaconda / Miniconda not found. Install Anaconda first: https://www.anaconda.com/download
    goto :fail
)

if "%MODE%"=="verify" goto :verify

if not defined PKG for /d %%d in ("%~dp0..\Pitcher_*") do (
    if exist "%%~d\01_Spinnaker_4.0.0.116" set "PKG=%%~fd"
)
REM Paths may contain parentheses: never expand them inside a parenthesised block.
if defined PKG if not exist "%PKG%\" goto :no_package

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
echo === 4/6 pypinyin (roster names) and Tesseract OCR (Rapsodo numbers) ===
python -m pip install --no-deps "pypinyin>=0.44" || echo [WARNING] pypinyin not installed: type English names by hand.
if exist "%ProgramFiles%\Tesseract-OCR\tesseract.exe" (
    echo Tesseract OCR is already installed.
) else (
    call :install_tesseract
)

echo.
echo === 5/6 install package: model weights and PySpin ===
if not defined PKG call :fetch_package
if not defined PKG if not defined NEED_PACKAGE (
    echo The model weights and PySpin are already installed: no install package needed.
    goto :verify_step
)
if not defined PKG (
    echo [SKIP] No install package found. Put the unzipped Pitcher_* install package next to
    echo        this project, or drag it onto install.bat, to copy the model weights and
    echo        install PySpin.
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
if not exist "Db\pretrain\yolo26m.pt" call :download_detector
echo.
echo === 6/6 check ===
goto :test_env

:verify
call "%CONDA_ACTIVATE%" Pitcher >nul 2>&1
if errorlevel 1 (
    echo [ERROR] The Pitcher environment does not exist. Run install.bat without --verify first.
    goto :fail
)

:test_env
python -c "import torch, mmcv, mmdet, mmpose, mmyolo, mmpretrain; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'mmcv', mmcv.__version__)" || goto :fail
python -c "import PySpin; print('PySpin OK')" || echo [WARNING] PySpin cannot be imported: install Spinnaker 4.0.0.116 (README step 5).
python -c "import pypinyin; print('pypinyin OK')" || echo [WARNING] pypinyin missing: English names must be typed by hand.
python -c "import pytesseract, pygrabber; print('Rapsodo OCR packages OK')" || echo [WARNING] Rapsodo OCR packages missing: the 2D tab cannot list capture cards or read the numbers.
if not exist "%ProgramFiles%\Tesseract-OCR\tesseract.exe" echo [WARNING] Tesseract OCR missing: the Rapsodo numbers cannot be read, the Rapsodo images still show.
REM The pose model and the default person detector (YOLO26m, see Src\pose\person_detector.py).
for %%f in (epoch_210.pth yolo26m.pt) do (
    if not exist "Db\pretrain\%%f" echo [WARNING] Missing model weight Db\pretrain\%%f
)
if "%MODE%"=="verify" goto :done
if defined RETRY_NEXT_START (
    echo [WARNING] The pose model Db\pretrain\epoch_210.pth is still missing: the next start
    echo           runs the install again and retries the download.
    goto :done
)
REM Remember what was installed, so the launchers skip the install until something changes.
call :state
> "%STATE_FILE%" echo state=%STATE%
>> "%STATE_FILE%" echo prefix=%CONDA_PREFIX%

:done
echo.
echo Done. Expected: torch 2.0.1+cu118 CUDA True mmcv 2.0.1
if "%MODE%"=="install" (
    echo Start the program with start.bat.
    pause
)
exit /b 0

:install_tesseract
REM Reads the Rapsodo numbers. A failure only warns: everything else works without it.
where winget >nul 2>&1
if errorlevel 1 (
    echo [WARNING] winget not found: install Tesseract OCR by hand from
    echo           https://github.com/UB-Mannheim/tesseract/wiki to read the Rapsodo numbers.
    exit /b 0
)
echo Installing Tesseract OCR with winget, Windows may ask for administrator rights ...
winget install --id UB-Mannheim.TesseractOCR -e --silent --accept-package-agreements --accept-source-agreements
if not exist "%ProgramFiles%\Tesseract-OCR\tesseract.exe" echo [WARNING] Tesseract OCR not installed: the Rapsodo numbers cannot be read.
exit /b 0

:no_package
echo [ERROR] Install package folder not found: %PKG%

:fail
echo.
echo [FAILED] Installation stopped. See the messages above, and docs\DEVELOPMENT.md
echo          "known environment problems".
if not "%MODE%"=="verify" pause
exit /b 1

:fetch_package
REM No unzipped Pitcher_* folder next to the project. When the pose model or PySpin is missing,
REM download the install package from the link in environment\install_package.txt and unzip it
REM next to the project, then look for the Pitcher_* folder again.
set "NEED_PACKAGE="
if not exist "Db\pretrain\epoch_210.pth" set "NEED_PACKAGE=1"
python -m pip show spinnaker-python >nul 2>&1 || set "NEED_PACKAGE=1"
if not defined NEED_PACKAGE exit /b 0
python Src\tools\fetch_install_package.py
REM Exit code 2: no link configured yet, nothing to retry.
if errorlevel 2 exit /b 0
if errorlevel 1 (
    if not exist "Db\pretrain\epoch_210.pth" set "RETRY_NEXT_START=1"
    exit /b 0
)
for /d %%d in ("..\Pitcher_*") do (
    if exist "%%~d\01_Spinnaker_4.0.0.116" set "PKG=%%~fd"
)
exit /b 0

:download_detector
REM yolo26m.pt is not in every install package; ultralytics fetches it from its GitHub release.
echo.
echo Downloading the default person detector Db\pretrain\yolo26m.pt ...
if not exist "Db\pretrain" mkdir "Db\pretrain"
python -c "from ultralytics.utils.downloads import attempt_download_asset as get; get('Db/pretrain/yolo26m.pt')"
if not exist "Db\pretrain\yolo26m.pt" echo [WARNING] Download failed. Until Db\pretrain\yolo26m.pt exists the program uses YOLOv8-s.
exit /b 0

:state
REM Sets STATE to the MD5 of this file and of the two package lists.
setlocal EnableDelayedExpansion
set "S="
for %%f in (install.bat environment\requirements-lock.txt environment\conda_explicit.txt) do (
    set "H=missing"
    if exist "%%f" for /f "delims=" %%h in ('certutil -hashfile "%%f" MD5 ^| findstr /r /x /c:"[0-9a-fA-F ]*"') do set "H=%%h"
    set "S=!S!!H: =!-"
)
endlocal & set "STATE=%S%"
exit /b 0

:up_to_date
REM Exit code 0 when the last successful install used the current files and its
REM environment folder still exists.
call :state
set "OLD_STATE="
set "OLD_PREFIX="
if not exist "%STATE_FILE%" exit /b 1
for /f "usebackq tokens=1,* delims==" %%a in ("%STATE_FILE%") do (
    if "%%a"=="state" set "OLD_STATE=%%b"
    if "%%a"=="prefix" set "OLD_PREFIX=%%b"
)
if not "%OLD_STATE%"=="%STATE%" exit /b 1
if not exist "%OLD_PREFIX%\python.exe" exit /b 1
exit /b 0
