# Pitch-Skeleton-User-Interface

只需監看 1–5 台 FLIR 即時畫面（不做同步或骨架分析）：雙擊 `start_flir_preview.bat`，操作說明見 [DEVELOPMENT.md〈FLIR 多相機即時預覽〉](docs/DEVELOPMENT.md)。

棒球投手骨架分析系統：雙台 FLIR 高速相機同步錄影，以 YOLO + ViTPose 偵測 2D 骨架，並以雙相機三角測量重建 3D 骨架。

> 開發者／維護者請另外參考 [DEVELOPMENT.md](docs/DEVELOPMENT.md)（環境問題排查、硬體細節、系統設計背景），相機校正細節見 [CALIBRATION.md](docs/CALIBRATION.md)。

程式已依介面、校正、攝影機、骨架與分析分資料夾，舊版工具保留於 `Src/legacy/`；位置與新指令見[DEVELOPMENT.md〈程式目錄與攝影機設定〉](docs/DEVELOPMENT.md)。主程式工具列新增「攝影機設定」，開啟相機後可分別調曝光、增益、白平衡，以及硬體支援的焦距／對焦。

## 安裝

以下步驟會建立與實驗室主機**版本完全一致**的環境（2026-10-07 已在全新環境實測通過）。

### 0. 事先準備

| 項目 | 說明 |
|---|---|
| 作業系統 | Windows 10/11 64-bit |
| 顯示卡 | NVIDIA，驅動版本 **≥ 520**（需支援 CUDA 11.8）。實驗室為 RTX 4090／驅動 560.94。**RTX 50 系列不支援**此環境 |
| 軟體 | [Anaconda](https://www.anaconda.com/download)、[Git](https://git-scm.com/)、[Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)（勾選「使用 C++ 的桌面開發」，部分套件需現場編譯） |
| 不在 git 裡的檔案 | **模型權重**與 **Spinnaker SDK** 打包為 `Pitcher_安裝包_20261205.zip`（約 1.3 GB），放在[雲端硬碟](https://drive.google.com/file/d/1GrrHSHjA5Kr_JK4-HoRQ3q5z9PkIpPyB/view?usp=sharing)，知道連結的人都能下載。解壓縮後內含 `安裝順序.txt`、`01_Spinnaker_4.0.0.116\`、`02_模型權重_Db_pretrain\`。`start.bat` 第一次啟動時會自動下載 |

CUDA Toolkit 不必另外安裝：PyTorch 與 mmcv 使用的是自帶 CUDA 11.8 的預編譯版本。

### 自動安裝：雙擊 `start.bat`

裝好 Anaconda、Build Tools，並 `git clone` 取得程式碼後：

1. 雙擊專案根目錄的 `start.bat`。第一次啟動時，命令視窗會先自動安裝全部套件。專案旁邊沒有安裝包時，會從雲端下載 `Pitcher_安裝包_20261205.zip`，解壓縮到**專案資料夾旁邊**（例如 `C:\Workspace\Pitch-Skeleton-User-Interface` 旁邊的 `C:\Workspace\Pitcher_安裝包_20261205`），再複製模型權重、安裝 PySpin。裝完直接開啟主程式。建立環境要下載數 GB，可能需要數十分鐘；安裝失敗時視窗會停在出錯的步驟。
2. 依第 5 節 a、b，以系統管理員身分安裝安裝包裡的 Spinnaker，並**重新開機**。這一步需要管理員權限和重開機，無法自動完成；裝好之前程式可以開，但不能用相機。

也可以先自己從雲端下載安裝包，解壓縮到專案資料夾旁邊並保留 `Pitcher_` 開頭的資料夾名稱，先裝 Spinnaker 再雙擊 `start.bat`，就不會再下載一次。下載失敗（例如沒有網路）而缺骨架模型時，下次啟動會再試。安裝包的雲端連結、大小與 SHA-256 記在 `environment\install_package.txt`，換新安裝包時要一起更新。

之後每次啟動只會花不到一秒，檢查環境是否已照目前的套件清單裝好；已裝好就直接開程式。`git pull` 後如果 `install.bat` 或 `environment\` 裡的套件清單有變，或 Pitcher 環境被刪掉，下次啟動會自動重裝。`start_calibrate.bat`、`start_flir_preview.bat` 也一樣。

安裝包放在別的地方時，把安裝包資料夾**拖曳到 `install.bat` 上**手動安裝一次即可，之後再用 `start.bat` 啟動。

安裝流程（`install.bat`）會依序：

1. 建立 `Pitcher` 環境。已存在就沿用，所以可以重複執行來修復環境。
2. 安裝鎖定版本的 pip 套件與 `cython_bbox`。
3. 安裝三個 OpenMMLab 子專案。
4. 安裝 `pypinyin`，讓選手名冊能把中文名自動轉成英文名字；沒有 Tesseract OCR 時用 winget 安裝（讀 Rapsodo 畫面上的數字，Windows 可能要求系統管理員權限）。這兩項失敗都只會警告。
5. 專案旁邊沒有安裝包、又缺骨架模型或 PySpin 時，從雲端下載安裝包並解壓縮到專案旁邊。接著把模型權重複製到 `Db\pretrain\`（只複製較新的檔案）；仍沒有預設人物偵測器 `yolo26m.pt` 時，會另外下載。
6. 安裝 PySpin，最後檢查環境是否可用。

全部完成會顯示 `torch 2.0.1+cu118 CUDA True mmcv 2.0.1`，並把這次安裝的環境位置和套件清單的雜湊值記在 `environment\install_state.txt`（不進 git），啟動時就是比對這個檔案。缺 PySpin 或模型權重只會顯示警告，不會擋住啟動；之後再執行一次 `install.bat`（會重新下載），或把安裝包拖到 `install.bat` 上補裝即可。

| 指令 | 用途 |
|---|---|
| `install.bat` | 安裝或修復環境，完成後停住讓你看結果 |
| `install.bat "<安裝包資料夾>"` | 同上，並從指定的安裝包複製模型權重、安裝 PySpin |
| `install.bat --ensure` | 啟動檔使用：需要時才安裝，成功不停住 |
| `install.bat --check` | 只檢查是否需要安裝（結束碼 0＝已是最新、1＝需要安裝），不安裝任何東西 |
| `install.bat --verify` | 只測試環境能否匯入 torch、mmcv、mmpose 等套件 |

想手動安裝或排查問題時，照下面第 1–6 節逐步執行，內容與 `install.bat` 相同。

### 1. 取得程式碼與模型權重

```
git clone https://github.com/ZhengMo1220/Pitch-Skeleton-User-Interface.git
```

從[雲端硬碟](https://drive.google.com/file/d/1GrrHSHjA5Kr_JK4-HoRQ3q5z9PkIpPyB/view?usp=sharing)下載安裝包，把 `02_模型權重_Db_pretrain\` 裡的三個權重檔複製到 `Db\pretrain\`：

```
Db\pretrain\
├─ epoch_210.pth                                                   ← 骨架模型（程式預設使用）
├─ yolo26m.pt                                                      ← 人物偵測（程式預設使用）
└─ yolov8_s_syncbn_fast_8xb16-500e_coco_20230117_180101-5aa5f0f1.pth ← 人物偵測（備用）
```

安裝包裡的 `epoch_210.pth`（1.18 GB）是訓練存下的原檔，含 optimizer 狀態，可以接續訓練。舊安裝包另外附的 `yolov7_x`、`yolov8_x`、`mot17_sbs_S50` 等權重，程式都沒有用到。

人物偵測器預設為 YOLO26m，所需的 `ultralytics` 套件已在鎖定檔中。舊安裝包裡沒有 `yolo26m.pt`，`install.bat` 會自動下載。手動安裝的話，等第 3 節裝好套件後，在專案資料夾執行：

```
conda activate Pitcher
python -c "from ultralytics.utils.downloads import attempt_download_asset as get; get('Db/pretrain/yolo26m.pt')"
```

缺 `yolo26m.pt` 或 `ultralytics` 時，程式會改用 YOLOv8s，並在記錄裡提示。要固定使用某個偵測器，在啟動前設定環境變數，例如 `set PITCH_DETECTOR=yolov8s`。也可以設成 `yolo26l` 或 `yolo26x`，但權重要自己放進 `Db\pretrain\`。對照表在 `Src/pose/person_detector.py`。

### 2. 建立 conda 環境

以下指令**一律在「Anaconda Prompt」中、於專案根目錄執行**。

```
conda create -n Pitcher --file environment\conda_explicit.txt -y
conda activate Pitcher
```

### 3. 安裝 Python 套件

```
pip install --no-deps -r environment\requirements-lock.txt
pip install --no-build-isolation cython_bbox==0.1.5
pip install --no-deps "pypinyin>=0.44"
```

`pypinyin` 是選用套件，只用來把名冊的中文名自動轉成英文名字；沒裝時英文名字要自己輸入。

讀 Rapsodo 數字另外需要 Tesseract OCR（Windows 程式，不是 pip 套件），裝在 `C:\Program Files\Tesseract-OCR`：

```
winget install --id UB-Mannheim.TesseractOCR -e
```

> **一定要加 `--no-deps`**：照清單原樣安裝才會與實驗室環境一致。實驗室環境有兩處刻意保留的版本不一致（刻意不裝 `opencv-python-headless`，因為它會蓋掉有視窗功能的 opencv；`protobuf` 比 onnx 要求的低一版但可正常運作），讓 pip 自動解析依賴會直接報錯中止。

### 4. 安裝專案內的三個 OpenMMLab 子專案

```
cd Src\mmpose_main
pip install --no-deps --no-build-isolation -e .
cd ..\mmyolo_main
pip install --no-deps --no-build-isolation -e .
cd ..\mmpretrain_main
pip install --no-deps --no-build-isolation -e .
cd ..\..
```

### 5. 安裝 FLIR 相機 SDK（Spinnaker 4.0.0.116）

**必須使用 4.0.0.116**，不要到官網下載最新版（原因見本節最後）。

a. 關閉所有相機程式、拔除相機，以系統管理員身分**依序**安裝安裝包 `01_Spinnaker_4.0.0.116\` 內的檔案：

`TeledyneCommonComponentsSetup.exe` → `Spinnaker_GenICam_v140_x64.msi` → `Spinnaker_Binaries_v140_x64.msi` → `Spinnaker_GenTL_v140_x64.msi` → `Spinnaker_Drivers_x64.msi`

（若顯示已安裝，選 `Repair` 或略過；詢問是否安裝驅動程式時選允許。舊安裝包另有 `VCRedist_v140_x64.msi`、說明文件、Python 範例和 GigE 網路相機用的 `GigeVisionInterface.exe`，本專案用 USB3 相機都不必安裝；VC++ 執行階段通常已隨 Build Tools 裝好）

b. **重新啟動 Windows**。之後匯入 PySpin 仍出現 `DLL load failed` 時，再安裝 [Microsoft Visual C++ 可轉散發套件](https://aka.ms/vs/17/release/vc_redist.x64.exe)。

c. 安裝 Python 版 SDK：

```
conda activate Pitcher
pip install "<安裝包路徑>\01_Spinnaker_4.0.0.116\spinnaker_python-4.0.0.116-cp38-cp38-win_amd64.whl"
```

> **為什麼鎖定 4.0.0.116**：PySpin 與 Spinnaker SDK 版本必須完全一致，混搭會出現 `DLL load failed while importing PySpin`。PySpin 的 wheel 也綁定 Python 版本（`cp38` = Python 3.8），而本專案的 OpenMMLab 套件建構於 Python 3.8，較新的 Spinnaker 已不提供 cp38 版本，升級 SDK 等於要整套環境一起升級。

### 6. 驗證

```
conda activate Pitcher
python -c "import torch, mmcv, mmdet, mmpose, mmyolo, PySpin; print(torch.__version__, torch.cuda.is_available(), mmcv.__version__)"
```

預期輸出：`2.0.1+cu118 True 2.0.1`

接上相機後確認偵測得到（若顯示 0 台，先關閉 SpinView 等佔用相機的程式）：

```
python -c "import PySpin; s=PySpin.System.GetInstance(); cs=s.GetCameras(); print('Camera count:', cs.GetSize()); cs.Clear(); s.ReleaseInstance()"
```

> 安裝或執行時遇到錯誤，請先查閱 [DEVELOPMENT.md](docs/DEVELOPMENT.md) 的「環境建置已知問題」。注意：**務必先 `conda activate Pitcher` 再執行任何程式**，直接呼叫環境裡的 `python.exe` 可能載入到其他環境的數學函式庫而當機。

## 執行

在專案根目錄執行（也可沿用進入 `Src\UI_Control` 後執行 `python main.py`）：

```
conda activate Pitcher
python Src/UI_Control/main.py
```

也可以直接雙擊專案根目錄的 `start.bat`，它會自動啟動 Pitcher 環境並切換到正確目錄；環境還沒裝或套件清單有變時，會先自動安裝（見〈安裝〉）。`start.bat`、`start_calibrate.bat`、`start_flir_preview.bat` 都在 cmd 視窗裡執行，程式輸出直接顯示在視窗中；程式無法啟動或異常結束時，視窗會停住讓你看錯誤訊息，按任意鍵才關閉。

| 分頁 | 用途 |
|---|---|
| 相機設定 | 雙相機同步拍照與手動錄影、曝光／增益／白平衡、場地與左右投相機 |
| 2D 投球分析 | 雙相機即時畫面、自動偵測投球並錄影、回放、投球階段與運科數據（主要功能） |
| 3D 骨架回放 | 用外參重建 3D 骨架，算肩髖分離角、手腕速度等，並檢查校正是否符合現場 |
| 雙組比較 | 兩球對齊同一個動作時刻，比較影片、數據與曲線 |

雙相機錄影需接 **GPIO 同步線**（正面相機為 primary），且兩台相機需接在**不同的 USB 控制器**上（單台 179 FPS 約佔 3 Gbps）。

錄好的影片在背景寫入硬碟。這時關閉主程式，會先停止錄影並存檔，顯示「影片寫入中」，寫完才自動關閉，不會遺失影片。

「相機設定」分頁按「錄影」沒有長度上限：錄影中就把每一幀寫到硬碟（約 0.75 GB/秒，需要夠快的 SSD），停止後顯示「影片寫入中 NN%」，完成顯示「影片已儲存」。磁碟快滿或硬碟寫不夠快時會自動停止，已錄到的照樣存檔並說明原因。錄影中程式異常結束或斷電時，影片旁會留下很大的 `.frames` 暫存檔，下次開啟主程式時自動刪除。拍照後狀態列顯示存到哪個資料夾。調整曝光、增益、白平衡時，每台相機的值分開存（`Db\Calibration\<場地代碼>\camera_settings\<序號>.yaml`），換左右投不會互相影響。

### 場地與選手

錄影前在 2D 分頁上方選**場地**（成大牛棚、台鋼牛棚、高雄長庚、實驗室）。場地決定錄影存放的資料夾，也決定使用哪一組相機配置與校正。

再選**選手**。按「名冊」可以新增、編輯選手：

- 輸入中文姓名後，英文名字會依台灣護照拼法自動帶入，例如 林子偉 → `Lin Tzu-Wei`，也可以自己修改。
- 英文名字去掉空白與連字號後，就是錄影資料夾名稱，例如 `LinTzuWei`。
- 選手已經有錄影後，資料夾名稱就固定不變，避免同一人的錄影分到兩個資料夾。
- **身高**（公分，可留白）：2D 頁用它把影像換算成公分與 m/s；留白時長度以「佔身高的百分比」顯示。
- 投球手別可選右投、左投或兩手。右投／左投的選手被選到時，馬上換成該手的相機與設定，投球分析中的「自動偵測」也不會切走。兩手都投的選手登記「兩手」，選到時不改目前的左右投，由「自動偵測」依每一球切換（換手後的第一球不會錄影）。每一球錄影時的手別都存在該球的資料裡，回放與分析不受名冊影響。

沒有登記的選手可以在選手欄右邊直接輸入英文名字；留空則存到 `UnNamed`。舊資料中不知道是誰投的錄影也都放在 `UnNamed`、`UnNamed01`……，回放時在選手選單選「舊資料」即可列出。

### 運科數據（2D 投球分析）

回放一球時，右邊的「運科數據」分頁列出側面影片量得到的數值：

| 類別 | 項目 |
|---|---|
| 時間 | 抬腿最高→著地、著地→最大外旋、最大外旋→出手、著地→出手、最大外旋的時間點（著地 0 %、出手 100 %） |
| 下半身 | 跨步長度、前膝彎曲（著地、出手）、前膝伸直量與最快伸直速度、骨盆最快前移 |
| 軀幹 | 軀幹前傾（著地、出手） |
| 手臂 | 著地時的前臂方向、出手高度、出手點距離、出手時手腕速度 |

- 「參考」欄是職業投手 3D 動作擷取的平均，不是標準值；出處見 [DEVELOPMENT.md](docs/DEVELOPMENT.md)。
- 側面影像量的角度和 3D 約差 5°；左投的膝角可能差 10° 以上（側面相機拍到的是背面）。
- 出手時手被擋住、關鍵幀找不到、或骨架一瞬間認到別人時，相關數值顯示「—」，不用猜的。關鍵幀改了，數值會跟著重算並存進 `*_BRandRapsodo.json`。
- 肩髖分離角、肩外旋等繞身體轉的角度，單靠側面量不準，請看 3D 分頁。

### 3D 骨架回放

按「載入影片」選一球，分析會自動開始（分析過的球直接載入結果，要重算按「重新分析」）。程式會自動挑選**相機位置相符**的外參：和校正當時的畫面比對背景，相機只被轉動過會自動修正，被搬過就不使用，並說明原因。分析完自動檢查校正是否符合現場（相機距離與高度、投手的腳是否踩地、身高、左右肢長度），按「檢查校正與現場」看整張表。沒有適用的校正時不顯示 3D 數值。詳見 [CALIBRATION.md 第 10 節](docs/CALIBRATION.md)。

3D 圖可切換斜前、正面、側面、上方四個視角，地面一格是 0.5 m。

### 雙組比較

按「載入比較影片…」選兩球（上組 A 紫色、下組 B 橘色）。

- **對齊**：按抬腿最高、前導腳著地、肩最大外旋或球離手，兩球都跳到那一刻，並以它為 0 對齊時間；幀率不同的兩支影片也會按時間同步。
- **數據比較**：每一項列出 A、B、差異和差異長條；長條越長代表差得越多（相對於一般投手之間的差距）。最上面列出差最多的三項。點一列會跳到那個時刻，下方曲線換成那一項。
- **曲線**：膝角、軀幹前傾、前臂、手腕速度等隨時間的變化，上方色帶是兩球各階段的時間。
- 2D 側面數據每一球都有；3D 數據要兩球都在 3D 分頁分析過才能選。FC／MER／BR 旁的幀號可以在這裡微調，只影響這次比較。

### Rapsodo

Rapsodo 平板用 HDMI 接到**擷取卡**（例如 AVerMedia Live Gamer），2D 分頁右下的 Rapsodo 區就會顯示平板上的好球帶、位移圖、球的旋轉畫面，以及 OCR 讀到的球速、轉速、旋轉效率與旋轉方向。只要擷取卡接著，程式一開就會一直顯示，不必等錄到一球。

- **來源**：Rapsodo 區上方的「來源」選單列出電腦上的影像裝置。程式會記住上次的選擇；從沒選過時自動用名稱像擷取卡的裝置（網路攝影機、手機鏡頭、OBS 虛擬鏡頭不會被選到）。打開選單時會重新列出裝置，選「不使用」就停止讀取。
- **平板要橫放、全螢幕顯示 Rapsodo**。程式會自己找出平板畫面在擷取影像中的位置，平板畫面兩側有黑邊，或擷取卡把畫面壓扁，都能對準。直放的平板（例如在「照片」直向播放錄好的 Rapsodo 影片）無法對準，來源選單下方會用灰字提示。沒接上、被其他程式占用、找不到畫面時，也會在這裡說明。
- **球速單位**：「來源」旁的「球速單位」選單要和 Rapsodo 畫面上的單位一致（km/h 或 mph，預設 km/h）。單位不對時，數字會被擋掉或讀錯。程式會記住這個選擇。V／H 位移跟著換（km/h 用 cm，mph 用 inch）。存下的數字一律換算成 km/h 與 cm。
- **數字只在 Rapsodo 換新數字時才讀**，每次約 2 秒。同一個畫面要讀兩次、球速一致才算一球，所以數字約在畫面停住後 4 秒出現。讀不準的欄位寧可空白，不寫錯的數字。在 Rapsodo 的列表點回先前的球，不會重複記錄。剛開程式時 EasyOCR 要載入幾秒（第一次要先下載約 100 MB 模型），這段時間只有畫面、沒有數字。
- 只有在「即時」分頁時才顯示即時畫面、「來源」與「球速單位」選單；「回放」「關鍵幀標註」分頁顯示回放那一球存下的 Rapsodo 資料，標題列改成「第 N 球到第__球」。三張圖並排、等高，盡量放到整個 Rapsodo 區的寬度。
- 錄到一球時，Rapsodo 畫面和數字存進該球的 `*_BRandRapsodo.json`。數字只採用投球後才讀到的，避免把上一球的數字算到這一球；從清單載入的舊影片不會被寫入目前平板上的畫面。

## 相機校正

第一次到場請依 [CALIBRATION.md 第 9 節〈實際校正操作單〉](docs/CALIBRATION.md) 執行：列出內參、各種外參方法、道具、照片數、左右投相機設定，以及最後場地原點／坐標軸與實尺驗證。校正精靈的棋盤格預設為 **8 × 5 內角點、每格 80 mm**，用別的板子請在畫面上改；木框的尺寸與夾角（約 87°）已內建，可以直接做外參。

新架設或移動相機後需要重新校正。每個場地的校正分開存，結果自動存到 `Db\Calibration\<場地代碼>\`。校正中心上方可選場地、輸入日期，預設帶入主程式「相機設定 → 場地與左右投相機」的設定；場地與日期兩邊共用，在校正中心改了，切回主程式時主程式也會跟著改（錄影中不換場地與手別）。日期只在選的當天有效，隔天開啟會回到今天，避免校正結果存進舊日期的資料夾。校正中心也可選投球手別（與主程式共用），正面 CF／側面 CS 序號依這個手別自動帶入；校正工具的相機設定頁也能切換右投／左投。錄影時會把當下的校正值一起存進該筆錄影資料夾。

雙擊專案根目錄的 **`start_calibrate.bat`** 開啟「校正中心」，所有校正方法都在這個視窗裡點選：

| 項目 | 方法 |
|---|---|
| 內參（每台相機各做一次） | 即時拍攝棋盤格；或讀取已拍好的照片資料夾 |
| 外參（選一種） | **RoMa（不需道具，用當天錄影，研究測試中）**；校正桿手點（學姊方法）；校正桿 3D 驗證（學姊 03）；棋盤格 PnP／8Points；木框 PnP；雙棒八球 8-point |
| 其他 | 手動座標標註（原點、XYZ 方向、已知長度；只是標註，不能單獨當作外參） |

拍內參時板子要上下、左右、斜向都傾斜；只朝同一方向轉時程式會警告（fx 會算不準）。

**用 RoMa 做外參**（第一次使用前需安裝 `Roma` 環境，見 [docs/CALIBRATION.md 第 8 節](docs/CALIBRATION.md)）：

1. 校正中心選「即時拍攝棋盤格」→「開啟」（外參方法預設「先不做」），完成兩台內參。
2. 校正中心選「RoMa」，按「加入錄影資料夾…」選當天的錄影（例如 `Db\Record\NCKU_Bullpen\<日期>\LinTzuWei`），勾選「存成目前的外參」，按「開始計算」。

**木框 PnP**：需要先有兩台內參。拍 5 組以上、每組換 20–30° 傾斜角度的木框照片（至少一組直立放在平地上），或在主程式「相機設定」手動錄影（擺好停 1 秒、換角度再停 1 秒）後匯入錄影資料夾；角點自動辨識，算完會檢查相機高度、距離、夾角與投手身高是否符合現場。結果存到 `Db\Calibration\<場地代碼>\wood_frame\<日期>_CF<序號>_CS<序號>\`，3D 分頁會自動列出並比對相機位置。2026-12-10 成大牛棚的實測結果見 [CALIBRATION.md 第 4 節](docs/CALIBRATION.md)。

**雙棒八球**：同樣需要兩台內參，結果存到 `two_rods\` 底下的同名資料夾，3D 分頁也會列出；尚未用實體相機驗證。

**相機一被碰到，外參就要重做**（只轉動的話程式可以修正）。同一天做第二次會存到 `…_2`，不會蓋掉前一次，早上錄的球仍用早上的校正。

各方法的操作細節、舊的分步工具，見 [docs/CALIBRATION.md](docs/CALIBRATION.md)。

## 資料夾結構

```
Db\                      ← 不在 git 裡
├─ pretrain\             模型權重
├─ Players\players.json  選手名冊（中文姓名、英文名字、資料夾名稱、投球手別、場地）
├─ Calibration\          相機校正結果，每個場地一個資料夾
│   └─ <場地代碼>\        NCKU_Bullpen、TSG_Bullpen、KCGH、Lab
│       ├─ Intrinsics\Intrinsic_<日期>\              內參（每天一個資料夾）
│       ├─ chessboard|wood_frame|two_rods\<日期>_CF<序號>_CS<序號>\   外參
│       ├─ pitch_camera_profiles.json               左右投的正面／側面相機序號
│       ├─ camera_settings\<序號>.yaml              每台相機的曝光、增益、白平衡、鏡頭
│       ├─ sessions\     每次校正的照片與紀錄（<日期_時分秒>_<方法>_SN<正面>_SN<側面>）
│       └─ photos\       「相機設定」分頁拍的照片（<日期_時分>\cf_<序號>、cs_<序號>）
├─ Record\               投球錄影與分析結果（只放投球）
│   └─ <場地代碼>\<日期>\<選手資料夾>\<日期_時分>_P<球號>\     選手資料夾例：LinTzuWei、UnNamed01
│       ├─ CF_<日期_時分>_<選手資料夾>_P<球號>.mp4 / CS_….mp4   正面／側面原始影片
│       ├─ CF_*.json / CS_*.json      骨架偵測結果
│       ├─ *_BRandRapsodo.json        球離手與 Rapsodo 資料
│       ├─ recording_context.json     錄影當下的選手、場地、相機序號
│       ├─ calibration*.json          錄影當下的校正值（有哪種校正就存哪種）；*_turned.json 是依相機轉動量修正過的
│       └─ *_keyframe_labels.json     手動標註的關鍵幀（2D、3D 分頁共用）
├─ ManualRecord\         「相機設定」分頁手動錄影（<日期_時分秒>\CF_*.mp4、CS_*.mp4，沒有長度上限）
└─ Rapsodo\              Rapsodo 平板擷取與 OCR 輸出
install.bat              安裝 Pitcher 環境；start*.bat 啟動時會自動呼叫（見〈安裝〉）
start*.bat               雙擊啟動主程式、校正中心、FLIR 預覽
environment\             環境版本鎖定檔；install_state.txt 記錄上次安裝（不進 git）
Src\UI_Control\          主程式視窗
Src\calibration\         校正工具（校正中心、木框、雙棒；chessboard_cross：棋盤格；roma：RoMa 外參）
docs\                    開發文件
```
