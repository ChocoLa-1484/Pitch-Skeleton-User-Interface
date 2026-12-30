# 開發者筆記

給要重建開發環境、除錯、或接手維護這個專案的人看。使用者安裝步驟請見 [README.md](../README.md)；AI 助手的協作規範與問題追蹤表請見 [TODO.md](TODO.md)。這份文件記錄「為什麼」——每個已知問題的成因與排查過程，方便日後遇到類似狀況時參考。

最後更新：2026-10-07

---

## 目前狀況一覽（2026-09-21）

**可以正常使用的功能**
- 環境已建置完成（conda 環境 `Pitcher`），程式可正常啟動
- 雙相機即時擷取（需接 GPIO 同步線）、自動投球偵測、自動錄影
- 2D 分頁「雙影片模式」回放分析（同時選 CF + CS 兩支影片）

**目前不能用 / 有風險的功能**
- 2D 分頁單獨選「正面 CF」影片：系統會拿正面影片去做側面專用的分析，**算出來的角度數據沒有意義，但畫面不會有任何警告**（P1-001）→ 暫時請只選 CS（側面）影片
- **回放模式每次都會重跑分析**，即使該影片先前已分析過、資料夾裡已有 JSON。原因是 2D 分頁根本沒有實作「讀取已存結果」的功能（3D 分頁有）（P1-003）
- **點選另一支影片，載入的可能還是前一支**。原因是選取狀態在載入後被強制清除，造成狀態混亂（P1-004）
- **「肩最大外旋」與「球離手」兩個關鍵幀常常空白**。程式要求最大外旋角超過 140 度才會顯示，未達門檻就不觸發。尚未釐清是動作真的沒到、還是估測不準（P1-005）
- 3D 分頁的 3D 重建：舊錄影使用程式內建的舊設備參數，精度存疑；2026-10-07 起新錄影會改用錄影當下的校正值（P2-001）

**硬體評估**
2026-09-22 已完成 GPU 資源量測，詳見 [HARDWARE_EVALUATION.md](HARDWARE_EVALUATION.md)。簡言之：顯存綽綽有餘（8 路只要 2.9 GB），但單路推論 44 FPS、5 路共用一張卡每路只剩 8.8 FPS——不過系統本來就設計成「即時只錄影、分析事後跑」，所以這不影響實際使用。

**最近修好的**
- 2026-09-22：2D 分頁「單影片模式」跑完分析會跳錯誤視窗的問題已修復（問題編號 P1-002）。現在單選一支影片也能完成分析、正常偵測關鍵幀。

**2D 分頁該怎麼操作（暫行建議）**
1. 執行 `cd Src\UI_Control` 然後 `python main.py`
2. 切到「2D」分頁，右側選「回放」頁籤
3. 在影片樹狀清單中選取影片。兩種方式都可以：
   - **同時選 CF + CS 兩支**（按住 Ctrl 點選）→ 雙影片模式，左右各顯示正面/側面，分析用側面那支
   - **只選一支**（單影片模式）→ **請務必選 `CS_` 開頭的側面影片**。選 CF（正面）雖然能跑完，但分析結果無意義（見 P1-001）
4. 勾選「檢視骨架影片」開始分析
5. 分析完成後，下方「前導腳著地 / 肩最大外旋 / 球離手」三個按鈕會變成可點擊，按下可跳到對應畫面
6. 播放控制：空白鍵播放/暫停、A 上一幀、D 下一幀

> 為什麼一定要選兩支？因為系統的生物力學分析（肩髖分離角、肩外旋角等）設計上只從**側面**視角計算。選兩支時系統會自動用 CS（側面）那支做分析；只選一支時系統會把它同時當成正面和側面用，若選到 CF 就會分析錯對象。

**接下來的工作順序**
1. 修好 2D 分頁的兩個問題（P1-001、P1-002）
2. 比對新舊兩版骨架偵測程式（`detect_skeleton.py` vs `detect_skeleton_new.py`），決定要怎麼收拾這個未完成的重構
3. 相機校正：流程已整理完成、輸出統一存到 `Db\Calibration`（2026-10-07），待正式現場校正
4. GB10 主機的相機連接測試（等實體機器到手）

---

## 環境建置已知問題

### SSL 憑證驗證失敗（`CERTIFICATE_VERIFY_FAILED`）

**症狀**：`pip install` / `conda install` 全部失敗，錯誤訊息包含 `unable to get local issuer certificate`。

**成因**：部分防毒軟體（例如 Avast）的「網頁守衛 / HTTPS 掃描」功能會攔截所有 HTTPS 連線，用自己生成的根憑證重新簽發，藉此掃描流量內容。這張憑證會被加進 Windows 系統信任庫（瀏覽器、`curl` 因此不受影響），但 Python 生態系（`pip`、`conda`）預設只信任 `certifi` 套件內建、與系統信任庫完全獨立的公開憑證清單，不認得防毒軟體臨時生成的憑證，因而拒絕連線。

**解法**：到防毒軟體設定裡關閉 HTTPS/SSL 掃描（Avast 路徑：主畫面齒輪圖示 →「設定」→「隱私」→「網頁守衛」→ 關閉「啟用 HTTPS 掃描」）。這是最徹底的解法，關閉後所有 Python 工具鏈都會恢復正常，不需要額外的憑證合併或環境變數設定。

### `libiomp5md.dll` 不可刪除

**症狀**：`ImportError` / `OSError: Error loading "...\nvfuser_codegen.dll"`，torch 完全無法 import。

**成因**：舊版 README 曾指示刪除 `anaconda3\envs\<env>\Lib\site-packages\torch\lib\libiomp5md.dll` 以消除一則 OpenMP 重複載入的 warning。這個指示可能是針對更早期的 torch 版本寫的——當時 torch 內部沒有用到 nvfuser，刪除該檔案只會消除警告。但目前使用的 torch 2.0.1 版本中，`nvfuser_codegen.dll` 依賴這個檔案，刪除後會導致 torch 整個 import 失敗。

**解法**：不要刪除這個檔案。若已誤刪，執行 `pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118 --force-reinstall --no-deps` 重新安裝即可恢復。

### `opencv-python-headless` 覆蓋 GUI 版 opencv

**症狀**：`cv2.imshow`、`cv2.namedWindow` 等視窗顯示功能消失或報錯，但 `import cv2` 本身不會出錯。

**成因**：`mmpretrain` 的可選相依套件 `albumentations`（資料增強函式庫）依賴 `opencv-python-headless`（無 GUI 功能的精簡版），pip 安裝時會用它覆蓋掉先前裝好的 `opencv-python`（完整版）。這套系統的 GUI（`cv_utils/cv_thread.py`、`pitch_widget.py` 等）需要完整版才能正常運作，且核心功能不依賴 `albumentations`。

**解法**：
```
pip uninstall -y opencv-python-headless
pip install --force-reinstall --no-deps opencv-python==4.8.1.78
```

### EasyOCR 在 torch 之後載入時 `OMP: Error #15`

**症狀**：Rapsodo OCR 初始化時程式直接結束，訊息為 `OMP: Error #15: Initializing libiomp5md.dll, but found libomp.dll already initialized`。

**成因**：conda 的 numpy 用 MKL（LLVM OpenMP `libomp.dll`），torch 帶 Intel OpenMP（`libiomp5md.dll`）。torch 載入後第一次呼叫 `np.linalg`（EasyOCR 透過 scikit-image 會用到）就會兩套 OpenMP 衝突而中止。

**解法**：`RapsodoMetricsOCRV2/modes/base_ocr_reader.py` 的 `_import_easyocr()` 在匯入前設 `KMP_DUPLICATE_LIB_OK=True`，與 `calib.py`、`calibrate.py` 相同。另外 `pygrabber`（列出擷取卡名稱）必須用 0.1：0.2 在 Python 3.8 無法匯入。

### vispy / PySpin DLL 衝突

**症狀**：`RuntimeError: Could not import backend "PyQt5": DLL load failed while importing QtOpenGL`。

**成因**：若在 `import PySpin`（FLIR 相機 SDK）之後才呼叫 `vispy.use('pyqt5')` 鎖定 Qt 後端，PySpin 附帶的第三方 DLL 會污染 Windows 的 DLL 搜尋路徑，導致 Qt 之後載入 `QtOpenGL` 時抓到不相容的版本。已透過二分法排查確認：問題不是 PySpin 本身，而是「PyQt5 已載入 + PySpin 載入」這個組合疊加時才會觸發。

**解法**：`vispy.use('pyqt5')` 必須在檔案最上方、任何會匯入 PySpin 的模組之前執行。目前 `main.py` 已依此順序修正。若新增其他程式進入點（entry point）也需要遵循相同順序。

### 執行路徑錯誤導致 `FileNotFoundError`

**症狀**：`FileNotFoundError: [Errno 2] No such file or directory: '..\mmyolo_main\configs\...'`

**成因**：`utils\model.py` 中的模型設定檔路徑使用相對路徑（如 `..\mmyolo_main\configs\...`），這些路徑假設程式是從 `Src\UI_Control` 目錄本身執行的。若從專案根目錄執行 `python Src\UI_Control\main.py`，相對路徑解析基準不同，會找不到檔案。

**目前解法（2026-10-14）**：模型與相機設定改用 `Src/paths.py` 的絕對資源路徑，可從專案根目錄執行 `python Src/UI_Control/main.py`。模組已依功能拆分，詳見本文件〈程式目錄與攝影機設定〉。

### FLIR SDK（PySpin）為隱性必要相依套件

`camera_objects/__init__.py` 設計上會在沒有 PySpin 時優雅跳過 FLIR 相關類別的匯出，但 `cv_utils/cv_thread.py` 目前無條件匯入 `FlirCameraSystem`，因此實務上 PySpin 是必要相依套件，即使不接 FLIR 相機也需要安裝，否則整個 GUI 無法啟動。

若沒有官方安裝檔，且電腦上其他 conda 環境已裝過 PySpin，可直接複製該環境的 `Lib\site-packages\PySpin\` 與對應的 `spinnaker_python-*.dist-info` 資料夾過來，前提是兩邊 Python 版本一致。

## 相機硬體相關

### 相機校正

校正流程、各種校正方法與量測工具，統一整理在 [CALIBRATION.md](CALIBRATION.md)。

### `camera_widget.py` 的 `model` 參數已移除

`PoseCameraTabControl.__init__` 目前簽名為 `def __init__(self, parent=None)`，不再接受 `model` 參數（第 17-18 行殘留了被註解掉的 `self.model = model` 與 `self.init_pose_estimater()`，是重構未完成的痕跡）。目前相機分頁純粹負責畫面預覽與錄影，不涉及即時骨架推論，呼叫端（`main.py`）需對應使用 `PoseCameraTabControl()`（不帶參數）。

### 相機規格參考（`camera_config/*.yaml`）

- 解析度 1920×1084，179fps，`BayerRG8` 原始格式（需程式端做色彩還原，對應 UI 上的曝光/紅色/藍色調色滑桿）
- 透過 GPIO 硬體訊號線做多相機同步觸發：`camera1`（正面）在 `DualFlirSystem.__init__` 中被設為 Primary（`configure_gpio_primary()`，輸出 `ExposureActive` 訊號），`camera2`（側面）被設為 Secondary（`configure_gpio_secondary()`，由 `Line3` 接收觸發），非純軟體時間戳記同步
- **已實測驗證**：僅接 USB 資料線、未接 GPIO 同步線時，Secondary 相機會因等不到觸發訊號而逾時（`Failed waiting for EventData on NEW_BUFFER_DATA event`）；接上同步線後雙機可正常同步擷取畫面
- **開始順序與配對**（2026-12-26 起，`DualFlirSystem.get_grayscale_images`）：先開始側面（等觸發），再開始正面（送觸發）；之後用兩台相機自己的時間戳確認每一對是同一瞬間拍的，其中一台掉了一張時，跳過另一台的那一張（`pair_clock.py`）。以前順序相反，影片會錯開，見〈兩台相機的時間差〉
- 目前程式僅支援兩台相機（正面 + 側面各一），無第二支側面相機（論文原始架構為 2 側面 + 1 正面）的處理邏輯

## 背景：系統設計依據

此系統的演算法設計對應學長姐碩士論文：《基於2D-to-3D Diffusion-Transformer網路之棒球投球骨架動作切分及動作分析》（施邑穎，國立成功大學人工智慧科技碩士學位學程，指導教授連震杰）。

- 原始硬體架設：3 部高速工業相機（2 側面 + 1 正面）+ Rapsodo Pro 2.0 投球追蹤系統（獨立設備，量測結果未納入本系統演算法）
- 核心流程：雙攝影機校正（Zhang's method）→ YOLOv11+ViTPose 2D 骨架偵測 → 三角測量重建 3D 骨架 → 投球四階段切分（Foot Contact / Maximum External Rotation / Ball Release）→ 生物力學參數計算（肩髖分離角、肩外旋角、手腕速度等）
- 系統架構採「即時擷取（Live）」與「離線分析（Replay）」分離設計，避免即時運算拖慢影像擷取效能

### 鏡頭規格（論文表 22）

| 位置 | 型號 | 焦距 | 光圈 | 用途 |
|---|---|---|---|---|
| c1, c2（側面 ×2） | KOWA LM8HC | 8mm | F/1.8 | 視角較大，完整涵蓋投手從抬腿到跟隨動作的整個過程 |
| c3（正面） | KOWA LM50HC | 50mm | F/1.4 | 較高人體解析度，提升關節辨識品質 |

> 曾誤判正面鏡頭為 75mm——那是設備交接清單裡的庫存/歷史紀錄，非論文正式採用規格。查證鏡頭焦距等硬體規格時，以論文本文為準，交接清單僅供財產追蹤參考。

### GUI 分頁與即時操作的實際對應關係

依交接文件《交接程式操作文件_Ui》第 10 節：**`Src/UI_Control/widgets/camera_widget.py`（「2D 相機」分頁）目前入口未啟用**，是獨立於主流程之外的備用實作。真正的雙攝影機即時操作、自動投球偵測、自動錄影，是整合在 **「2D」分頁**（`PosePitchTabControl`，即 `pitch_widget.py`）裡的 `cameraCheckBox`（開啟相機）/`startPitchCheckBox`（開始投球）等控制項。

雙視角畫面的左右對應（追蹤自 `cv_thread.py` → `DualFlirSystem.get_grayscale_images()` → `pitch_widget.py updateFrame()`，並經論文原文「介面左上方提供正面攝影機與側面攝影機之同步播放畫面」交叉驗證）：

| 畫面位置 | UI 元件 | 對應相機 | 序號 |
|---|---|---|---|
| 左邊 | `FrameView` | 正面攝影機（camera1） | `25462483` |
| 右邊 | `FrameView_2` | 側面攝影機（camera2） | `25462481` |

## Git 歷史說明

本專案原始 git 歷史（47 個 commit，2024-07-30 ～ 2024-10-12）為前一位貢獻者所建立，commit 訊息多為概略性的 `fix bug`。約 2024-10 之後至此份程式碼被複製交接為止的開發進度未曾提交版本控制，是透過 USB 直接複製取得，因此這段時間的變更沒有逐次的 commit 紀錄可供追溯。

## 2D／3D 回放、分析 JSON 與 3D 公制模式（2026-10-11）

> 原為 `MAIN_REPLAY_FIX.md`（作者 ChocoLa-1484），內容未改寫。該次的修正清單移到 `TODO.md` 的 PR #1 紀錄。

從專案根目錄執行：

```powershell
conda activate Pitcher
python Src/UI_Control/main.py
```

### 輸出位置

2D 分析播放到最後一幀，或單影片掃描完成後，結果寫在**影片所在資料夾**：

- `<影片檔名>_BRandRapsodo.json`：FC／MER／BR、原有 ROI／OCR，以及分析 FPS、幀偏移與分析幀數。
- `<影片檔名>.json`：該相機實際已有的骨架。2D 流程主要分析側面，正面沒有資料時不會產生假的完整骨架。

介面顯示「分析 JSON 已儲存」表示完成；「JSON 儲存失敗」可將游標放在提示上查看原因。

播放列新增「重新分析」與「儲存 JSON」。重新分析會保留已有骨架、重算關鍵幀，播完自動儲存；儲存按鈕也可立即寫出目前已有的部分分析。載入舊事件檔後，若要使用修正後的 MER／BR 偵測，請按「重新分析」。

骨架 `frame_number` 沿用原有回放時間軸；新事件檔的 `Analysis.pose_frame_number_space` 與 `frame_offset` 明確記錄對應方式。棋盤量測讀取新格式時會換回原始影片幀。舊資料沒有這段 metadata，使用前仍需確認同步。

### 驗證

```powershell
conda run --no-capture-output -n Pitcher python -m unittest discover -s Src/UI_Control/tests -p test_pitch_replay.py -v
```

以 P05 既有側面骨架重跑：準備幀 50、FC 候選 95、MER 124、BR 138；這是驗證分析流程可運行，並非人工確認事件時間。既有 FC 95 仍可能早於真正落地，校正量測應逐幀目視核對。測試匯出使用暫存資料夾，不改寫原始影片資料。

此次修正沒有把原 2D 的固定像素倍率改成棋盤公制量測。校正後的同一後腳位移請使用 [CALIBRATION.md 第 6 節〈main_metric.py 公制量測入口〉](CALIBRATION.md)。

### 3D 回放與棋盤外參

> **2026-12-25 起**：「校正設定」的「可用校正」預設「自動」，依場地與這一球的相機序號列出棋盤格、木框、雙棒外參，並比對背景選相機位置相符的一份（`widgets/calibration_choice.py`、`Src/calibration/camera_position.py`）；分析完自動檢查是否符合現場（`environment_check.py`）。規則見 [CALIBRATION.md 第 10 節](CALIBRATION.md)。以下保留方法與量測定義；要自己指定檔案時選「自己指定（下方欄位）」。
>
> 比對與檢查在背景執行緒做（`BackgroundJob`），每個結果帶編號：換球、換校正或改設定後，前一次的結果一律丟掉。新增會在背景跑的工作時要照做，否則慢半拍的結果會寫進下一球的資料夾。工作做完要放掉影像（一球約 7.5 GB）。

3D 頁上方新增 **PnP 棋盤校正／8Points 棋盤尺度／舊版估算**。檔案分別為：

```text
Db/Calibration/chessboard/pnp/stereo.json
Db/Calibration/chessboard/8point/stereo.json
```

1. 載入 CF／CS 兩段影片。檔名必須能識別相機，影片尺寸須符合各自內參，兩片 FPS 須相同。
2. 選擇方法；可按「選擇外參」換成另一組棋盤流程產生的 `stereo.json`。相機位置、鏡頭設定須與校正時相同。
3. 確認「第二片偏移」、初始站立幀與左右後腳，再按「套用校正」。偏移定義是 **側面影片實際幀 = 正面影片幀 − 偏移**，預設「自動」（見〈兩台相機的時間差〉），取消勾選可自己設定。影片順序可 CF／CS 或 CS／CF，外參方向會按檔名處理。
4. 按「處理和儲存」從第 0 幀分析。播放到最後一幀自動儲存，也能中途按「儲存分析 JSON」。切換校正或同步設定會清除先前重建與事件，避免混用結果。
5. 回放確認 FC／MER／BR；需要修正時，移到正確幀並按「設為 FC／MER／BR」，再儲存。這些按鈕不會把沒有雙目骨架的幀變成有效公制量測；若缺骨架，需重新處理原始影片。

「載入處理過的影片」會先讀取所選方法的骨架輸出，否則讀取原始 `<影片名>.json`。有同步 metadata 時會轉換回來源幀，再轉成目前時間軸。缺少 metadata 的舊骨架依〈舊骨架檔的時間軸〉判斷。只有校正內容、影片來源／修改時間、偏移、FPS、初始幀與後腳設定相同，才恢復儲存的 3D 結果。

MER／BR 圖像場景現在由對應視窗持有；沒有可用 3D 數值或疊圖失敗時仍顯示原影片。片尾 BR 不需要等後七幀，未確認的候選也會保留，JSON 的 `mer_confirmed`／`br_confirmed` 記錄是否確認。

#### 尺度與量測定義

- PnP／8Points 讀取校正的 **K、畸變、R、毫米 t**，去畸變後三角化；3D 座標保存為公尺，以 CF 相機光心為原點。不再套用舊的 21.556／21.56 倍率。
- FC 顯示你確認的「初始後腳腳跟 → FC 時同一後腳腳跟」**三維直線位移**；右腳 HALPE 25、左腳 24。沒有地面標定，因此不是地面投影距離。
- 左右投：膝、腳踝取前腳（右投左腳、左投右腳），手腕、手臂角取投球手。左投視為右投的鏡像，同一個動作的數值左右投相同。輸出欄位沿用舊名，`left_knee_3d` 其實是前腳膝角。
- BR 的距離是「初始後腳腳跟 → BR 投球手腕」三維直線距離，不是投球方向的水平 extension。速度是前後 0.02 秒內位置擬合曲線的斜率（`Src/analysis/joint_speed.py`），用影片實際 FPS，不跨越缺幀。2026-12-25 以前固定除以 0.014 秒（71 fps），180 fps 的錄影速度只剩 40 %。
- 三張關鍵幀圖上的「肘彎曲」「前膝彎曲」是 3D 關節角（0° 為伸直），和雙組比較的 3D 數值相同；其中一個關節沒有 3D 座標就不寫。前腳彎曲的方向正對正面相機，圖上看到的夾角會小很多（出手時圖上 0–26°，3D 是 33–54°）。
- MER 面板顯示「手臂平面法向量與軀幹軸夾角」，不是臨床肩外旋角。肩髖分離角改用垂直於軀幹軸的平面，避免把相機 XZ 平面誤當地面。
- 肩髖分離角的正負號：**肩線還在髖線後方（髖先轉開）為正**，左右投、各種校正方式都相同。公式在 `Src/analysis/body_angles.py`，兩種 3D 檢視器共用；舊版估算（F 矩陣）投影到側面相機的水平面。
- 舊結果：3D 分頁存檔的 `Analysis.value_rules` 目前是 3（`Src/analysis/saved_pitch.py` 的 `VALUE_RULES`）。1／沒有欄位：棋盤格校正的分離角正負號相反、左投取錯手腳；2：速度固定用 71 fps、關節用 3 px 篩選。在 3D 分頁開啟時用已存的骨架重算並存回，關鍵幀不變。
- 每點須兩相機信心值至少 0.5、兩條視線相差 ≤ **40 mm**、兩相機正深度、交會角 ≥ 1°。不合格點輸出 `null`，相關距離顯示 `--`，不會用預期 60–70 cm 調整尺度。原本的 3 px（投手丘上約 7 mm）比人體本身的差異還嚴：同一個肩、髖從正面與側面看相差 2–3 cm，實際尺寸的校正因此只留下 42 % 的關節、幾乎沒有數值；40 mm 留下約 95 %，仍能擋掉左右肢認錯。
- 自動事件時刻使用 CS 影像（`Src/analysis/pitch_events.py`，左右投同一套規則、關節左右對調）：抬膝、前腳踝穩定、前臂方向，規則見〈2D／3D 回放、關鍵幀與 3D 分析設定〉。它與 3D 數值有效性分開，不是球體離手偵測。所有事件都建議逐幀確認。
- 左投：側面相機拍到的是背面，後擺到出手前幾幀，手臂被頭擋住。BR 用手臂從頭後面出來時的前臂角度推回；MER 或 BR 標「候選」時請逐幀確認，BR 是候選時手腕的速度與位置不顯示。2026-12-08～10 的 4 球左投，BR 與逐幀目視的出手範圍相差 3 幀（17 ms）以內（見 TODO P1-020）；都是沒拿球的模擬投球，還沒有用真正的球驗證。

目前校正仍需同場景實尺檢核，低重投影誤差本身不能保證絕對尺度準確。相機移動、同步誤差、腳跟遮擋及骨架誤認都可能造成偏差。需要人工標記四張原圖或地面距離時，使用 `main_metric.py` 的獨立量測頁。

#### 3D 輸出

輸出位於影片資料夾；方法後綴為 `pnp`／`8point`／`legacy`，不同方法互不覆蓋：

| 檔案 | 內容 |
| --- | --- |
| `<第一影片名>_<方法>_3D.json` | 公制模式：`metric_pose_3d_v1`，逐幀公尺座標、各點品質、內外參快照與 SHA-256、同步資訊。舊版模式保留座標 record list。 |
| `<第一影片名>_<方法>_analysis.json` | 每幀角度／速度與分析覆蓋幀號、來源及量測定義。 |
| `<第一影片名>_<方法>_keyframes.json` | FC／MER／BR 與畫面一致的 cm、m/s、角度；已移除原本額外的 0.818 倍率。 |
| `<各相機影片名>_<方法>_poses.json` | 2D 骨架及其播放時間軸 metadata；不覆寫 2D 頁的原骨架。 |

公制 3D JSON 是含 metadata 的物件，與舊版 list schema 不同。「雙組比較」頁的 3D 模式不讀 `_3D.json`，而是讀修改時間最新的 `CF_…_<方法>_keyframes.json` 與同方法的 `_poses.json`（幀偏移取自 poses 的 `Analysis.frame_offset`）；沒有方法後綴的舊檔仍可讀。數值與曲線直接用 3D 頁存的 `_keyframes.json`、`_analysis.json`，不自己重算；手別取自該球的結果或 `recording_context.json`。兩球的校正方法不同（實際尺寸／F 矩陣）時會提示不能直接比距離與速度。需要重算的舊結果不顯示數值，會提示先到 3D 分頁開啟該球。2D 模式讀哪個事件檔見〈雙組比較〉。每個檔案皆採暫存後替換，非有限數值轉為 `null`。載入失敗會顯示原因，不能改用舊倍率冒充公制結果；儲存失敗可按按鈕重試。

#### 3D 回歸驗證

```powershell
conda run --no-capture-output -n Pitcher python -m unittest discover -s Src/UI_Control/tests -p test_video_3d_replay.py -v
```

測試涵蓋畸變、CF／CS 順序、尺度、逐點品質淘汰、缺幀速度、片尾 BR、場景生命週期、自動匯出、儲存重試、校正切換與結果恢復。合成投影驗證演算法與單位；不代表實際相機已達同等量測精度。Qt 測試使用 offscreen，無法驗證 Windows 畫面上的 OpenGL 3D 骨架渲染。

2026-10-11 驗證：14 項 3D、16 項 2D 回放、15 項棋盤幾何、10 項公制量測測試通過。P05 既有骨架的 3D 頁候選為 FC 95、MER 124、BR 138，三張原圖皆可回放並匯出。因既有 CF 骨架稀疏，FC 距離保持 `null`；請載入原始影片重新處理，且目視確認 FC，不能把候選幀視為真實落地時刻。

## 程式目錄與攝影機設定（2026-10-14）

> 原為 `PROJECT_LAYOUT.md`（PR #3，作者 ChocoLa-1484），2026-10-14 併入本文件；校正程式依使用者要求集中到 `Src/calibration/`。

2026-10-14 起，介面與運算／硬體模組分開。資料、錄影與既有校正仍存於 `Db/`。

| 目錄 | 用途 |
|---|---|
| `Src/UI_Control/` | `main.py`、`main_metric.py` 等主程式 GUI 入口 |
| `Src/UI_Control/widgets/` | 相機、2D／3D 回放、量測、攝影機設定視窗。各頁共用：`phase_timeline.py`（拉桿上的階段色帶）、`metrics_table.py`（數據表）、`rapsodo_box.py`（球路圖與數字）、`keyframe_navigation.py`（快速鍵、跳到關鍵幀）、`environment_table.py`（現場檢查表）、`calibration_choice.py`（3D 頁選校正）、`appearance.py`（樣式、視窗大小） |
| `Src/UI_Control/forms/` | Qt Designer `.ui` 與對應 Python 介面 |
| `Src/UI_Control/rendering/`、`viewers/`、`controllers/` | 圖像繪製、3D 檢視、互動控制 |
| `Src/calibration/` | 校正工具：校正中心 `calibration_center.py`、`calibrate.py`、`calib.py`（視窗）、校正檔讀寫；同學的木框 PnP（`calibrate_wood_frame.py`／`wood_frame.py`）、雙棒八球（`calibrate_two_rods.py`／`two_rod_calibration.py`）、手動座標（`calibrate_manual_coordinates.py`／`manual_coordinates.py`）；`chessboard_cross/`（同學的棋盤格與螢光球提取）、`roma/`（RoMa 外參）。視窗為 `calibrate_*.py`，計算與資料格式為不含 Qt 的同名模組。詳見 [CALIBRATION.md](CALIBRATION.md) |
| `Src/cameras/` | FLIR 驅動、擷取／影片執行緒、硬體設定；YAML 位於 `config/`。兩台相機的影像配對在 `two_cameras/pair_clock.py` |
| `Src/pose/` | 現行模型、投手追蹤、骨架推論 |
| `Src/analysis/` | 動作分析、量測流程、分析結果讀寫（不含 Qt）：關鍵幀規則 `pitch_events.py`、2D 運科數據 `pitch_metrics.py`、3D 數值 `analyze_3d.py`／`body_angles.py`／`joint_speed.py`、讀已存的結果 `saved_pitch.py`、雙組比較 `compare_pitches.py`、骨架時間軸 `pose_replay.py`、兩台相機的時間差 `camera_sync.py` |
| `Src/rapsodo/` | 平板擷取、OCR V1／V2、好球帶工具 |
| `Src/tools/` | 抽幀、環境檢查、跨步量測 CLI |
| `Src/common/`、`Src/paths.py` | 共用計時／檔案工具、統一資源路徑 |
| `Src/legacy/` | 舊介面、重複校正工具與未啟用實驗；詳見[清單](../Src/legacy/README.md) |
| `Src/UI_Control/tests/` | 原有與新增回歸測試，位置保留 |

### 啟動與校正

在專案根目錄、啟用 `Pitcher` 環境後：

```powershell
python Src/UI_Control/main.py
python Src/calibration/calibration_center.py      # 校正中心（start_calibrate.bat）
python Src/calibration/calibrate.py
python Src/calibration/calibrate.py --wood-frame
python Src/calibration/calibrate.py --two-rods
python Src/calibration/calibrate.py --manual-coordinates
python Src/calibration/chessboard_cross/calibrate_chessboard.py
python Src/calibration/chessboard_cross/calibrate_chessboard_extrinsic.py --method both
python Src/tools/measure_stride_pnp.py
python Src/tools/measure_stride_8point.py
```

三個啟動檔（`start.bat`、`start_calibrate.bat`、`start_flir_preview.bat`）都在 cmd 視窗裡執行、不經過 PowerShell，啟動程式前都會先執行 `install.bat --ensure`：比對 `environment\install_state.txt` 記下的 `install.bat`、`requirements-lock.txt`、`conda_explicit.txt` 的 MD5（用 `certutil` 計算）與環境資料夾。三者都沒變、環境還在就直接啟動，約 0.2 秒；否則在同一個視窗跑完整安裝，成功後才寫入新的狀態檔。改了任何一個檔案，所有電腦下次啟動都會重裝，所以改套件請直接改鎖定檔，不要只在自己的環境 `pip install`。安裝只在匯入 torch／mmcv／mmdet／mmpose／mmyolo／mmpretrain 失敗時算失敗；缺 PySpin、pypinyin 或模型權重只警告。

專案旁邊沒有解壓縮的 `Pitcher_*` 安裝包、又缺 `Db\pretrain\epoch_210.pth` 或 PySpin 時，`install.bat` 會執行 `Src\tools\fetch_install_package.py`：依 `environment\install_package.txt` 的雲端連結用 gdown 下載安裝包，比對大小與 SHA-256，解壓縮到專案旁邊、以 zip 檔名命名的資料夾，之後就和手動解壓縮的安裝包一樣處理。下載中斷時，下次會從 `.part` 檔接續。下載失敗而仍缺骨架模型時，不寫入狀態檔，下次啟動會再試；連結還沒設定時直接略過。

換新的安裝包時：zip 裡的檔案放在最上層，至少要有 `01_Spinnaker_4.0.0.116\`。上傳到雲端硬碟並設成「知道連結的任何人」可檢視，再把該檔案的分享連結、zip 檔名、大小（位元組）與 SHA-256 寫進 `environment\install_package.txt`。`epoch_210.pth` 放訓練存下的原檔（1.18 GB，含 optimizer 狀態，可接續訓練）。推論只需要 `state_dict` 與 `meta`（344 MB），但使用者決定保留原檔。

批次檔裡的路徑可能含括號，展開路徑的 `echo` 不要放在 `( … )` 區塊內，否則專案放在像 `D:\Pitch (copy)` 的資料夾會語法錯誤。

也支援 `python -m Src.UI_Control.main` 等模組入口。舊棋盤 CLI 路徑已搬移，請更新 IDE 的啟動設定；倉庫內的 imports、命令提示與文件已改用新位置。內部使用 `Src.*` 完整匯入，避免與第三方的 `utils`、`models` 混用。`main.py` 保持先載入 Qt／vispy 與模型，再載入攝影機 SDK 的順序，避免 Windows DLL 衝突。

### 曝光、焦距與顏色

主程式「相機設定」分頁左半部與 `calibrate.py` 的「相機參數」分頁是同一個頁面（`Src/UI_Control/widgets/camera_tuning.py`）：左邊正面 CF、右邊側面 CS 的即時畫面，各自的設定在畫面下方。主程式的同一分頁右側是開關相機／錄影／拍照，以及場地與左右投相機序號。

1. 主程式：按右側「連接相機」後調整（開相機的幾秒內按鈕顯示「連接中…」、不能再按，連線中變青綠色、改為「中斷連接」；失敗時回到「連接相機」並說明原因；「2D 投球分析」與 calib.py、calibrate.py 的相機開關也是同樣的按鈕，`Src/UI_Control/widgets/toggle_button.py`）（左邊兩個畫面框與右側設定欄上下對齊：沒有提示文字；每台相機下方固定一行狀態（錄影鎖定、已儲存、錯誤），有沒有訊息都佔同樣高度，畫面大小不會變，太長的訊息以…截斷、全文在滑鼠提示；操作說明改成滑鼠停在畫面上的提示）；「輔助線」在兩個畫面上畫三等分線（綠）與中心十字（紅），只畫在預覽上，不影響拍照與錄影；兩台相機標題旁顯示序號與實測擷取 FPS（約每秒更新）。沒有「重新讀取」按鈕，按「中斷連接」再「連接相機」就會重新讀取相機數值。右側「拍照」「開始錄影」是並排、白底黑字的一般按鈕，錄影中字變紅並顯示「停止錄影」；按鈕下方的狀態列顯示「照片已儲存（第 NN 組）」、「錄影中 mm:ss」、「影片寫入中 NN%」、「影片已儲存」或失敗原因。手動錄影（兩個分頁相同）沒有長度上限：`Src/cameras/manual_recording.py` 的 `ManualRecorder` 在錄影中就把全幀率原始幀（約 0.75 GB/秒）寫到影片旁的 `.frames` 暫存檔，停止後兩支影片同時編碼（`video_threads.write_videos`），寫完刪除暫存檔；影片存到 `Db/ManualRecord/<日期_時分秒>/`（2D 分頁存 `Db/Record/...`）。磁碟剩不到 3 GB 時不開始（在建立資料夾之前檢查，被拒不留空資料夾、不佔 P 編號）；錄影中每批寫入前依剩餘空間只寫放得下的幀，留 1.5 GB 給影片，滿了就自動停止；硬碟寫不夠快、記憶體積了 900 幀（約 5 秒）時也自動停止；已錄到的照樣寫成影片並跳出原因。按停止與自動停止同時發生時，剩下的幀在 `ManualRecorder` 的鎖裡只被取走一次。當機留下的 `.frames` 在主程式啟動時刪除。擷取執行緒遇到不完整的一組畫面只略過，連續 3 秒沒有完整畫面（或相機拔掉）才結束；取像逾時讓一台相機自己重啟擷取時（兩台可能錯幀）也結束，分頁發現後（`Camera.lost()`）把按鈕改回「連接相機」並說明原因，錄影中的影片照樣存檔。關閉主程式時（`Main.closeEvent`）先關兩個分頁的相機，錄影中的手動錄影因此先停止並寫檔；還有寫檔執行緒（`camera_tab.manual_writers`、`pitch_tab._writers`，手動錄影是 `ManualRecorder`）沒寫完時不關閉，顯示「影片寫入中」對話框並每 0.2 秒檢查，寫完自動關閉。「場地與左右投相機」有場地、日期、投球手別、設定狀態（右投／左投是否已設定）與 CF／CS 序號；日期與手別存在 `Db/Calibration/calibration_session.json`（日期只在選的當天有效，隔天回到今天；主程式啟動時就寫入當下的手別），校正中心讀這個檔與 `active_venue.json`，預設帶入主程式的場地、日期與手別，也可在校正中心另選場地、輸入日期、選投球手別；兩邊共用同一組檔案，校正中心改了，主程式回到前景時跟著切換（錄影中不換場地與手別，下次回到前景再試；場地與手別一起改時，在新場地檢查新手別的相機，相機只關開一次）；校正中心顯示所選手別的 CF／CS 序號，並以 `PITCH_CALIB_HAND` 傳給校正工具。換手或換場地會重開相機，原本開著的投球分析與人體骨架會再打開。側面距離與「左右投相機設定（含外參）」按鈕已移除。不再有相機 ID：相機一律依場地與投球手別設定的序號開啟，照片存到 `Db/Calibration/<場地>/photos/<日期_時分>/cf_<序號>/`、`cs_<序號>/`。切換分頁會關閉離開分頁的相機，所以這裡只調整本分頁開的相機；「2D 投球分析」分頁開著相機時，本分頁不能再開。`calib.py` 的「相機設定」分頁用同一個頁面，右上角有右投／左投（預設是校正中心或主程式的手別，與「內參校正」的「儲存至」右投／左投同步；連線中切換會改連另一手的相機），序號用該手別的設定。`calib.py` 與 `calibrate.py` 的頁面有「連接相機」按鈕（`opener`），按鈕在右上角、與兩台相機標題同一行（`CameraColumn(heading=True)` 把標題移到框外的那一行；額外開關用 `add_header_widget` 放在按鈕左邊，例如 calib.py 的「輔助線」）。`calibrate.py`：按「連接相機」，序號依「校正流程」頁選的正面／側面（開啟時優先用目前手別的序號，沒連接就用已連接的相機並在記錄區說明）；設定頁與「相機參數」頁有「投球手別」，選了會填入那一手的正面、側面序號（開始校正後不再更換），「相機參數」連線中切換會改連另一手的相機；拍校正桿照片時，直接調整流程中連線的那組相機。內參拍攝中相機由流程使用，這時不能從分頁開相機；切回「校正流程」頁時，分頁開的相機會先關閉。停在「相機參數」頁時按空白鍵不會拍校正照片。
2. 拖動滑桿或輸入數值（Enter 或離開欄位）就寫入相機，沒有「套用」按鈕。拖動時每 80 ms 最多寫一次，畫面立即反映。滑鼠滾輪只在點過該滑桿／數值框後才會改值，游標經過時滾動只會捲動頁面。
3. 數值最多到小數點後一位（整數節點依硬體間隔）。可選範圍是相機回報的範圍往內取整到 0.1，例如上限 7.98 只能選到 7.9，不會超出相機本身。

場地與左右投的正面／側面序號是可輸入的下拉選單。主程式啟動時與按「偵測相機」時，在背景列出目前連接的相機序號放進選單；目前手別兩格都空白時自動填入前兩台，按「儲存相機配置」才寫入；刻意清空某手別並儲存後，不會再被自動填回。已設定但沒連接的序號會提示。相機開啟中不偵測（避免干擾擷取），關閉相機後再按。

曝光以微秒表示；上限同時受硬體範圍及目前設定 FPS 限制。顏色使用紅／藍白平衡，另提供增益。控制方式依據 [Spinnaker 官方 Python 指南](https://softwareservices.flir.com/Spinnaker/4.4/guides/python-programmer-guide.html)，範圍與可寫狀態由目前相機回報。

對焦位置與光學焦距是不同項目。只有鏡頭提供可寫的 `Focus`／`FocusPos`、`FocalLength` 節點時才開放，否則顯示不支援或唯讀，需手動調鏡頭環。程式不會改內參矩陣來模擬焦距。改焦距或對焦後請重新校正內參。

每次寫入後會讀回硬體值，存到這台相機自己的 `Db/Calibration/<場地>/camera_settings/<序號>.yaml`（只有曝光、增益、白平衡、鏡頭）。開相機時先讀角色設定 `Src/cameras/config/GH3_camera_config.yaml`（正面）或 `GH3_camera_config_2.yaml`（側面），再蓋上這台相機自己的值（`settings.load_serial_settings`）；還沒調過的相機沿用角色設定。以前調整會寫回角色 YAML，但右投與左投的正面、側面是不同台相機，一台的曝光會跑到另一台。讀取／切換相機不寫入設定；設定檔被防毒或索引程式短暫鎖住時會重試數次，仍失敗才還原硬體值並顯示錯誤。錄影中停用調整；相機關閉或換成另一台時，所有尚未寫入的調整都會捨棄，不會寫到別台相機。

主程式、`calibrate.py`、校正中心都會攔截未處理的例外：在命令列視窗印出 traceback 並跳出「程式錯誤」視窗，程式繼續執行（PyQt5 預設會直接結束整個程式，錄影也會中斷）。

### 驗證

```powershell
conda run -n Pitcher --no-capture-output python -m unittest discover -s Src/UI_Control/tests -p test_camera_settings.py -v
conda run -n Pitcher --no-capture-output python -m unittest discover -s Src/UI_Control/tests -p test_pitch_replay.py -v
```

相機設定測試使用模擬節點與暫存 YAML，不會改實體相機。實際鏡頭的電子對焦支援仍以連線後顯示為準。

本機測試請以 `-p test_*.py` 的具體檔名逐檔執行；將所有 Qt／OpenCV／torch 測試合併在同一 Python 程序，可能因 Windows DLL 載入順序發生 `WinError 182`。P05 實錄回歸另需搭配正確的錄影校正檔；目前本機影片為 1920×1084、現用棋盤內參為 1920×1080，會被尺寸檢查拒收。

### 2D／3D 回放、關鍵幀與 3D 分析設定（2026-10-16，PR #4）

主程式切換分頁時，離開的分頁若開著相機會自動關閉（錄影中則不切換並提示）。「2D 投球分析」的畫面配置跟著右側分頁：在「即時」分頁時左邊正面 CF、右邊側面 CS（相機尚未開啟、或回放 CF＋CS 影片時也一樣），「人體骨架」可自由開關，開啟時兩邊都偵測並畫骨架；勾「開始投球」分析中固定顯示兩邊骨架；為了讓側面（投球觸發）維持完整的偵測頻率，分析中正面骨架每 3 幀才偵測一次。分析中還沒選到投手時，側面一看到人就選畫面中最大的人（`_select_pitcher`），沒人時不動勾選框（以前每一幀都把「選擇人」「人體骨架」取消再勾回）。投球觸發（`Src/analysis/PitchingAnalyzer.py`）抬腿後，看到膝蓋放下累計超過 2 秒還沒投出就回到待機（`KNEE_DOWN_SECONDS`，以秒計；膝蓋抬著時歸零，看不清楚時暫停計時），避免抬腿伸展、走下投手丘後，幾秒後跨步接回傳球被當成一球而自動錄影。兩個畫面先縮成畫面框大小再顯示（`Src/UI_Control/rendering/view_image.py` 的 `show_in_view`，場景座標仍是原圖像素，點選人照舊）；暫停的回放在視窗改變大小後重畫。自動錄影寫完與轉色完的原始幀不再留在執行緒物件上；重新連接相機時釋放上一球的影像（約 7 GB）。「即時」分頁的「拍攝操作」「投手資訊」與「回放」「關鍵幀標註」用相同的邊距與欄名格式（場地、選手、投手、投球數不加冒號），切換分頁時框線對齊。「投手」的「左投／右投」旁有「自動偵測」（預設勾選）：分析中左右手各一個投球觸發器（`Src/analysis/handedness.py`）看同一個側面骨架，另一手完成一整球（抬腿、手舉高跨步、手落下）而目前手別沒有出手時，主程式換成那一手的相機與設定（`auto_switch_pitch_hand`，不跳對話框，訊息顯示在「投手資訊」下方）。這一球不會錄影；錄影中不切換；名冊登記右投或左投的選手以登記的手別為準，不切換；登記「兩手」（`hand: "both"`，`Src/common/players.py` 的 `HANDS`）的選手照偵測結果切換，選到他時也不改目前手別。判斷錯時，下一球會再切回來。另一手從抬腿起 2.5 秒內沒投完就重新等抬腿（`HandednessDetector.PITCH_SECONDS`，以秒計，不受骨架幀率影響），避免投球後軸心腳上抬、幾秒後接回傳球的動作被湊成一球；手動錄影、自動錄影或取消「自動偵測」期間不偵測，恢復時從頭開始。手動換手或換選手時，自動偵測的訊息會清掉。在「回放」「關鍵幀標註」與「運科數據」分頁時左側是側面 CS 原始畫面，右側是側面骨架，「人體骨架」不能手動切換；釋放點只在左側顯示正面（即時）或單支側面影片時畫上。右側預設顯示已儲存的人體骨架；「重新分析」完成後自動儲存 JSON，不需要另外儲存。兩頁均可點選 FC／MER／BR 標題按鈕或縮圖，暫停並跳到對應幀，影片框大小保持不變。3D 統一使用「載入影片」：選取同一次投球的 CF 或 CS 原始影片後，自動配對另一視角，沿用相同來源、校正、骨架與幀偏移的完整分析；找不到可用結果時逐幀分析並自動儲存，再開始回放。播放與拖曳不會觸發辨識或改寫 JSON。

3D 的「校正設定」可調整校正方式、校正檔與側面幀偏移（預設「自動」，見〈兩台相機的時間差〉）；按「套用設定」後重新檢查快取，影片還在讀取時會等讀完再套用。「關鍵幀」頁可把目前畫面設為 FC、MER 或 BR，修正後自動儲存，並檢查 FC < MER < BR。按「重新分析」會清除在 3D 頁手動設的關鍵幀，以新判定結果寫入 JSON；2D 分頁「關鍵幀標註」存的標註一定保留並優先使用；和 3D 頁手動設的順序衝突時，以標註為準。空白鍵播放／暫停、A／D 逐幀在 2D、3D、雙組比較都能用。

2D 與 3D 共用 `Src/analysis/pitch_events.py`（`side_view_release_anchored_v6`，2026-12-25）。只用 CS 側面骨架，先找球離手，其他事件從它往回找；左右投使用對應關節，距離以前腳腿長、時間以 FPS 換算：

- 本壘方向：最近 0.5 秒髖部移動的方向；幾乎沒移動時看前腳在哪一邊。
- BR：抬高的手臂從後方（前臂 75° 以上，或手還沒超過肩膀）轉到前方，而且之前有後擺；取前臂轉過 75° 的那一幀。手臂被頭擋住、出來時已經轉過頭的，用前臂轉速 2700°/秒推回去；這種 BR 不是真的看到手（`br_confirmed` 為 False），標「候選」，手腕速度、出手高度與出手點距離都不算。
- 找不到時再找一次：60–70 fps 的影片裡，手臂常因動態模糊消失，等到再看見時已經揮到肩膀以下。第一次沒找到出手時，才接受這種「揮臂途中消失、出現在前下方」的手臂。KCGH 有標註的 44 球結果完全不變，全部 276 支側面影片找到出手的從 206 支增加到 220 支。
- 缺幀（那一幀沒有人）算成被擋住；沒找到的腳不影響本壘方向。
- MER：出手前 0.15 秒內前臂後仰最大的一幀。後擺有一段被擋住時標「（候選）」；完全看不到時取出手前 0.04 秒，也是候選。
- FC：MER 之前，前腳最後一段貼地不動的開始。後腳經過或骨架抖動會把著地切成幾段，同一位置早 0.125 秒以上就踩住的，取最早那段。
- 不用手腕速度峰值：手臂被擋住時，骨架會把手腕放到手套手上，一幀跳超過一個腿長，比任何投球都快。這種跳動不算揮臂。

MER／BR 是影像動作候選幀，不等同於直接量測肩關節旋轉或球離手。舊規則存的結果在 2D、3D 分頁開啟時自動用新規則重找（2D 約 15～30 秒），手動標註的關鍵幀保留。單開側面影片的結果存成 `CS_…_BRandRapsodo.json`；現行規則在舊的球找不到時，雙組比較保留舊結果並提示。

兩頁骨架共用繪圖方法與信心門檻。3D 優先讀取同一份 2D JSON；`pose_replay.py` 將已儲存的回放幀號轉回來源幀，再套用目前偏移。新分析會附帶每部影片的 `_pose_timeline.json`，避免單影片與雙影片的舊事件檔混淆骨架幀號。2D 骨架更新後，3D 快取會失效並重新分析。公制重建仍需要影片尺寸與校正內參一致，尺寸不同會顯示實際值並保留原有資料，不會自動拉伸影像套用校正。

```
conda run -n Pitcher --no-capture-output python -m unittest Src.UI_Control.tests.test_pitch_events Src.UI_Control.tests.test_video_3d_replay -v
```

### 2D 運科數據（2026-12-25）

2D 分頁右側的「運科數據」由 `Src/analysis/pitch_metrics.py` 的 `side_view_metrics` 從側面骨架與四個時刻（抬腿最高、FC、MER、BR）算出；`METRICS` 是項目清單，雙組比較用同一份。只列側面看得準的：時間、沿投球方向的長度、畫面平面內的角度。

- **長度的尺度**：先算「佔身高的百分比」（身高＝著地前站直時頭頂到腳底的像素，第 90 百分位），不需要校正。公分與 m/s 依序用：這球存的側面距離（`side_cm_per_px`）→ 場地的側面距離 → 名冊的身高；都沒有就只顯示百分比與「身高/s」。
- **前膝**：0° 為完全伸直。骨架一瞬間認到另一條腿（超過 1500°/s）時該值不算。
- **BR 是候選時**（手被擋住，幀號是推算的）手腕速度、出手高度、出手點距離不算。
- 骨架一瞬間認到別人（髖部移動超過 8 身高/s）時，跨過那一瞬間的速度不算。抬腿最高一定在 MER 之前，找不到 FC 時也一樣。
- 存在事件檔的 `SportScience`（數值、公分、身高/s、單位）。`wrist_point_side` 是側面畫面中的放球點，`wrist_point` 仍是第一支影片的。

「參考」欄是職業投手 3D 動作擷取的平均值，只用來看數量級：

| 項目 | 參考 | 出處 |
|---|---|---|
| 跨步長度、著地時前膝彎曲 | 77–86 %、47–49° | [Dowling 等 2022，Orthop J Sports Med](https://pubmed.ncbi.nlm.nih.gov/36479467/)（職業投手，跨步 81 ± 5／77 ± 5 %，膝 49 ± 6／47 ± 10°；日本與美國職業投手的比較為 86／82 %） |
| 出手時前膝彎曲 | 32–48° | 美國（n = 11）與韓國（n = 8）職業投手的比較 |
| 前膝伸直量與最快伸直速度 | 5–17°、297–419 °/s | [球速高、低兩組的比較](https://researchdiscovery.drexel.edu/esploro/outputs/journalArticle/The-relationship-among-lead-knee-extension/991021861165104721)：17 ± 13° 對 5 ± 14°，419 ± 135 對 297 ± 121 °/s |
| 出手時軀幹前傾 | 33–37° | [J Orthop 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8387831)（33.4 ± 9.1／37.2 ± 8.9°） |
| 著地→出手、MER 的時間點 | 約 145 ms、約 81 % | [PMC3445080](https://pmc.ncbi.nlm.nih.gov/articles/PMC3445080) |

以上數字取自論文摘要，沒有讀全文。跨步的定義不完全相同（論文多從投手板量起），比較時只看大小級別。軀幹前傾與前膝伸直和球速有關，另見 [Matsuo 等 2001](https://doi.org/10.1123/jab.17.1.1) 與 [2024 年的研究](https://pubmed.ncbi.nlm.nih.gov/39157018/)（前膝每多伸直 1°，球速約快 0.47 m/s）。

**驗證**：KCGH 有標註的 44 球（78 個視角）中位數：著地→出手 161 ms、MER 在 76–79 %、跨步 69 %、前膝著地 47–50°／出手 45.5°、軀幹前傾出手 22°、骨盆最快 2.0 m/s、手腕 16.6 m/s（身高以 178 cm 計），大小級別合理。和 2026-12-10 有校正的 5 球 3D 相比，前膝角度中位差右投 −1.1、+1.5、0.0°，**左投 −9.6、−13.4°**（側面拍到背面）；軀幹前傾側面影像多 4–5°。所以左投的膝角只能當參考。

### 2D 分析結果的存檔規則（2026-12-25）

- **投球手別**：依序用已存結果的 `Analysis.pitch_hand`、`recording_context.json`、名冊（`saved_pitch.recorded_hand`）。2D、3D 分頁都存過時，以較新的那個為準，在其中一頁更正手別後兩頁一致。原本用分頁當時的手別，左右選錯時一打開就把好的結果蓋成空的。
- **沒找到關鍵幀、或用另一隻手找的結果，不會蓋掉有關鍵幀的檔案**；按「重新分析」才會。沒找到時畫面顯示原本的關鍵幀，並寫明保留了哪一份。這一球的 Rapsodo 數字、裁切圖與球的位置仍會補進保留的檔案。
- **「重新分析」播放途中標註**：標註檔馬上存，事件檔等播完再寫，還沒重算的關鍵幀不會被存成空的。
- **標註以 `<CS 影片名>_keyframe_labels.json` 為準**。一球可能有兩個事件檔（單開側面、雙視角），標註改了只會更新目前這一個；事件檔裡的手動關鍵幀和標註檔不一致時，那個檔就排在後面。
- 標註後馬上更新事件檔，不必播到最後一幀。剛錄完的球先分析、存檔，再開始播放；骨架、關鍵幀與 Rapsodo 數字不會因為中途換球而遺失。

### 雙組比較（2026-12-25 重寫）

`widgets/video_widget_compare.py`（流程）、`compare_layout.py`（介面，由程式建立，不再用 `.ui`）、`compare_chart.py`（曲線與色帶）、`Src/analysis/compare_pitches.py`（讀檔與計算，不含 Qt）。只讀 2D、3D 分頁存的結果，不跑骨架模型，也不寫任何檔。

- **讀哪個事件檔**（`saved_pitch.best_events`）：手動改過的優先，其次有找到關鍵幀的，再其次是現行規則的。舊規則的結果用已存骨架以現行規則重找；找不到時保留舊的並提示。`<CS 影片名>_keyframe_labels.json` 的手動標註永遠優先（3D 分頁也一樣）。
- **時間同步**：以對齊的時刻為 0，用秒換算兩邊的幀號，所以 60 與 180 fps 的影片可以並排。播放以實際時間計時，1.0 就是原速；畫面跟不上時跳幀，不會變慢。
- **差異長條**：差異除以一般投手之間的差距（`SPREAD`，KCGH 44 球的穩健標準差；3D 與球路用合理的級距）。超過 1 個差距才列在最上面的「差異最明顯」。
- **顏色**：A 紫 `#5b3fb5`、B 橘 `#d9730d`，用色盲檢查工具驗證過，也和三個階段的顏色分得開。
- **結果更新**：在 2D、3D 分頁重新分析後切回這一頁，結果檔有變就自動重讀，播放位置與試過的關鍵幀保留。
- 「手被擋住」「3D 沒有手腕數值」這類提示看目前的關鍵幀：手動指定出手後，就不再說出手是推算的。
- 在比較頁改 FC／MER／BR 只影響這次比較，切換 2D／3D 數據時保留：2D 數值整個重算；3D 只有逐幀存過的（分離角、膝角、手臂角、手腕速度）會更新，其餘顯示「—」，移回原本的幀就恢復存檔的數值。
- 前臂方向、肩髖分離角、旋轉方向是繞一圈的角度，差異取較短的那一邊。前臂方向與旋轉方向沒有多少之分，「差異最明顯」寫「相差」；前臂的曲線在跨過 −90°／270° 的地方斷開。
- 讀取新的兩球時，先清空前一次的數據、圖和影像。
- 原本 2D 模式用內建 F 矩陣估算的分離角曲線、「清除放球點」按鈕已拿掉；曲線改由側面影像量得的膝角、軀幹前傾、前臂與速度。

### 視窗大小與共用樣式

- 筆電以 1280 × 680 可用像素為準：主視窗高度不到 740 px 時隱藏標題橫幅（`appearance.BannerRoom`），四個分頁不必捲動。各頁由 `ResponsivePage`＋`FitHolder` 依視窗縮放，畫面框的最小高度是 165／112 px；新增元件時請跑 `test_pitch_hand_ui.test_every_tab_fits_a_laptop_without_scrolling`。
- 校正工具的 `main()` 一律用 `appearance.tool_application` 建立應用程式（顯示比例、微軟正黑體、錯誤視窗），視窗大小用 `fit_to_screen`。

### 舊骨架檔的時間軸

骨架 JSON 旁有 `_pose_timeline.json` 時照它的記錄。沒有的舊檔依下列規則（`pose_replay._undocumented_timeline`，對 2024～2026-10 的 214 球重跑骨架模型核對）：

- 有舊版 3D 結果 `CS_…_keyframes.json`：正面骨架的幀號＝正面影片幀 − 2。
- `CF_…_BRandRapsodo.json` 記錄了這一對影片，而且是 2026-04 以後錄的：側面骨架的幀號＝側面影片幀 ＋ 2。
- 其他：就是各影片自己的幀號。

以前這 93 個檔案的骨架會晚畫 2 幀。已知例外：`20261008_1003_P01`、`20261008_1004_P02`（記錄為 0，實測 +2）與 `20260327_1431_P05`、`1435_P16` 仍差 2 幀。

### 兩台相機的時間差

2026-12-26 以前的錄影，側面影片比正面快。以前先開始正面相機、拿到第一張才開始側面，側面錯過前幾次觸發；兩邊的影像又按順序配對，所以整段影片都差同樣的時間，每次重新連接相機又不同（P1-023）。

| 錄影 | 側面快 |
|---|---|
| 2025-08（60 fps） | 1 幀，17 ms |
| 2026-03～05（約 70 fps） | 2～3 幀，26～42 ms |
| 2026-10-29（約 31 fps） | 3.7 幀，116 ms |
| 2026-12-10 09:02～09:33（117 fps） | 8 幀，67 ms |
| 2026-12-10 09:41、0956_P02 | 30～35 ms |
| 2026-12-10 0956_P01、10:29 以後 | 0～3 ms |

**現在的錄影**：影像已配對，剩下約 2 ms。側面在正面曝光結束時才開始曝光（`trigger_activation: FallingEdge`），差的是兩台曝光時間的平均；`recording_context.json` 的 `side_lag_s` 記錄這個值。

**讀舊影片**：`camera_sync.side_offset_of_pitch` 依序採用：

1. 3D 頁存過的偏移：手動設的（`offset_source` 為 `hand`），或量過的（`measured`）。影片換過就不算。
2. 錄影時記錄的 `side_lag_s`。骨架量出來相差超過 1 幀時改用骨架的，代表當時沒有真的同步。
3. 用已存的兩邊骨架量：同一個關節在兩個畫面上下移動的速度，錯開幾幀時最一致。兩台相機都大致水平，所以不需要校正。每個關節各算一個值，再依一致程度取加權中位數；左投的手臂被身體擋住時，猜的手臂不會帶偏結果。
4. 都沒有時用以前的固定值 2 幀（`PAIR_OFFSET`）。

2D、3D、雙組比較都用同一個函式，所以三頁的關鍵幀幀號一致；檢查校正與現場、木框工具加入的投球骨架也是。3D 頁第一次分析、還沒有骨架時，先用第 2 或第 4 項分析一次；量出來不同，就用剛找到的骨架自動再算一次（約 15 秒）。

準確度：`Db` 有兩邊骨架的 95 球裡，78 球量得出來，九成和同一時段其他球相差不到 0.4 幀；2026-12-10 的 8 球和木框外參算出的相差不到 0.6 幀。兩邊動作不夠一致（相關係數低於 0.6）時不採用。

對 3D 的影響（2026-12-10，投球動作期間通過品質檢查的關節）：0932_P03 由 76% 升到 93%，投球手腕由 23% 升到 45%；其他球見 TODO.md 的 P1-023。

## FLIR 多相機即時預覽（2026-11-04，PR #7）

> 原為 `FLIR_PREVIEW.md`（PR #7，作者 ChocoLa-1484），合併時併入本文件，內容未改寫。

雙擊專案根目錄的 `start_flir_preview.bat`（還沒裝 Pitcher 環境或套件清單有變時，會先自動安裝，見 [README〈安裝〉](../README.md)），或在專案根目錄執行：

```bat
conda activate Pitcher
python -m Src.UI_Control.main_flir_preview
```

需安裝此專案既有的 PyQt5、NumPy、Spinnaker SDK 與相符版本的 PySpin。這個入口不載入骨架模型，也不需要模型權重。

- 接上 1 台顯示 1 格，最多顯示 5 台；1 台滿版、2–4 台兩欄、5 台三欄。
- 每台都有獨立的「接收資料」和「顯示畫面」開關。接 5 台只用 4 台時，取消第 5 台的「接收資料」即可；該格保留開關，其他 4 台繼續工作。
- 關閉「顯示畫面」：停止該台預覽複製、RGB 轉換及繪圖，持續全速接收與統計。可重新勾選恢復畫面。
- 關閉「接收資料」：背景停止該台取像並釋放相機，可能需要等待正在執行的取像逾時；停止完成後顯示 0 FPS 並保留本次統計。重新啟用會從頭計時、計數，保留畫面開關選擇。此處「資料」指接收影格及統計，未新增錄影或影格存檔。
- 開關選擇以相機序號記憶到本次程式結束；重新偵測或拔插不會自動啟用已停用的相機。重新啟動程式時預設全部啟用。
- 每 2 秒自動偵測；可按「重新偵測」立即重掃。超過 5 台時保留已開啟的相機，空位依序號補入。
- 各台獨立擷取，關閉 TriggerMode，使用連續取像；不需要同步線。未寫入相機 UserSet 或專案設定檔。
- 每次連線在開始擷取前將相機 ROI 設為 **1920×1080**，並讀回確認；原有 ROI 偏移在新尺寸允許範圍內保留，必要時調整至合法範圍。不支援此尺寸或節點不可寫時顯示錯誤。
- 接收端全速逐幀取像，以 `OldestFirst` 讀取 SDK 緩衝，不因預覽 30 FPS 主動跳過接收。另一執行緒只轉換抽樣影格，畫面更新上限約 30 FPS（介面計時器 34 ms），實際流暢度仍取決於接收與轉色速度，不錄影。
- **接收 FPS**：最近 2 秒收到的完整影格數／實際測量秒數；**平均 FPS**：本次連線完整幀數／經過秒數。開始前 2 秒為暖機區間。
- **完整幀數／不完整幀數／取像錯誤**分開計數；**跳號**為相鄰收到的 Frame ID 中間缺少的編號數，不把預覽抽樣計入。跳號可能來自傳輸或主機 SDK 緩衝溢出，不能單憑此數字認定是 hub 故障；不完整和跳號也不相加當作精確丟幀率。
- **設定 FPS**只讀取相機現有 AcquisitionFrameRate，並非實際收到的速率。此工具不自動改成 180、不改曝光。若原設定為 60 FPS，須先在相機設定工具設好所需速率。設定 180 也不保證實收 180。
- hub 測試建議：先接一台，等暖機後觀察至少 30 秒，再逐台加入；每台接收與平均應接近 180 FPS，30 秒約收到 5,400 個完整影格，同時查看不完整／跳號／錯誤是否增加。重連會重設該台影格統計，但保留重連次數與上次中斷原因（滑鼠停留在統計區查看）。
- 拔除相機會移除該格；接回會重新開啟。錯誤顯示在各格下方，完整訊息可停留滑鼠查看；其他相機繼續擷取。
- 若無畫面，先關閉占用相機的 SpinView 或主程式，再檢查 USB／網路、電源與 SDK。多台實際效能取決於解析度、USB 控制器或網路頻寬。

取像和 RGB 轉換依 [FLIR PySpin 官方指南](https://softwareservices.flir.com/Spinnaker/4.4/guides/python-programmer-guide.html) 的 API 模式實作；Frame ID 和預覽深複製參考 [Image API](https://softwareservices.flir.com/Spinnaker/latest/api/pyspin_ref/classes/PySpin.Image.html)，並核對本機 PySpin 4.0 的方法。此專案既有環境仍使用 Spinnaker 4.0，無需為此功能升級。

離線驗證：`python -m unittest Src.UI_Control.tests.test_flir_preview`。實際 1–5 台同接與拔插仍需現場硬體驗證。

## 骨架分析效能與介面更新（2026-10-30，PR #7）

> 原為 `PERFORMANCE_UI_20261030.md`（PR #7，作者 ChocoLa-1484），合併時併入本文件，內容未改寫。

入口維持 `conda activate Pitcher` 後執行 `python Src/UI_Control/main.py`。

### 使用方式與介面

- 主程式統一深藍／青綠配色，FC／MER／BR 分別用綠／紫／黃標示；保留原有相機設定、回放、左右投與校正控制。
- Qt 啟用 High DPI Scaling 與 High DPI Pixmaps；以邏輯像素配置，依 Windows 螢幕縮放顯示文字與按鈕。不以螢幕實體像素數硬放大字體。
- 視窗依可用工作區設定初始大小；較窄時把分析設定移到影片下方，空間不足可捲動。影像保持比例，兩個視角與三個關鍵幀維持對齊。
- 2D「重新分析」沿用既有骨架、只對缺少的幀推論；分析速度不受慢動作倍率限制，完成後恢復正常回放間隔。
- 單影片掃描保留載入的骨架，全部幀量測完後一次判定事件。2D 快速重新分析與 3D 分析逐幀計算，預覽約每 100 ms 更新，最後一幀一定更新。

### 效能改動

1. `pose/detect_skeleton.py`：26 點的平滑計算改在 CPU 執行，保留原本有狀態的逐點 X/Y 計算順序，省掉逐點 CUDA scalar 往返。推論模型、影像解析度與分析幀數不變。
2. 平滑／手動修點同步更新骨架歷史和幀快取，修正下一幀合併時把已平滑座標覆蓋成原始座標的問題。新推論因此會保留連續平滑，與舊版重新推論的數字可能略有差異；已存骨架不重新平滑。
3. `analysis/pitch_events.py`：NumPy 滑動視窗批次計算腳部穩定區間，快取已載入骨架陣列；用 `pose_revision`、來源、幀數和人物選擇使快取失效，左右投／FPS 變更重新計算事件。
4. 2D／3D 分析器對已完成幀直接使用結果，避免每次回放重算。事件偵測門檻和 `EVENT_METHOD` v3 保持相容。

### 實測

環境：本機 Pitcher conda、RTX 4090。下列時間是本機量測，會受 GPU 負載與影片內容影響。

| 項目 | 更新前 | 更新後 | 範圍 |
| --- | ---: | ---: | --- |
| 80 幀骨架處理 | 2.614 s | 2.024 s | P05 側面原片第 60–139 幀，模型暖機後，含逐幀偵測／平滑／骨架表；不含模型載入、解碼、UI |
| 每幀平滑 | 10.13 ms | 0.717 ms | 26 點小型平滑運算 |
| 109 組既有骨架完整事件偵測 | 161.83 ms | 132.28 ms | 同一批已儲存 CS 骨架 |
| 190 幀時間序列逐幀重播事件判定 | 244.94 ms | 52.45 ms | 同一份骨架逐步增加 through_frame，更新後使用快取 |

另以 P05 全片 181 幀重新推論，比較舊／新實作，均產生 181 幀骨架（11.62／7.48 s）。該片這次新推論在兩版皆未找到準備幀，三個事件均空白，因此不能用這項量測宣稱改善事件命中率。此問題屬既有事件條件／骨架品質限制，仍須人工核對；本次未為提高命中率而調低門檻。

### 驗證與限制

- 105 項相關測試通過：事件 11、骨架平滑／快取 6、2D 回放 28、3D 回放 27、左右投同步／比較回放／目錄入口／投手鎖定 33。
- 109 組既有 CS 骨架的左右投、完整與部分時間序列，共 2,592 次與原 v3 結果比對全部一致。這驗證計算等價，不等於人工標註事件的精度驗證。
- 離屏檢查四分頁在 1024×768、1366×768、1600×1000、1920×1080 邏輯尺寸，以及 100%／150% DPI；視窗可維持指定尺寸，影片／關鍵幀對齊，各尺寸無水平捲動。短視窗使用垂直捲動。
- 離屏平台無 OpenGL context，3D 座標／匯出有回歸覆蓋，但真正的 3D 繪圖與跨實體螢幕拖曳仍需在桌面確認；未連接實體相機，未修改 Db 錄影／校正資料。
- 左投的 FC／MER／BR 時刻已共用左右對應的事件偵測；2D 與 3D 的量測欄位也都依投球手取關節（3D 於 2026-12-24 修正，見 TODO P1-019）。事件時刻的等價驗證不代表左投的數值精度。

本機診斷輸出保存在 `local/pose_benchmark_*.json`、`local/full_pose_comparison.json`、`local/performance_review/pitch_events_benchmark.json` 和 `local/ui_optimization/`，不寫回正式分析資料。

## Rapsodo 擷取卡（2026-12-09）

Rapsodo 平板經 HDMI 擷取卡（DirectShow 裝置）進電腦，2D 分頁一開就在背景讀取，不再只在錄完一球回放時才啟動。

- `Src/rapsodo/rapsodo_source.py`（不含 Qt）：
  - `list_video_devices`／`pick_device`：用 pygrabber 依 DirectShow 順序列出裝置名稱，與 `cv2.VideoCapture(index, cv2.CAP_DSHOW)` 的編號一致。使用者的選擇以名稱記在 `Db\Rapsodo\source.json`（`""`＝不使用），沒有選擇時用名稱含 capture／Live Gamer 等字樣的裝置。
  - `find_screen_rect`：擷取影像中最大的亮區就是平板畫面。距邊緣 2% 內視為貼齊，所以填滿整張的畫面仍是整張。
  - `screen_problem`：寬高比低於 0.9 時視為直放。橫放 iPad 約 1.44，被擷取卡壓扁（2560×1080 以 1920 寬擷取，×0.75）仍約 1.0；直放最多 0.75。
  - `reference_frame`：裁切框與 OCR 欄位的基準是 1920×1080、橫放 iPad 置中滿高的擷取影像，平板畫面在 `REFERENCE_SCREEN = (183, 0, 1554, 1080)`。這個位置是用 OCR 欄位、球數標籤與好球帶裁切框對照實際 Rapsodo 版面推得的，三者都吻合。找到的平板畫面先重畫回這個位置、兩側補黑，再從中裁切與 OCR。因此不論 iPad 機型或擷取卡，存下的裁切圖都和以前一樣大（例如好球帶 150×249），球心座標也一致。
  - `ScreenChangeGate`：只比對各數字欄位的縮圖，欄位變了、又連續 2 次取樣不動才讀，旋轉中的球與軌跡動畫不會觸發。
- `capture_tablet_images.TabletImageCaptureThread`：
  - OCR（Tesseract＋EasyOCR）在另一個行程（`Src/rapsodo/ocr_process.py`）載入與執行，載入中與讀取中裁切畫面照常送出，見下節「切換影片卡住、白屏與閃退」。
  - 新增 `status` 訊號，告訴 2D 分頁為何沒有畫面或沒有數字。
  - `configure_source` 可在執行中切換來源（`None`＝不讀）；舊裝置由工作執行緒自己關閉，不會在讀取中被 UI 執行緒釋放。
  - 讀不到畫面約 2 秒就重新開啟裝置。
  - 每次開啟都依裝置名稱重新查編號（`device_index`）。拔掉擷取卡後，原本的編號會由下一個裝置遞補（例如 OBS 虛擬鏡頭），不能沿用舊編號。
  - 即時讀取不存失敗欄位的除錯圖（`SAVE_FAILED_CROPS = False`）。
- `pitch_widget`：
  - Rapsodo 區上方是來源選單與灰色狀態列，即時畫面只在「即時」分頁繪製。
  - 球的位置要在同一處停 3 次取樣才算一球，最多保留 100 個。
  - 匯出 `*_BRandRapsodo.json` 時，ROI 與球心只用於剛自動錄下的那一球。`metrics` 還要是觸發錄影（`_pitch_trigger_at`）之後才讀到的。
  - 主視窗關閉時停止擷取執行緒。
- 測試：`test_rapsodo_source.py` 用假擷取裝置跑真的執行緒，`test_pitch_replay.py` 新增即時顯示、球位、匯出與來源選單。測試不碰實體裝置，也不寫 `Db`。

實機（Live Gamer Ultra，平板以直向「照片」播放 Rapsodo 錄影）：裝置列表與自動選卡正確，直放畫面會提示改橫放。把該畫面中的 Rapsodo 區手動切出來交給新的對位：所有 OCR 欄位與三個裁切框都落在正確位置，球速 69.8、轉速 1795、旋轉方向 12:58 讀對；旋轉效率與 V／H 位移因畫面只有約 500 px 寬，讀成空值。平板橫放全螢幕的實機 OCR 尚待驗證。

## 切換影片卡住、白屏與閃退（2026-12-10）

使用者回報 2D 分頁切換影片時畫面消失、整個視窗白屏卡住（TODO P1-014）。用真的骨架模型與擷取卡在回放每 6 秒切換一球重現，C 層 `faulthandler.dump_traceback_later` 在 UI 停住時傾印所有執行緒。Python 層的監看執行緒拿不到 GIL，在卡死時一行都寫不出來。結果是四個問題疊在一起：

- **EasyOCR 多執行緒卡死**：`PitchingOCRReader.read` 用 6 條執行緒同時讀各欄位，其中幾條會同時進入同一個 EasyOCR 模型。一條在 cuDNN LSTM（`torch/nn/modules/rnn.py`），另兩條在 GPU 複製（`recognition.py` 的 `.to(device)` 與 `.cpu()`），彼此永遠等下去，兩條執行緒各吃滿一顆 CPU。同一張畫面連讀約 6～14 次就出現。修正：`base_ocr_reader._OneAtATimeReader` 包住共用的 reader，`readtext` 一次一個（每次數十毫秒），Tesseract 仍並行。修正後同一畫面連讀 60 次，結果都是 75.1／1848／12:46／95.2，每次 1.85～2.47 秒（中位數 1.98）。
- **OCR 與 UI 搶 GIL**：OCR 在主程式的執行緒裡跑時，切換一球的 UI 停頓由約 4 秒拉長到 4～11 秒，卡死時 UI 完全停住。修正：OCR 移到另一個行程 `Src/rapsodo/ocr_process.py`（`python -m Src.rapsodo.ocr_process`，工作目錄為專案根目錄）。
  - 兩邊經子行程的 stdin／stdout 傳 pickle 訊息，每則前面是 8 位元組長度。子行程把原本的 stdout 留給回覆，`print` 與 C 函式庫的輸出改到 stderr，不會混進回覆。
  - `OcrProcess.start()` 等子行程回報 `ready`（Tesseract 檢查與 EasyOCR 預熱都在子行程，約 3.5 秒），失敗時帶回原因，顯示在 Rapsodo 狀態列。
  - 擷取執行緒交出畫面後就繼續送裁切圖（`_request_ocr`），由另一條執行緒等回覆再寫 JSON、發 `ocr_data_ready`。讀取中又有新畫面時只留最新一張。
  - 主程式結束或被強制關閉時，子行程讀到 stdin 結束就自行退出。`close()` 對載入中的子行程等 2 秒後強制結束，不會讓關閉視窗等 EasyOCR 載完。
- **還原已存分析是 O(n²)**：`_load_saved_analysis` 對每一幀呼叫 `PoseAnalyzer.addAnalyzeInfo`，其中 `is_left_ankle_landed` 每次都把該幀之前所有列逐列建 pandas Series 再算 rolling 變異數，但結果只取決於最後 5 個有腳踝的幀。單影片模式兩個 estimator 都會還原同一份資料，所以一球 184 幀要算 368 次，約 4.1 秒，不接擷取卡也會停頓。修正後只往回取最後 5 個有效點，用 `np.var(ddof=1)` 計算（與 pandas rolling 的 var 相同）。與原寫法在 replay 複本兩手別及隨機資料（缺點、NaN、多人）逐一比對 12,646 次，結果全部相同；還原一球降到 0.5～0.8 秒。剩下的時間主要是每幀 `pd.concat`。
- **播放中切換影片閃退**：`_open_replay_videos` 換影片前沒有停止播放計時器。`_playNextFrame` 看到影片已清空，呼叫 `playBtnClicked`，跳出「影片讀取中，請稍等」對話框。對話框自己的事件迴圈裡，新影片載入完成、`updateVideoInfo` 被執行，測試中 access violation 閃退。修正：
  - `_stop_playback()` 在 `_open_replay_videos` 與 `resetRecordTimer` 換影片前先停止播放。
  - 播放計時器遇到載入中或沒有幀時只停止，不跳對話框。
  - `VideoLoader.loadVideo` 在前一支還沒讀完時，把舊執行緒放進 `_replaced_loads` 直到它結束，並以 `_video_read` 忽略它的結果。原本舊的 QThread 執行中就被回收，Qt 印「QThread: Destroyed while thread is still running」後結束程式（舊程式碼跑新測試即重現）。
- 端到端（真的骨架模型、replay 複本每 6 秒切換一球、共 90 秒）：
  - 擷取卡已拔除，改由假裝置不斷送出先前從擷取卡擷取的 Rapsodo 畫面。
  - 讓 OCR 不停地讀（39 次，每次 2.0～2.45 秒），作為最壞情況。
  - 15 次切換都準時、沒有閃退，UI 最長停頓 1.34 秒；修正前同樣情境為每次 4.6～11 秒，且會整個卡死。
  - 停止擷取（關閉主視窗時）2.4 秒，等正在進行的那次讀取完成。
- 測試：
  - `test_ocr_process.py`：用假 reader 在真的子行程測訊息、讀取、錯誤、子行程意外結束、載入中關閉。
  - `test_rapsodo_source.py`：OCR 不擋擷取、只留最新畫面，EasyOCR 一次一個。
  - `test_video_loader.py`：讀取中換影片，只載入最後選的。
  - `test_pitch_replay.py`：播放中切換不跳對話框，落地判斷只看有腳踝的幀。

## Rapsodo OCR 讀錯（2026-12-10）

使用者以擷取卡播放 Rapsodo 測試影片（畫面顯示 MPH），`Db\Rapsodo\rapsodo_data_pitching.json` 寫入 13 筆，其中多筆是錯的（TODO P1-015）：

- 球速 164.0 寫了 3 次。
- 2 筆只有旋轉效率（39.0、40.0）。
- 1 筆只有球速 68.0。
- 同一球重複寫入（75.7／1807／12:22／96.3 兩次）。

原始畫面沒有存下，改用先前從擷取卡擷取的同一版面畫面（75.1／1848／12:46／95.2）重現。把它在 1920×1080 基準畫面中平移、縮放成 147 種位置，模擬找平板畫面時的誤差，比較修改前後的讀值。

### 成因

- **單位寫死成 km/h**：`ocr_process` 固定用 `PitchingOCRReader("kph", "cm")`，MPH 畫面用 km/h 的範圍（65–180）檢查。錯讀的 164.0 因此通過，真的 64.0 mph 反而會被擋下。EasyOCR 讀不出畫面上的小字「MPH」（讀成「KPH」），無法自動判斷單位。
- **欄位右側直寫的單位被讀成數字**：球速、旋轉數欄位內有直寫的「MPH」「RPM」，常被讀成尾端多出的 1（例如 75.11、18481）。
- **EasyOCR 漏讀或拆開小數點**：75.1 常被讀成「751」，有時數字被拆成兩段。
- **Tesseract 讀不出 Rapsodo 的粗斜體窄字**：擷取卡又把寬度壓成 0.75 倍。Tesseract 多半讀空，兩引擎的投票實際上只剩 EasyOCR。
- **兩引擎不同意時採用 EasyOCR**：EasyOCR 的錯讀因此直接寫入。
- **畫面位置偏一點，數字就被欄位框切到**：讀到的是半個數字。
- **任何一次讀到任何欄位就寫一筆**：畫面切換中途的讀值（只有旋轉效率、只有球速）也寫入。Rapsodo 列表點回先前的球，或閘門對同一畫面再次觸發時，同一球再寫一次。

### 修正

- `modes/pitching.py`（球速、旋轉數、旋轉方向、旋轉效率。V／H 位移帶正負號，維持原讀法）：
  - `_isolate_number`：以 Otsu 二值化找連通區塊，最高的區塊決定數字上下緣，上下緣都對齊的才算數字。數字框外（加 6% 邊距）全部塗成背景色，直寫單位與相鄰欄位的殘邊都不會進 OCR。數字碰到裁切邊緣（`cut`）時，該欄位寫 `null`，不讀半個數字。
  - `_upright`：給 Tesseract 的裁切先依畫面寬高比拉回 16:9，再在 0～0.35 的範圍內找使欄位投影最銳利的傾斜量，反向傾斜成正體。EasyOCR 仍讀原裁切。
  - `_easyocr_texts`／`_parse_number`：EasyOCR 的文字要符合畫面格式。
    - 一位小數：照讀。
    - 2～4 位純數字：視為漏讀小數點，在最後一位前補點。
    - 旋轉數：4～5 位數，取前 4 位。
    - 被拆開的幾段（每段信心 ≥ 0.5）：由左到右接起來再試。
    - 其他文字：不採用。
  - 兩引擎都有值但不同時，回傳 `None`。只有一個引擎有值時照常採用。
- `base_ocr_reader._read_field` 可直接傳入處理過的 `crop`。ROI 退化時改回傳 `(None, {})`，原本回傳單一 `None`，呼叫端解包會出錯。
- `ocr_process`：子行程載入 km/h＋cm 與 mph＋in 兩個 reader，每次讀取帶單位。
- `rapsodo_source`：
  - `load_velocity_unit`／`save_velocity_unit`：與擷取卡選擇一起記在 `Db\Rapsodo\source.json`，預設 km/h。
  - `ScreenChangeGate.settled`：畫面仍停在上次讀取的狀態。
  - `ScreenReadings`：同一畫面最多讀 3 次，球速要有 2 次一致才算一球。其他欄位取多數，或只讀到一種值時採用；有衝突寫 `null`。
  - `same_pitch`：判斷是不是已寫入過的同一球。球速相同之外，還要有至少一個其他欄位兩邊都讀到且相同（只有球速不算）。
- `capture_tablet_images.TabletImageCaptureThread`：
  - 每個畫面有編號。畫面換了或單位改了，進行中的讀值就丟棄。
  - 畫面停住、還需要讀值時再讀一次。
  - 已寫入過的同一球不再寫入。
  - mph＋in 的讀值換算成 km/h＋cm（`in_metric`，常數取自 OCR 的 `config`）再寫入與送到 2D 分頁。JSON 鍵改為 `velocity_kph(球速)`、`v_break_cm(垂直位移)`、`h_break_cm(水平位移)`。程式其他地方一向以 km/h 顯示球速。
  - `set_velocity_unit` 可在執行中切換單位。畫面還是剛寫入那一球時，換單位後重讀的結果取代那一筆（`DataWriter.replace_entry`），不另寫一筆。
- `pitch_widget`：Rapsodo 區來源選單旁新增「球速單位」選單（km/h／mph），只在即時分頁顯示，切換時立即生效並記住。

### 驗證

147 種位置的讀值：

| 欄位 | 修改前 | 修改後 |
|---|---|---|
| 球速 | 68 次對、71 次空值、8 次讀錯（75.0） | 147 次對 |
| 旋轉數 | 146 次對、1 次讀錯（1846） | 147 次對 |
| 旋轉方向 | 147 次對 | 147 次對 |
| 旋轉效率 | 126 次對、1 次空值、20 次讀錯（49.2、93.2、95.0） | 112 次對、35 次空值（數字被切到的極端位置） |

修改後沒有任何一欄讀錯。真的 OCR 子行程以 km/h 與 mph 各讀一次，每次 1.8～2.0 秒。

### 限制

- 06:45 那次的畫面沒有存下，無法用同一批畫面重跑。
- 一球要讀兩次，數字約在畫面停住後 4 秒才寫入，比以前晚約 2 秒。匯出 `*_BRandRapsodo.json` 在錄影寫完、回放分析完成後才進行，預期仍在讀完之後，但尚未用擷取卡加相機實測。
- 測試影片是 MPH 時，要在「球速單位」選 mph。

### 測試

- `test_rapsodo_ocr_reader.py`（新增）：以合成欄位測只留數字、切到不讀、扶正變寬、EasyOCR 文字格式、兩引擎同意／不同意／只有一個。
- `test_rapsodo_source.py`：單位記憶、閘門 `settled`、`ScreenReadings` 與 `same_pitch`。擷取執行緒測一球只寫一次、mph 畫面寫成 km/h、畫面換掉時丟棄讀值、停住時再讀。
- `test_pitch_replay.py`：單位選單只在即時分頁顯示，切換時記住並通知擷取執行緒。
- 全部 531 個測試通過，測試沒有寫入 `Db`。
