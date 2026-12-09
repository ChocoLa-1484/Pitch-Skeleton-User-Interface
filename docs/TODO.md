# 專案工作區（AI 協作規範 + 問題追蹤 + 待辦）

> **這份文件給 AI 助手看**（Claude / GPT / 其他模型）。人類閱讀的白話說明請見 [DEVELOPMENT.md](DEVELOPMENT.md)。
> 最後更新：2026-10-09

---

## 【當前工作交接狀態】

> **接手的 AI 請先讀這一段。** 這裡記錄「上一位助手做到哪、下一步該做什麼」，每完成一個階段性步驟就會更新。
> 若此區塊顯示「無進行中任務」，代表上一段工作已告一段落，可直接從下方待辦清單挑選。
> **每次開始前先檢查是否有新的 PR**（方法見「第一部分 → 工作原則」第 8 條）。

**更新時間**：2026-11-15

> 以下四段是同學 ChocoLa-1484 在 update 分支寫的交接（2026-12-03～12-05），在 PR #7 合併之後。

**新安裝包與自動下載（2026-12-05，使用者決定）**
- 使用者決定：所有電腦仍下載含 Spinnaker 的完整安裝包，不拆成兩份；雲端改成「知道連結的任何人」可下載。
- 新安裝包 `Pitcher_安裝包_20261205.zip`，1.27 GB，SHA-256 `d8adf55d…2fa5`。檔案放在 zip 最上層，共三部分：
  - `安裝順序.txt`。
  - `01_Spinnaker_4.0.0.116\`：學姊整理的 5 個安裝檔加 cp38 wheel，來源是 `D:\學姊東東\Spinnaker_4.0.0.116_Install`，wheel 的 SHA-256 與本機已安裝的相同。
  - `02_模型權重_Db_pretrain\`：
    - `epoch_210.pth`：使用者決定放 1.18 GB 原檔（含 688 MB AdamW optimizer 狀態，可接續訓練）。只留 `state_dict` 與 `meta` 可縮到 344 MB，mmpose 載入後 151 個張量逐位元相同，但不採用。
    - `yolo26m.pt`。
    - `yolov8_s`。
- 用 Windows 檔案總管的 zip 處理（等同「解壓縮全部」）解開，中文檔名正確，9 個檔案與來源逐一比對 SHA-256 相同。
- 拿掉的權重：yolov7_x、yolov8_x、mot17_sbs_S50（ReID 沒啟用，程式也不從 `Db\pretrain` 讀它）。拿掉的 Spinnaker 檔案：VCRedist、說明文件、範例、GigE。
- `install.bat` 第 5 步：專案旁沒有 `Pitcher_*` 資料夾、又缺 `epoch_210.pth` 或 PySpin 時，執行 `Src/tools/fetch_install_package.py`。
  - 它依 `environment/install_package.txt` 用 gdown 下載，比對大小與 SHA-256，解壓縮到專案旁。
  - 下載失敗且缺骨架模型時不寫狀態檔，下次啟動重試；連結未設定（exit 2）時略過。
- 驗證：
  - 單元測試 8 項。
  - 真實 zip 走完下載後流程（下載以複製代替）。
  - 假 conda/python 沙盒 37 項，含中文資料夾名，以及含空白與括號的路徑。
- **待辦**：
  - 已完成：使用者上傳並設定分享，連結已填進 `install_package.txt`，README 的雲端連結也改指向該檔案；實際用 gdown 下載 1.27 GB、比對 SHA-256、解壓縮成功（2026-12-05）。
  - 雲端資料夾裡的舊 3 GB 安裝包是否移除，由使用者決定；新安裝包已含同一個 1.18 GB `epoch_210.pth`。

**人物偵測器預設改回 YOLO26m（2026-12-05，使用者決定）**
- 使用者要求預設改回 YOLO26m，上游也一起使用，取代 PR #7 合併時「維持 YOLOv8s」的決定。
- 改了這些地方：
  - `person_detector.DEFAULT_DETECTOR = 'yolo26m'`。
  - 鎖定檔加回 `ultralytics==8.4.202`、`ultralytics-thop==2.2.5`。
  - install.bat 在 `Db\pretrain\yolo26m.pt` 不存在時，用 ultralytics 從 GitHub release v8.4.0 下載。實測下載的檔案與本機原有的 MD5 相同。install.bat 的權重檢查也改成 yolo26m.pt。
- 沒指定偵測器、但缺 yolo26m.pt 或 ultralytics 時，程式改用 YOLOv8s 並印出提示，避免沒網路的電腦開不了分析。有用參數或 `PITCH_DETECTOR` 指定時不會改用。
- 仍未在實驗室主機比較 YOLO26m 與 YOLOv8s 的骨架與關鍵幀差異。

**start.bat 自動安裝（2026-12-05）**
- 使用者要求雙擊 start.bat 時自動安裝套件。三個啟動檔隱藏視窗前先跑 `install.bat --ensure`：比對 `environment/install_state.txt`（不進 git）記下的 install.bat、requirements-lock.txt、conda_explicit.txt 的 MD5 與環境資料夾，沒變就直接啟動（約 0.2 s），否則在同一視窗完整安裝，成功才寫狀態檔。另有 `--check`（只回報）。
- 順便修正既有問題：專案路徑含括號且旁邊有 Pitcher_* 安裝包時，install.bat 的括號區塊會語法錯誤。
- 以假的 conda／python.exe 沙盒驗證 24 項（首次建立、未變跳過、鎖定檔或 install.bat 變更重裝、匯入失敗不寫狀態、環境刪除重建、start.bat 先裝再隱藏啟動），一般路徑與含空白括號路徑都通過。未在使用者的 Pitcher 環境實跑：本機 kwarray、ninja、protobuf、timm、tzdata、wcwidth 比鎖定檔新一個小版號，第一次 start.bat 會照鎖定檔降版。

**木框 ArUco 角點檢查（2026-12-03）**
- 自動偵測原本就有（拍照、匯入、重新偵測按鈕、幾何視窗）。以 NCKU 內參合成影像模擬發現：黑框外沒有白邊時 ID 仍能解碼，但角點偏 7–25 px 並被當成已辨識。`wood_frame_aruco.corner_check` 沿四邊量明暗交界，沒有白邊（no_margin）或偏離 > 2 px（misaligned）就不填點、提示補拍或手動標記，角點存 `rejected_points`。模擬中擋下 40/41 個偏差 > 3 px 的角點，誤擋約 2%。尚無實拍木框照片可驗證。
**【PR #7 合併（2026-11-15，使用者同意）】**
- 同學 ChocoLa-1484 的 PR #7（12 個 commit，基於當時 main，無舊歷史、無衝突）：FLIR 1–5 台獨立預覽、左右投相機設定、木框 ArUco 與形狀校正、棋盤預設 8×7／100 mm、骨架效能與 UI 主題、YOLO26 偵測器選項、bat 隱藏視窗並寫 `Db\Logs`、GH3 YAML 高度 1084→1080。
- 合併時調整：(1) 不收 45 MB 簡報 `docs/Proj_Sports_Bullpen_..._楊乃諺.pptx`（公開 repo，原檔仍在 PR 分支）；(2) 新文件併入既有文件：`FIRST_SITE_CALIBRATION.md` → CALIBRATION.md 第 9 節，`FLIR_PREVIEW.md`、`PERFORMANCE_UI_20261030.md` → DEVELOPMENT.md 最後兩節；(3) 本區塊順序還原，PR 刪掉的 PR #6 紀錄補回；(4) **人物偵測器預設維持 YOLOv8s**（使用者選擇），YOLO26 為選用，`ultralytics` 不放進鎖定檔（維持與實驗室環境一致），README 寫明另外安裝方式。
- 驗證（2026-11-15，使用者筆電）：此機沒有 Pitcher 環境與 Db，改用版本相近的 `Skeleton` 環境（Python 3.8.20、torch 2.0.1+cu118、mmpose 1.3.1；無 mmyolo），PySpin 用只供測試的假模組（此機 SDK 為 4.2，沒有 cp38 wheel）。逐檔獨立程序：main 基準 24 檔 218 項全過；合併後 30 檔 293 項全過（`test_video_3d_replay` 跳過 1 項，main 相同）。`test_pitch_hand_ui` 當時需要 `Db\Record` 存在（暫建空資料夾測完已刪除），已由 P1-013 修正；修正後不建 Db，30 檔 294 項全過。
- **待辦**：實驗室主機（Pitcher 環境、真 PySpin）再跑一次全部測試並開主程式；YAML 1080 之後的新錄影與 1080 內參尺寸一致，舊 1084 錄影仍需對應舊內參；YOLO26 與 YOLOv8s 實機比較後再決定是否換預設（2026-12-05 使用者已決定改回 YOLO26m，見上方）。

> 以下到 PR #6 紀錄之前，是同學在 PR #7 中寫的交接原文（2026-10-28～11-05），文件連結已改為合併後的位置。

**FLIR 個別接收與畫面開關（2026-11-05）**
- 使用者需要接 5 台但只使用其中 4 台。每格新增「接收資料」和「顯示畫面」獨立勾選；停用接收會由背景執行緒停止取像並釋放相機，保留可操作卡片，重新啟用重計統計。
- 隱藏畫面會停掉抽樣複製／轉色／繪圖但繼續接收；依序號在本次執行保留選擇，重掃／拔插不會重開被停用的相機。保留 30 FPS 預覽、1920×1080 和全速接收；不新增錄影／影格存檔。
- 10 項離線測試通過，包括五台只收四台、停用不自動重啟、拔插後保留選擇、隱藏預覽仍接收且無轉色、UI 控制正確序號。五台實機短測：24380121 隱藏畫面仍收幀，關閉接收後執行緒停止、其餘四台維持運作，再啟用恢復 (1080,1920,3) 畫面，最後 SDK 正常釋放。此次短測該台隱藏時約 54 FPS、恢復時約 24.5 FPS，僅確認開關功能，不宣稱五台吞吐已達標；長時間效能仍待量測。

**FLIR 獨立多機預覽（2026-11-04）**
- 最新需求：預覽改回 30 FPS（抽樣 1/30、介面 34 ms），相機每次連線設定並確認 1920×1080 ROI；尺寸範圍／步進／可寫性檢查失敗會顯示原因，合法時保留原 ROI 偏移。保留使用者原有兩份 GH3 YAML 的 height=1080 修改。7 項離線測試通過；6 秒背景實機短測偵測到 4 台（21055356、21091478、24380117、24380121），全部收到 (1080,1920,3) 影格，結尾最近 2 秒實收 180.5–181.5 FPS，正常釋放 SDK；不代表長時間顯示效能已驗證。
- 使用者接續要求試用 60 FPS 顯示：預覽抽樣上限改為 60 FPS，介面以 17 ms 精準計時器刷新，保留全速接收和原統計。同步更新操作文件與原有抽樣測試；尚未實測此顯示速率的多機效能。
- 後續需求：以 hub 連線，檢查每台實收是否約 180 FPS，畫面只需 30 FPS。已移除取像限速，使用 OldestFirst 逐幀計數，預覽深複製後由獨立執行緒轉色；新增最近 2 秒／平均接收 FPS、完整／不完整／Frame ID 跳號／取像錯誤與設定 FPS。保留相機原速率設定，不將設定值當實測結果。
- 本輪 6 項離線測試通過，包括 180 FPS 模擬 2 秒接收 360 幀、最多 60 份預覽抽樣、轉色阻塞不擋取像、斷流速率歸零、不完整幀與跳號分離、重連紀錄。
- 實機背景擷取約 32 秒：3 台設定均為 180.759 FPS；結尾最近 2 秒均實收 90 FPS。21055356／21091478 本次各約 31.3 秒，平均 101.6／101.4 FPS；24380121 最終連線約 17.2 秒，平均 90.6 FPS，表示期間曾重新連線，其先前統計已重設。各最終連線快照的不完整／跳號／錯誤為零，不代表整段零錯誤。已補上跨重連計數與上次中斷原因；原始結果在 local/flir_preview/hub_measurement.json。尚不能歸因於 hub，下一步可比較單台直連、hub、曝光與傳輸設定。
- 使用者要求 1–5 台 FLIR，接一台顯示一台，暫不做同步。新增 `main_flir_preview.py` 與 `start_flir_preview.bat`，不載入骨架模型。
- 各台背景獨立連續取像、最新影格預覽、自動重掃與重連、序號／預覽 FPS／錯誤狀態、依台數網格排版。操作見 DEVELOPMENT.md〈FLIR 多相機即時預覽〉。
- 已完成實作，4 項離線測試通過（模擬插拔／5 台上限／資源釋放／影格複製／0–5 台 Qt 布局）。本機 SDK 載入、零相機掃描及停止正常；目前未偵測到實體相機，下一步接上 1–5 台確認實際畫面、插拔和頻寬。沒有待決策事項。

**關鍵幀／骨架效能與主程式 UI（2026-10-30，實作及離線驗證完成）**
- 使用者授權優化 `main.py` 的左右投 FC／MER／BR 偵測、縮短骨架分析時間，並美化配色、改善不同螢幕與 DPI 的排版。
- 已完成 CPU 小型平滑、骨架歷史／快取同步、事件陣列快取及向量化視窗、已分析幀略過量測、約 10 Hz 分析預覽。2D 重新分析不受慢動作倍率拖慢；單片重用骨架並於結尾判定事件，關閉掃描不誤報完成。
- 深藍／青綠主題、三關鍵幀色卡、DPI 支援、窄視窗下移設定區與捲動已接到 main.py。100%／150% DPI、1024／1366／1600／1920 寬四分頁共 32 組離屏布局檢查完成；無水平溢出，較短畫面可垂直捲動。
- 105 項相關測試通過。RTX 4090 的 P05 80 幀推論／平滑由 2.614→2.024 s（約 -23%，不含載入／解碼／UI）；109 組骨架、左右投 2,592 次事件結果與原 v3 相同。190 幀逐步事件判定 244.94→52.45 ms。詳見 [DEVELOPMENT.md〈骨架分析效能與介面更新〉](DEVELOPMENT.md)。
- 已發現並修正：平滑只改 person_df、下幀合併又從 person_data 還原原始座標，造成快取／匯出不一致。新推論會保留連續平滑，既有骨架不重算。
- 已知限制／下一步：P05 全片新推論兩版皆缺少準備幀，不能宣稱改善命中率；2D 左投數值仍有舊右手固定索引，事件時刻與數值須分別核對。真正 3D 繪圖、跨實體螢幕拖曳與相機仍需實機確認。未修改 Db 錄影／校正檔。

**木框厚度與 ArUco 更新（2026-10-28）**
- 使用者新圖取代上一版尺寸：F2 Y＝232 mm；側面 X＝363 mm、Z＝106／338 mm，已包含 3 mm 厚度。使用者確認座標就是邊長 232 mm 的 ArUco 黑色外框四角。
- ID 以使用者再次確認的圖案為準，取代其最初文字：DICT_4X4_50，**正面 ID 0、側面 ID 1**。正面標準圖案逆時針 90°；OpenCV 標準角點順序映射 F4/F1/F2/F3，側面映射 S1/S2/S3/S4，不依畫面位置重排。
- 木框雙機即時拍照／照片匯入自動辨識四角；幾何校正匯入單台照片自動辨識八角，保留手動修正與明確重新偵測入口。背景偵測不自動覆蓋已有人工標記，持久化失敗回復原資料；缺少或重複 ID 不取另一塊板代替。
- ArUco 配置與幾何保存在 target／session；舊工作階段保留舊座標、無 ArUco 配置仍為手動。厚度更新後應建立新工作階段重新校正幾何。現場指南與校正中心說明已同步。
- 已通過 58 項相關回歸測試（7 個檔案）：真實 OpenCV ArUco 解碼的四方向、透視、缺 ID／重複 ID、即時擷取／背景匯入、單台八角匯入、手動保留／寫檔失敗回復，及木框幾何、外參、雙棒、匯入流程、校正中心。仍需實體相機與板子現場驗證。

**校正更新（2026-10-28，完成程式與離線驗證）**
- 使用者要求：棋盤預設 8×7 點、每格 100×100 mm；main.py 左右投相機與 2D／3D 自動切換；木框採新實測點位並提供非 90 度幾何校正；新增第一次進場操作指南。
- 使用者已確認 8×7「內角點」（實體 9×8 格）、圖上單位 cm；程式換成 mm，保留 F2 高度 23.3 cm。各校正入口統一預設；歷史 7×7 資料與測試使用明確規格，不更改既有校正結果。
- `main.py` 提供「2D 相機 → 左右投相機設定」，每組填 CF／CS 序號及各方法外參。左右投控制同步 2D／3D，相機已開時關閉再重連；錄影中阻止切換。新錄影保存手別、相機序號與校正快照，2D／3D 載入自動恢復手別；左投未填序號時不猜設備。
- 木框採新 8 點。`calibrate_wood_frame_geometry.py`：同一已校正相機拍 12–20 張、每張同時含兩面八點，固定面內實測尺寸並擬合兩面剛體關係，拒絕重複、低傾角、壞點與近似多解。匯出 target JSON 可載入木框 PnP，舊／新工作階段各自保留 target。
- 木框 PnP 可指定 `world_pair_id` 作為場地原點照片；維持多姿態選出的雙機外參，另求參考姿態並保存 `world.cameras.*.T_world_from_camera_mm`。主程式 3D 仍使用側面相機座標；指南說明 mm／m 換算及世界座標轉換。
- 新增首次到場操作單（合併時併入 CALIBRATION.md 第 9 節）：內參、各種外參、木框幾何、15 組移動＋3 組固定原點、5 組獨立實尺檢查，以及左右投設定與備份。
- 驗證：Pitcher 環境逐檔 15 組測試共 146 項通過，涵蓋新／舊棋盤、木框多視圖真值／雜訊／低傾角／重複、世界參考組、雙棒、照片匯入、主視窗左右投同步／模擬相機重連／錄影保護、快照與 2D／3D 回放。幾何工具 CLI --help 與兩校正視窗離屏布局已檢查；未用實體相機驗證。下一步：填實際左右投序號，依現場指南拍攝校正與獨立驗證照片。

**【PR #6 合併（2026-10-27，使用者同意）】**
- 同學 ChocoLa-1484 的 PR #6：手動座標標註視窗把面板分成上方（按鈕、檔名）與下方（點位說明、尺度），`eventFilter` 讓兩個面板上下區塊等高，兩張圖對齊；長檔名改為換行。Git 依改名自動套用到 `Src/calibration/calibrate_manual_coordinates.py`，無衝突。
- 順帶修正 PR #5 的不穩定測試 `test_new_resolution_or_still_image_resets_annotations`：原本用 `assertIsNot` 比對新舊 `QGraphicsPixmapItem`，但它不是 QObject，刪除後新物件可能配置在同一位址，sip 回傳同一個 Python 包裝物件（重現約 22%，main 與 PR #6 相同）。改為檢查新 pixmap 尺寸 800×600；程式行為未修改。

**【PR #5 合併（2026-10-22，使用者同意）】**
- 同學 ChocoLa-1484 的 PR #5：木框 PnP、雙棒八球 8-point、手動座標標註三個視窗（下方三段是同學的交接原文），並由原作者移除粉紅球十字架計算。
- 依 main 的分層調整位置：視窗 `calibrate_wood_frame.py`、`calibrate_two_rods.py`、`calibrate_manual_coordinates.py`（原 `UI_Control/manual_coordinates.py`，改名避免與計算模組同名）與共用匯入 `calibration_import.py`（原 `UI_Control/controllers/`）都移到 `Src/calibration/`；計算模組改從 `chessboard_cross/` 匯入棋盤與螢光球函式。下方三段提到的入口路徑以此為準。
- 校正中心：移除十字架，外參加入「木框 PnP」「雙棒八球 8-point」，新增「其他 → 手動座標標註」。README 只留使用方式；`PROJECT_LAYOUT.md` 的補充併入 `DEVELOPMENT.md`；CALIBRATION.md 第 7 節為雙棒、RoMa 改為第 8 節。`chessboard_cross/` 資料夾名稱沿用（已無十字架），避免大量改 import。
- **待實機驗證**：木框與雙棒都只做過合成資料與離屏 UI 測試，尚未用實體相機和實物拍攝驗證，也還沒和其他外參方法比較。

**校正 UI code review 與優化（2026-10-21，完成）**
- 修正雙棒重複照片可湊滿樣本並污染保留驗證：分組前檢查雙視角球心 RMS ≤1 px 的重複姿態、列出組別供略過與補拍。遠近提示改為同一根棒跨照片比較；最終三角化診斷改為批次計算。
- 木框／雙棒共用背景照片匯入，可顯示進度、取消或關閉視窗後安全清理；單次允許補一組。完整驗證及 session.json 保存成功才接受，讀圖、部分寫入與保存失敗均回復既有工作。取消旗標獨立保存，處理 worker 已結束但 GUI 尚未提交的競爭條件。
- 雙棒標記／撤銷／反轉／確認／提取在寫檔失敗時還原資料；載入失敗不改提取設定，驗證確認及提取紀錄格式、拒絕重複球心。來源圖讀取失敗會清空畫布，避免在舊圖標記新組。
- 即時預覽跳過相同影格並重用 pixmap，保留縮放／平移；手動座標匯入再匯出保留原始 created_at。
- 驗證：12 個相關測試檔共 84 項通過（新增 review 回歸 28 項），以 Pitcher 環境逐檔獨立程序執行，涵蓋取消／關閉競爭、背景事件回應、壞圖／尺寸／部分寫入清理、儲存失敗還原、幾何與既有 CLI 相容性。未控制實體相機，未修改正式 Db 校正資料。

**雙棒八球 8-point UI（2026-10-21，完成）**
- 新入口 `calibrate.py --two-rods`／`calibrate_two_rods.py`。兩棒各 4 顆、球徑 50 mm；使用者確認球心間距 A=200/120/180、B=100/140/210 mm。同步拍照或匯入至少 15 組 cf/cs，沿用螢光球提取器、共線性與交比分組，再由使用者確認 A/B 與實體上下球號；支援反轉、手動修點、略過、提取參數調整與草稿讀回。
- 依實際取樣提供九宮格位置、投影角度與表觀大小變化提示；不把影像提示當作真實三維姿態。80% 組別做 RANSAC + 8-point + E／極線精修，用棒內已知距離換算毫米；20% 保留檢查。兩棒之間無固定距離假設。輸出 `Db/Calibration/two_rods/stereo.json`，相容公制 8Points 讀取器。
- 驗證：新增 7 項雙棒幾何／雜訊／退化拒收／提取／15組匯入／確認與讀回測試通過；木框 UI 5、螢光球 4 項回歸通過。已檢查 1000×700 與一般大小離屏 UI；未控制實體相機、未變更正式 Db 校正值。木框 UI 僅抽出點 ID、工作階段規格及組數設定供共用。

**木框 PnP 與手動座標 UI（2026-10-21，完成）**
- 使用者指定固定木框座標（mm）：正面 F1..F4 = (80,320,-3)、(320,320,-3)、(320,80,-3)、(80,80,-3)；側面 S1..S4 = (403,320,30)、(403,320,270)、(403,80,270)、(403,80,30)。紙板厚度 0.3 cm = 3 mm 已包含在座標，UI 不需輸入尺寸。
- `calibrate.py --wood-frame`／`calibrate_wood_frame.py`：沿用既有內參，雙機拍照指引預設 15 組、同名 cf/cs 照片匯入、四點標記、誤拍略過、工作階段自動保存與讀回。依跨組雙機一致性與重投影誤差選出最佳一組，檢查平面雙解及正深度，匯出相容既有量測讀取器的 metric_stereo_v1／mm（含木框世界外參、內參、來源點位與診斷）。
- `calibrate.py --manual-coordinates`／`manual_coordinates.py`：另選正面／側面原點與 XYZ 圖片、尺度圖片，標註 O/+XYZ 與已知距離 A/B，支援 mm/cm/m、JSON 匯出與載入、來源圖重新連結。這些資料是二維投影方向與局部尺度，不會自動變更 PnP 世界座標或單獨恢復三維。
- 依使用者指示移除 `cross_calibration.py`、`calibrate_cross.py` 與專屬測試；獨立螢光球工具保留。下方較早交接中的「保留十字架」是歷史紀錄，本次授權已取代。
- 驗證：木框後端 14、木框 UI 5、手動標定 10、既有校正流程 8、校正取樣 5、螢光球 4、目錄及入口 3 項通過（共 49）。覆蓋固定雙平面幾何、錯配與雙解、JSON 讀寫、EXIF 像素一致、草稿／略過／最佳匯出、模擬取像失敗。已檢查兩個 UI 離屏畫面，木框含 1000×700 版面；未以實體相機與木框驗證，未改正式 Db 校正資料。
- 2026-10-21 最後啟動確認：木框實際 main() 入口（含可選 SDK 預載入）成功開啟並關閉，回傳 0；沒有連接或控制相機。

**【校正中心與 3D 座標修正（2026-10-20，使用者同意）】**
- 使用者目前主軸：**實作 RoMa 外參**。其他校正方法保留作為比較基準（學姊校正桿 01/02 已整合進 calibrate.py；03_3d.py 是 baseline 驗證，保留）。
- 新增 `Src/calibration/calibration_center.py`（`start_calibrate.bat` 開啟）：內參（即時拍攝／照片資料夾）與外參（RoMa、校正桿手點、03 驗證、棋盤格 PnP／8Points、十字架）在同一視窗點選；RoMa 在視窗內以 Roma 環境執行。`start_roma.bat` 與 tkinter 版 RoMa 視窗刪除（功能已在校正中心）。測試 `test_calibration_center.py`。
- 3D 舊版估算一律以側面相機為原點（PR #4 改成 CF 在前後原點變正面，視角差約 90°）：viewer 內部對調輸入，與學姊原本計算差異 0.0；舊快取自動重算。
- P1-012（關鍵幀判定成功率 35/77）：使用者同意交給同學調整，統計表在 `local/extrinsic/out/events_survey.csv`。

**【PR #4 合併（2026-10-20）】**
- 同學 ChocoLa-1484 的 PR #4（標題「fix main.py」，實際是 2D／3D／回放比較三頁重構）：新增 `Src/analysis/pitch_events.py`（2D、3D 共用的 FC／MER／BR 判定）、`pose_replay.py`（已存骨架的幀號換算）、比較頁選影片對話框、關鍵幀跳轉；3D 統一「載入影片」，CF 一律為第一支，舊版估算模式交換內參並轉置 F（數學正確）。
- 衝突兩處：`video_widget_2.py` 採用 PR #4 新版面並保留「預設舊版估算」與 `chessboard_cross` 新路徑；PR #4 對 `PROJECT_LAYOUT.md` 的補充併入 `DEVELOPMENT.md` 最後一節。
- 驗證：16 組測試逐檔全部通過（155 項，含 PR #4 新增的 4 組）；主程式無畫面模式可啟動。

**【PR #3 合併與校正整理定案（2026-10-14，使用者同意）】**
- 採用 PR #3 的分層架構；main 上 PR #3 之後的修改逐項移植：3D 分頁選 CS 或 CF 都自動載入兩支（`Src/cameras/video_control.py`）、內參鏡頭焦距檢查與長焦鎖畸變（`calib.py`／`calibrate.py`）、`calib_store.save_fundamental(extra=)`、RoMa 工具與視窗版、`start_roma.bat`、文件與 TODO。
- 校正程式依使用者要求集中到 `Src/calibration/`：`calibrate.py`、`calib.py`（原 PR #3 放在 `UI_Control/`）、共用 `calib_store.py`／`calibration_workflow.py`、`chessboard_cross/`（同學的棋盤格／十字架／螢光球）、`roma/`。5 支舊設備工具刪除；學姊 01／02／03 留在 `Src/legacy/calibration/`。
- `calibrate.py` 新增「只做內參」：兩台內參完成即發布內參與角色（`publish_intrinsics`，同樣先備份、失敗還原），不動既有外參；外參改用 RoMa。
- `docs/PROJECT_LAYOUT.md` 併入 `DEVELOPMENT.md`〈程式目錄與攝影機設定〉。逐檔測試全部通過（新增 publish_intrinsics 測試）；各 CLI 從專案根目錄 `--help` 正常、主程式無畫面模式可啟動、RoMa 視窗版實跑正常。
- 本機已用 10/08 牛棚 142 對棋盤照片產生 `Db/Calibration/chessboard/{pnp,8point}/stereo.json`（1920×1084），只適用 10/08 牛棚那組相機位置。
- 2026-10-14 使用者同意後完成：3D 分頁「3D 外參」預設改回學姊方法（舊版估算，讀 calibration.json）；內參工具在板子傾斜轉軸過度集中（集中度 > 0.8）時警告；新增 `start_calibrate.bat`。

**UI_Control 分層與主程式攝影機設定（2026-10-14，完成）**
- 使用者授權依功能分資料夾、更新路徑，將舊版／重複功能獨立保留，並在 main.py 加入曝光、焦距與顏色設定。
- 已遷移至 Src/{calibration,cameras,analysis,pose,rapsodo,common,tools,legacy}；UI 留下入口、widgets/forms/rendering/viewers/controllers。統一 Src.* 匯入與 Src/paths.py 資源路徑，舊目錄只剩快取的部分已清理，trt_cache 保留。
- 使用者原有 calibrate_cross.py、chessboard_metric.py 預設資料集與 CALIBRATION.md 照片表格修改保留；遷移前快照位於系統暫存 pitch_ui_migration。
- 共用硬體控制／主程式工具列及設定視窗已完成，10 項模擬硬體／Qt 測試通過；曝光、增益、白平衡讀回再保存，存檔失敗還原，鏡頭依可寫節點開放，錄影／斷線禁止套用。未改相機內參矩陣模擬焦距。
- 逐檔測試共 119 項：118 通過，1 項 P05 實錄仍因影片 1920×1084 與目前內參 1920×1080 不符而拒收（既有資料問題）。校正／照片／球偵測／量測、投手選人、2D 回放與 3D 合成測試通過。逐檔日誌在 local/layout_validation/；全套同程序執行會遇到本機 OpenCV／Qt／torch DLL 順序限制 WinError 182，應逐檔測試。
- 主視窗四頁與設定入口完成 smoke（模型／相機模擬，未推論或控制實體鏡頭）、main_metric 輕量模式啟動成功；9 個 CLI 以其他工作目錄啟動 --help 通過，活動模組 import／字型／設定資源路徑檢查通過。操作與新目錄見 docs/DEVELOPMENT.md〈程式目錄與攝影機設定〉，舊版與缺件清單見 Src/legacy/README.md。
- 使用者 2026-10-14 要求直接延續，沒有待核准事項。下一步由使用者連相機核對實際可寫控制；手動鏡頭不支援電子焦距／對焦，需手動調鏡頭環。實體距離量測仍需與錄影匹配的校正檔。

**【棋盤格內參／外參／量測拆分（2026-10-13）】**
- 使用者要求分開棋盤格內外參。內參保留 calibrate_chessboard.py；新增 calibrate_chessboard_extrinsic.py，提供 pnp／8point／both，讀取既有內參與角點，或用 --images 另讀同規格同步棋盤照片。輸出沿用 metric_stereo_v1，無需投球影片。
- 量測入口改為只讀既有 stereo.json，缺外參時提示先執行新命令，不再暗中重算。外參解算與 load_rig 抽至 cv_utils/chessboard_extrinsic.py；原 metric_session.load_rig 呼叫仍相容。
- 進場已有使用者修改的 calibrate_cross.py、chessboard_metric.py 預設路徑與 CALIBRATION.md 十字架照片路徑，保留。
- 驗證：test_chessboard_metric 16 項、test_chessboard_extrinsic 3 項、test_metric_session 12 項通過；新 CLI 合成幾何驗證兩種方法均恢復已知 R／t，不需影片，來源內參位元組保持不變。量測 CLI 用已存外參完成實際暫存影片／點位測試，不重算外參。--help 與 diff 檢查正常。
- test_video_3d_replay 13 項通過、1 項本機 P05 測試失敗：影片為 1920×1084，而現存 Db/Calibration/chessboard/pnp/stereo.json 的 CF 內參為 1920×1080；拒收發生在既有 video_widget_2 尺寸檢查，load_rig 搬移前後 AST 完全一致。未改校正值或影片以繞過檢查。
- 操作文件已更新為內參 → 獨立外參 → 量測。後續若分析 P05，須指定與該錄影相符的校正檔；本輪未重算正式校正資料。

**【2026-10-13 本輪完成（使用者同意）】**
- PR #2（同學：照片校正內參、SB 旗標修正、單一投手鎖定）已合併；`calib.py` 衝突保留雙方功能，同學的 P1-009 改編號為 P1-011。
- 3D 分頁選 CS 或 CF 都自動載入兩支，順序固定為 CS→CF（第一支一定當側面套 K_S）。
- 內參工具新增「鏡頭焦距」：fx 與焦距推算值差 15% 以上警告；≥ 25 mm 自動鎖畸變。
- 校正程式整理（2026-10-14 隨 PR #3 定案）：集中到 `Src/calibration/`（`calibrate.py`、`calib.py`、`chessboard_cross/`、`roma/`），5 支舊設備工具刪除，學姊 01／02／03 在 `Src/legacy/calibration/`。
- 新增 `Src/calibration/roma/roma_extrinsic.py`（使用者要求推上 GitHub，下週牛棚實測）：Roma 環境安裝與用法見 `docs/CALIBRATION.md` 第 7 節。研究實驗數據仍只記在本機 `local/`。
- 待使用者決定：3D 分頁「3D 外參」下拉選單預設改讀 `calibration.json`；校正工具加入「板子都朝同一方向轉」警告。

**【SB 偵測失敗原因查證（2026-10-13）】**
- 使用者確認修改後，已修正 SB 的 `flags=` 傳法並加入失敗時 EXHAUSTIVE 重試，成功視角記錄實際 detector／flags；未重算／覆寫現用內參。
- 根因見 P1-010：`chessboard_metric.detect_folder` 把旗標放在 SB 的第三個位置參數（corners），應明確傳 `flags=`。
- Pitcher 環境（本次 OpenCV 回報 5.0.0）實測 `Calibrate_Picture_Chessboard` 各 87 張：目前寫法 CF 80／CS 8；改用 `flags=CALIB_CB_NORMALIZE_IMAGE` 測試 CF 87／CS 85；傳統方法加 adaptive/normalize 均 87。角點成功率不代表已驗證內參／3D 精度。
- 已用正式 detect_folder 重驗整批：CF 87/87、CS 87/87（CS 有 2 張經 EXHAUSTIVE 重試成功）；16 項 test_chessboard_metric.py 測試通過，涵蓋旗標關鍵字、只重試失敗照片、兩次失敗才列入失敗名單。驗證不產出新內參或更新既有 detections.json；文件已提醒首次套用勿使用 --reuse-detections。

**【calib.py 從照片計算內參（2026-10-13）】**
- 使用者確認需求是讀取資料夾的棋盤格照片，再計算內參；不是載入既有 JSON／NPZ。
- 已加入單台照片資料夾匯入與相機序號欄位，沿用現有角點精修、品質評估及儲存流程。中文路徑可讀，尺寸不符／無角點／相鄰重複照片略過，取消或整批無效保留原樣本，成功才取代。即時相機與照片不可混用；改棋盤格規格後必須重取樣。
- 精靈沿用的 Collector 隱藏照片匯入，避免繞過其 session 原始影像紀錄。19 項 `test_calibration*.py` 測試通過，含合成棋盤圖的實際角點偵測、中文路徑、尺寸／壞檔／重複略過、取消保留樣本及離線寫出 JSON／NPZ。測試只寫暫存資料夾，現用校正檔未改動；照片校正精度仍依實際樣本品質決定。操作說明已補入 `docs/CALIBRATION.md`。

**【單一投手鎖定（2026-10-13）】**
- 使用者要求減少骨架跑到旁人，只偵測畫面中央的投手。主程式使用 `skeleton/detect_skeleton.py`，不是 `_new.py`。
- 根因：原本逐幀選最大框，且用當幀排列編號當人物 ID；無框仍呼叫 MMPose，而其空框預設為全圖推論。
- 已改為中央區域取得單人、依框位置與重疊持續追蹤、固定輸出 ID 1；漏偵測不輸出舊框或全圖骨架，連續遺失 15 幀後允許重新由中央取得目標。每個 estimator 各自保存狀態，reset 清除。
- 驗證：Pitcher 環境 `test_pitcher_target.py` 15 項、`test_pitch_replay.py` 16 項通過；涵蓋偵測順序改變、中央選人、跨步離開中央、短／長漏偵測、空幀不跑全圖推論、雙 estimator 狀態隔離及回放相容性。
- 下一步：現場確認投手與旁人重疊、快速跨步時的效果；中央範圍／失聯幀數可調 `PitcherTargetSelector` 建構參數。未修改未啟用的 `_new.py`，也未重寫既有錄影分析資料；目前 UI「重新分析」會重用已載入骨架，不會重新推論既有 JSON。

**【同學 PR #1 處理中（2026-10-11）】**
- PR 作者 ChocoLa-1484（naiyanyang@gmail.com）。他的 fork 沒有在歷史改寫後 Discard，而是在舊歷史上修改再合併新 main → PR 含 104 個 commit（102 個為舊歷史副本，含 Claude 標記與學長作者），直接合併會讓 Contributors 再出現 Claude、並帶回已刪除的 `Src/mmengine_main` 等 1586 個檔案。**不可直接按 GitHub 的 Merge**
- 處理方式：本機分支 `pr1-clean` = main + cherry-pick 他的 commit 3233eaf（作者保留為他），再加一個整理 commit（移除 `.vscode/settings.json`、`docs/bullpen.docx`，`.gitignore` 加 `.vscode/`）。`review-pr1` 為原始 PR 內容。兩者皆未推送
- 已驗證：他的測試 77 通過 2 略過（需他本機錄影）；主視窗含模型可正常建立；本 repo 先前的功能（曝光輸入框、179 FPS、校正快照、P1-006）合併後仍在
- 內容摘要：補上「右肩外旋」定義（P1-005 根因）；2D 讀回已存分析與重新分析／儲存（P1-003）；3D 分頁 PnP／8Points 棋盤外參與公制三角化、幀偏移預設 0、品質過濾；新校正工具 `calibrate.py`、十字架、螢光球、跨步量測與 `main_metric.py`；JSON 原子寫入；新增 5 份文件於 `docs/`
- 注意：3D 匯出拿掉 0.818 倍率（原本畫面沒乘、JSON 有乘，現已一致）；「回放比較」分頁 `video_widget_compare.py:860,871` 仍乘 0.818，待統一
- **PR #1 修正清單**（原 `MAIN_REPLAY_FIX.md`「修正內容」）：
  - 補回目前 `PoseEstimater` 遺漏的「右肩外旋」角度定義 `[10, 8, 8]`。2D 分析器使用右前臂相對手肘水平線的角度；原本缺少此項，MER 無法確認，BR 也無法開始偵測。此值是 2D 投影角度，不能當作解剖學上的真實三維肩外旋角。
  - 單人骨架資料不必先手動選人才能判斷腳踝穩定；多人時仍須選人。
  - FC／MER／BR 圖像場景由對應視窗持有，重畫時重用；缺少骨架疊圖時仍顯示原始關鍵幀影像。
  - 載入既有影片時讀回骨架與 `Keyframes`，不依賴是否存在 ROI 圖片。超出影片範圍的事件幀不顯示。
  - 播放／啟用分析不再重新載入並清除關鍵幀；第 0 幀會確實進入分析。
  - 一般雙影片分析及單影片掃描結束都會匯出。BR 靠近片尾、不足後七幀時，仍顯示已有畫面與軌跡。尚未確認的事件標為「候選」。
  - JSON 採暫存檔寫入後替換，NaN／Infinity 轉為 null，儲存失敗顯示提示並可重試。空的相機骨架不會清空已有檔案；部分重分析保留未重新分析的幀。
  - 離線重分析保留原有 ROI／OCR 與其他 metadata。全域 A／D／空白鍵僅作用於可見的 2D 頁，不攔截文字欄位輸入。
  - 修正縮放後回放圖像未重新適配大小，以及前一段影片的延遲結束回呼誤作用於新影片的問題。
- **實機測試（2026-10-11）**：使用者在 2D 回放載入 `20260505_1355_P03` 的 CS（單影片），按「重新分析」→ FC、MER（175.2°）、BR（手腕 26.4 m/s、出手距離 173 cm）**三個都偵測到**，確認 P1-005 已解決；載入時讀回既有分析也正常（P1-003）
- ⚠️ **「重新分析」會覆寫原始錄影資料夾的骨架檔**：上述測試把學長論文資料的 `CS_..._P03.json` 覆寫並新增 `CS_..._BRandRapsodo.json`；已從 `G:\...\Ms2026_Sports_ShihYiYing\Db\台鋼牛棚\` 還原並比對一致，測試結果另存本機 `local/pr1_test_20261011_P03/`。**待辦**：分析結果改為另存（或覆寫前自動備份），避免動到論文資料與台鋼正式資料
- **2D 影片選取待改善（使用者提出，給台鋼人員用要越簡單越好）**：交接文件第 110-111、245、248 段：選一支＝單影片（同一支放左右兩格）；選 CF+CS＝雙影片（左正面、右側面），分析數值都只用側面。建議先做「點 CF、CS 或該球資料夾都自動載入 CS 單影片」，避免只選 CF 的 P1-001；「錯開 2 幀」驗證後再考慮改自動雙影片
- **待辦**：(1) 使用者在 `pr1-clean` 實機操作 2D 回放（載入→分析→MER/BR 是否出現→切換影片後是否讀回）；(2) 通過後合併 `pr1-clean` 到 main 並推送，在 GitHub 關閉 PR #1 並說明；(3) 通知同學 Sync fork → Discard、本機 `git reset --hard origin/main`；(4) 他新增的 5 份文件之後考慮整併進 DEVELOPMENT.md（使用者偏好文件不要越加越多）
**當前任務**：
- 已修正（2026-10-09，P1-008）：校正取樣的 `numpy.AxisError`。`calib.py` 統一角點為 `(N, 1, 2)` 保存，比較時兩邊展為 `(N, 2)`，避免越界與二／三維混用造成的錯誤廣播；角點數改變時拒收並提示清空樣本。`calibrate.py` 重新掃描現在顯示偵測數、序號、零台與錯誤原因；新取像優先選連線相機，保留仍連線的角色選擇，勾選重用內參時保留離線序號。
- 驗證：`conda run -n Pitcher --no-capture-output python -m unittest discover -s Src/UI_Control/tests -v`，13 項通過；實際 SDK 與校正視窗的啟動／重掃均找到 SN25462481、SN25462483。未取實體棋盤格樣本，下一步由使用者重啟校正工具、確認正面／側面角色後實拍。進場前已有未提交的精靈、工作流程與文件變更，本輪保留，尚未合併提交。
- 筆電安裝包 `C:\Users\user\Downloads\Pitcher_筆電安裝包\` **已實測通過**（全新 conda 環境照「安裝順序.txt」安裝 → 版本與 Pitcher 環境逐一比對一致（僅刻意排除 mmcv-full）→ 實際載入 YOLO + ViTPose 模型與 PySpin 成功），測試環境已刪除。試裝過程修正 4 個問題：pip 用 cp950 讀 requirements（鎖定檔改純 ASCII）、原環境有刻意的依賴不一致（改 `--no-deps`）、mm 子專案 setup.py 需 torch（加 `--no-build-isolation`）、freeze 漏 setuptools（補 60.2.0）。另注意：未 `conda activate` 直接呼叫 python.exe 時，numpy 會載到 base 環境的 MKL 而當機，安裝與執行一律在已啟動的環境中進行
- 已完成：README 改寫（2026-10-07）。版本鎖定檔放進 repo 的 `environment\`（不用 `env\`：`.gitignore` 的 `ENV/` 在 Windows 不分大小寫會忽略它）。根目錄舊的 `requirements.txt`（numpy==1.23.5 等）已過時、README 不再引用，待決定是否刪除
- 已完成：UI_Control 資料檔整理（2026-10-07）。舊設備校正 → `Db\Calibration\old_rig_20260223\`（`side_camera_calib.npz` 改名 `front_camera_calib.npz`，內容其實是正面 50mm 內參 fx 7927.87）；輸出/截圖 → `Db\Archive\UI_Control_20261007\`；4 支舊工具改用 `calib_store.OLD_RIG_DIR` 並實測可讀。注意：舊的 `stereo_calib.json` 與 `stereo_calib.npz` 本來就是兩次不同校正（fx 1060.45 vs 1061.90），勿用 `extract_calib.py` 覆蓋 json
- `trt_cache\`（660MB，sm120 = RTX 50 系列的 TensorRT 引擎，僅 `utils/model_v1.py` 使用）：使用者要求**保留**，未來可能部署到 5090。評估時注意：TensorRT 引擎同時綁定 GPU 架構與 TensorRT/onnxruntime 版本，現行環境（torch 2.0.1+cu118、onnxruntime 1.8.0）不支援 sm120，換 5090 需整套環境升級，屆時快取很可能須重建
- 暫緩：3D 分頁讀取校正快照的實機驗證（使用者目前不使用 3D 分析；被 P1-007 擋住）
- 已完成（2026-10-08，c6e38f4，待使用者接相機實測）：2D 分頁加「曝光(us)」滑桿（100～5500），依正面/側面切換各自存回 `GH3_camera_config.yaml` / `_2.yaml`；原標「曝光」的滑桿其實是增益，已改名；修正切換相機時 int() 捨去造成設定檔數值越存越小。以模擬相機測過：切換 20 次設定不變、調側面只改側面檔。提醒使用者：兩台曝光不同會使曝光中點錯開（觸發同步的是曝光起點），建議曝光一致、亮度用增益補
- 注意：`pitch_ui.py` 有手動修改，與 `pitch_ui.ui` 重新產生的結果不同（754 vs 744 行），**不要用 pyuic 重新產生覆蓋**；改介面文字需兩檔同步改。使用者的 VS Code 會在 `.ui` 存檔時自動產生 `*_ui_ui.py`，屬多餘檔案可刪
- 待使用者決定（2026-10-08 提案，使用者暫緩先談協作）：(1) `GH3_camera_config.yaml`/`_2.yaml` 改名為 `GH3_front.yaml`/`GH3_side.yaml`（yaml 綁角色不綁序號；註解會被 yaml.dump 清掉，只能靠檔名）；(2) 開相機時印出「角色 SN ← yaml」；(3) `calib.py` 依所選相機的角色讀對應 yaml（目前固定讀正面）
- 已查明（2026-10-08）：yaml 中 `device_link_throughput_limit`、`exposure_auto`、`exposure_mode` **程式沒有讀**，改了無效。頻寬上限未設定到相機，可能與 P2-003（錄影僅 68 FPS）有關，調查時先看
- GitHub 協作（2026-10-08 定案，告一段落）：
  - repo **維持公開**；實驗室同學已 fork（公開 fork）；**無協作者**，別人只能 fork → PR，由使用者合併
  - 雲端硬碟已改為「限制」（只有擁有者），分享時逐一加 email
  - **git 歷史已改寫兩次並強制推送**（使用者親自執行 filter-branch 與 push；auto mode 擋下 AI 執行）：(1) 刪除 51 個 commit 的 `Co-Authored-By: Claude` 標記；(2) 2026-08-19 起 54 個 commit 作者改為 `ZhengMo <221846216+ZhengMo1220@users.noreply.github.com>`（兩個 "Restore ... from prior contributor" 與 2024～2025 的 47 個保留學長 chenboch）。**因此本文件中 2026-08-19 之後的 commit 編號（如 c6e38f4、2b1d1bc）都已失效**，以 commit 標題搜尋。本機備份分支：`backup-before-rewrite`、`backup-before-author`
  - 本機 git 身分已改為使用者（原為學長 chenbochen / a27879798@gmail.com）。**不得再加 Claude 共同作者標記**
  - 標籤 `v2026.10.07` 已隨改寫更新
  - 待同學在 fork 按 Sync fork → Discard commits；可選：main 分支保護禁止 force push（公開 repo 免費）
  - 已移除：`Fix_Env.bat`（會刪 libiomp5md.dll 弄壞 torch）、根目錄 `requirements.txt`、`Src/mmengine_main`、`Src/cython_bbox-0.1.3`、OCR debug 圖片；`start.bat` 改為自動尋找 Anaconda 與專案路徑
**實驗室演練設定**：正面 SN24380119（primary）、側面 SN24380117（secondary）

### 本輪已完成（皆已 commit 並 push）
1. 新增 `cv_utils/calib_store.py`：校正檔路徑與讀寫集中於此（`Db\Calibration\{camera_roles.json, intrinsic\, extrinsic\}`）
2. `calib.py`：輸出改到 `Db\Calibration\intrinsic\`；log 最新在上 + 時間戳；第 4 區改為「儲存角色」寫 `camera_roles.json`（原 `stereo_calib.json` 輸出移除，現行流程無人讀取）
3. `01`：輸出改到 `extrinsic\`；`02`：讀 `extrinsic\`、F 存 `fundamental.json`（含角色、內點數、門檻）、移除用寫死舊 F/K 覆蓋的段落，改用真實內參算 R、t（缺內參則略過）
4. `03_3d.py`：讀 `load_stereo_calibration()`，缺資料時印警告並退回寫死舊值
5. `cv_thread.py`：序號優先讀 `camera_roles.json`，舊 `camera_serials.json` 仍相容；example 檔移除
6. 資料搬移：`intrinsics_all.json`、`calib_SN24380119.npz` → `Db\Calibration\intrinsic\`；演練點位 → `extrinsic\`；舊設備點位備份 → `extrinsic\old_rig_backup_20261007\`；`Src\UI_Control\selected_points_*.json` 已從 git 移除（本機版已被 01 清空成 `{}`，原內容在 git 歷史）

7. **錄影校正快照（使用者選 (c)，分三個 commit）**：`calib_store.save_snapshot/load_snapshot`；`pitch_widget.saveCalibrationSnapshot()` 在手動與自動錄影建資料夾後寫 `calibration.json`（校正不齊或相機與角色不符時只印原因、不影響錄影）；`video_widget_2.applyCalibration()` 載入錄影時讀快照並同步更新兩個 `PoseAnalyzer.viewer3D` 的 K/F，無快照則用 `default_calibration`（原寫死值），舊錄影行為不變。已用假物件測試兩條路徑；**尚未實機錄影驗證**

### 其他結論
- **[已修正 2026-10-07] `calib.py` 重投影誤差算錯**：原寫法 `cv2.norm(L2)/N` 低估約 √N 倍，已改為 RMS，並加入自動品質判斷（RMS 門檻 0.5/1.0、單組異常剔除、3×3 覆蓋、最大傾斜 ≥20°、樣本 ≥15、重複樣本拒收）。以模擬資料驗證四種情境通過。既有結果：SN25462483 實際 RMS 3.93 px（不合格，需重做）；SN24380119 RMS 0.449 px（合格）
- **[已確認] SN24380119 為 8mm 鏡頭**（使用者 2026-10-07 確認）：fx 1411.8 × 5.86 µm ≈ 8.3 mm，內參合理。先前「兩台皆 6mm」的前提有誤；SN24380117 鏡頭尚未確認

### 其他已知事項
- `02` 內點 12/24：門檻 1.0 px 對手點過嚴（中位誤差 2.86 px；門檻 3/5/8 px 時內點 12/15/19），且未去畸變。RANSAC 無固定種子，每次 F 不同
- `findChessboardCornersSB`：使用者詢問過，結論現階段不改；正面長焦若常偵測失敗再換
- `FlirCameraSystem` 開啟時載入 Default user set（觸發關閉），`calib.py` 單台開啟不會卡同步

### 正式校正須知

**流程**：見 [CALIBRATION.md 第 2 節](CALIBRATION.md)（內參 → 指定角色 → 拍照 → 01 → 02 → 03 驗證）

**校正板規格差異（重要，來自論文 PPT slide 13）**

| 相機 | 棋盤格 | 每格邊長 | 張數 |
|---|---|---|---|
| 側面（8mm 廣角，近距離） | 10×7 | **10mm** | 25 |
| 正面（50mm 長焦，13m 遠） | 7×7 | **100mm** | 35 |

正面需要大 10 倍的校正板，因為 50mm 長焦架在 13 公尺外，小板子在畫面上佔比太小、角點間距不足，校正精度會嚴重劣化。**手邊的 8×11 / 10mm 板子適用側面，正面可能不夠**——現場判斷標準：板子需佔畫面 1/3 以上且能移到四個角落。

**已知限制**：外參拍照（「2D 相機」分頁）透過 `VideoCaptureThread`，因此必須接兩台 + GPIO 同步線。

**2026-10-08 正面（SN24380115，50 mm）內參失準的原因分析（2026-10-12）**

- 結果：fx = 12463（50 mm 理論值約 8532，學姊舊值 7928）、k1 = 1.01、k2 = 33.5（50 mm 應接近 0）；RMS 0.17 仍被判「良好」→ RMS 檢查不出這種錯誤。同學十字架 PnP 換成理論 fx 後，相機距離由 31.9 m 變 21.8 m，與實測約 22 m 吻合。
- **已排除：正方形棋盤（7×7）不是原因。** 正方形棋盤的風險是角點順序轉向或鏡像，但那會讓該張誤差達數十 px；實際每張最大只有 0.43 px。
- 主因（2026-10-13 模擬驗證）：板子**只朝同一個方向轉**、且傾斜小（28 張中 23 張 < 20°）。使用者推測當時為了讓兩台相機都看到棋盤而刻意朝固定方向擺；合成 50 mm 資料重現：只繞單一軸傾斜 3–16°、角點雜訊 0.5 px 時 fx 誤差 +6%～+79%，多方向傾斜則多在 ±3% 內（理論上稱為「平行旋轉軸」退化）。鎖住畸變對 fx 幾乎沒有影響，但能避免 k2 = 33.5 這類不合理的畸變係數。
- 重新校正時：**內參與外參分開拍**，內參只顧這台相機，板子上下、左右、斜向都要轉，至少一半傾斜 30～45° 以上；長焦鏡頭填入焦距（≥ 25 mm 自動鎖畸變，fx 與焦距推算值差 15% 以上會警告）；用捲尺量的實際距離驗算。校正請用 `calibrate.py`（會保存原始照片），舊的 `calib.py` 不存照片。

### 外參校正流程待優化（2026-10-07 演練時使用者提出）

- [x] 輸出位置改到 `Db\Calibration\`（2026-10-07 完成）
- [ ] 01 每次執行從空白開始並整個覆寫 JSON；只想重點側面也會清空正面 → 改為載入既有點位、可指定只處理單一視角或單張
- [ ] 01 正面/側面分兩個視窗點，順序容易對錯 → 改為左右並排同時標註
- [ ] 校正桿是白色球，可自動偵測球心，人只負責確認順序
- [x] 02 結果存檔、移除寫死值（2026-10-07 完成）
- [x] `video_widget_2.py` 改為讀錄影資料夾的校正快照（2026-10-07 完成，同 P2-001）
- [ ] 02 內點門檻與去畸變
- [ ] 拍照、標註、計算整合為單一校正工具

### 外參校正改為自動找對應點（評估中）

手動點校正桿對應點費工且誤差大（中位 2.86 px），正在評估自動化方法（例如大棋盤格同時入鏡）。有確定的做法再更新此處。
- 學姊論文第 274-275 段的原方法：20 對同步照片、兩根校正桿、每對手點 8 點（共 160 點）、先去畸變、正規化 8 點法 + RANSAC 2000 次；內點門檻沒寫數值。**校正桿球距在論文、簡報、交接文件中都沒有記載**，需實際量測（`03_3d.py` 寫死的「第 1、4 點 340 mm」來源不明）
- 學姊論文第 225 段：兩台側面 8mm、正面（本壘板後）50mm。**[已確認 2026-10-30] 正面鏡頭一直是 50 mm**（使用者確認；舊說法「75 mm」來自設備交接清單，已作廢，見 DEVELOPMENT.md）。10/08 SN24380115 fx=12463、10/29 正面 fx 9454～12229 都不是鏡頭不同，而是棋盤在約 20 m 外、長焦透視太弱，fx 與距離分不開（各種 fx 的 RMS 只差 0.02～0.09 px）。正面內參建議用規格值 fx = 50 / 0.00586 ≈ 8532、主點置中、不估畸變，再以已知距離驗證
> 給接手的 AI：使用者的個人研究細節放在本機 `local/RESEARCH_NOTES.md`（不進 git），**研究內容不要寫進這份檔案或推上 GitHub**。

### 程式輸出統一放到 Db（2026-10-07 使用者提出，暫不處理）

- [ ] 盤點所有會寫檔的程式（3D 輸出、匯出、平板擷取、舊工具等），規劃放到 `Db\` 底下分類存放，避免散落在 `Src\UI_Control`

驗證基準：2026-10-07 演練資料 `Db\Record\Calibrate_Picture\`（4 組：01、02、04、05）及 `Db\Calibration\extrinsic\selected_points_cf/cs.json`。

---

**先前任務**：修復 2D 分頁問題
**狀態**：[P1-002] 已修復；[P1-003]、[P1-004]、[P1-005] 待處理

**已完成**：
- [P1-002] 單影片模式崩潰 — **已修復**（commit `6fb5aad`）。在 `detect_skeleton.py` 補上 `person_df_by_frame` 屬性（四處純新增），使用者實測通過
- 新舊架構差異分析完成（見 [P2-002]）
- **硬體資源量測完成** — 見 [HARDWARE_EVALUATION.md](HARDWARE_EVALUATION.md)。結論：顯存非瓶頸（8 路僅 2.9 GB），GPU 算力才是（單路 44 FPS，5 路共卡每路剩 8.8 FPS），但系統架構本為即時擷取/離線分析分離，不需即時分析多路
- 文件體系重整、README 補上 SDK 安裝流程

**下一步**（依使用者實測回報，2D 分頁還有三個新問題）：
1. [P1-003] 2D 分頁沒有讀取已分析 JSON 的功能，每次都重跑推論 → 仿 `video_widget_2.py` 的 `loadProcessedData()` 實作
2. [P1-004] 影片樹選取狀態被強制清除，重複點選會載入錯誤影片 → 三個候選解法待討論
3. [P1-005] MER/BR 關鍵幀常偵測不到（卡在 140° 門檻）→ 需先輸出實際角度值釐清原因，**勿直接調門檻**
4. [P1-001] 單影片模式選 CF 會用正面影片跑側面分析（仍未處理）

**注意事項**：
- 修改程式碼前必須先向使用者說明計畫並取得同意
- 2D 分頁單影片模式已可用，但選 CF 仍有 [P1-001] 的資料正確性問題，建議暫時只選 CS（側面）

---

## 第一部分：協作規範（AI 必讀）

### 專案背景

棒球投球動作分析系統。源自碩士論文《基於2D-to-3D Diffusion-Transformer網路之棒球投球骨架動作切分及動作分析》（施邑穎，成大人工智慧科技碩士學位學程）。程式碼由學長姐交接，**透過 USB 複製、非 git clone**，交接時有大量未提交的開發進度，存在多處未完成的重構痕跡。

目前維護者：ZhengMo，倉庫：`github.com/ZhengMo1220/Pitch-Skeleton-User-Interface`

### 工作原則

1. **先查證，不要猜測。** 這個程式碼庫有大量命名與實作不一致之處（見下方問題追蹤），任何關於「某段程式碼做什麼」的陳述都必須以實際讀過的程式碼為依據，並在回答中指出檔案與行號。如果推論有不確定性，明講。
2. **改動程式碼前先說明計畫並取得同意。** 使用者明確要求不要亂做。
3. **每次改動都要 commit**，commit message 用英文、說明「為什麼」而非只說「改了什麼」。
4. **發現新問題就登記到下方「問題追蹤」**，附日期、症狀、成因、影響範圍，不要只留在對話裡。
5. **修 bug 前先確認根因**，不要只讓錯誤訊息消失。這個專案已知有「兩套互相矛盾的相機參數」「新舊兩版 PoseEstimater」這類結構性問題，表面修補會累積更多技術債。
6. **重構時參考 code smell 原則**，但以「不破壞現有可運作功能」為最高優先，大範圍重構須先與使用者討論。
7. **每完成一個階段性步驟，立即更新本文件最上方的「當前工作交接狀態」區塊。** 不要等到任務全部完成、也不要等到對話快結束才寫——隨時可能因為用量耗盡、當機或使用者離開而中斷，文件必須永遠保持在「下一位接手者看得懂」的狀態。使用者也可隨時說「記錄交接狀態」要求立即更新。
   - 觸發時機：完成一次分析、做完一個決策、改完一個檔案、發現新問題
   - 必寫內容：當前任務、已完成什麼、下一步具體動作、待決策事項
8. **每次開始工作前，先檢查是否有新的 PR。** 同學只能 fork → PR，不會主動通知。
   - 檢查方式（使用者筆電沒有 `gh`）：`git fetch origin '+refs/pull/*/head:refs/remotes/origin/pr/*'`，再用 `git for-each-ref --sort=-committerdate refs/remotes/origin/pr --format='%(refname:short) %(committerdate:short) %(subject)'` 列出；編號大於上方交接區塊最後一筆「PR #N 合併」紀錄的就是新 PR。也要比對已合併 PR 的分支是否又有新 commit。
   - 有新 PR 時先告訴使用者，再依本文件處理：檢查 merge-base 與 commit 數、審查內容、逐檔測試，取得同意後才合併；合併紀錄寫進交接區塊。

### 環境

- conda 環境名稱：`Pitcher`（Python 3.8.20）
- 執行方式：**必須** `cd Src\UI_Control` 後再 `python main.py`（程式用相對路徑找設定檔，從專案根目錄執行會 `FileNotFoundError`）
- 環境建置的已知陷阱見 [DEVELOPMENT.md](DEVELOPMENT.md)

### GUI 分頁對應（重要，常被搞混）

| 分頁 | 程式檔 | 狀態 |
|---|---|---|
| 2D 相機 | `camera_widget.py` | 交接文件明載「入口未啟用」，是備用實作，非主線 |
| **2D** | **`pitch_widget.py`** | **主線**。即時雙相機擷取、投球錄影、回放與投球階段分析 |
| 3D | `video_widget_2.py` | 3D 骨架重建與回放 |
| 回放比較 | `video_widget_compare.py` | 多結果比對 |

---

## 第二部分：問題追蹤

狀態標記：`OPEN` 未處理 / `IN PROGRESS` 處理中 / `FIXED` 已修復 / `WONTFIX` 決定不處理

### [P1-001] 單影片模式會用錯視角做分析，且無任何警告

- **登記日期**：2026-09-21
- **狀態**：`FIXED`（2026-10-11）：在影片清單只點一個項目（CF、CS 或該球資料夾）時，自動改用該球的側面 CS 影片做單影片分析（`pitch_widget._find_side_video`，排除 `_Sk26`）；按住 Ctrl 同時選 CF+CS 仍為雙影片模式；只有 CF 沒有 CS 時在終端機提示。待使用者實機確認
- **優先序**：最高（會產出錯誤數據卻不報錯，比 crash 更危險）
- **症狀**：在 2D 分頁單獨選取一支 `CF_*.mp4`（正面）影片時，系統仍會執行側面專用的生物力學分析，產出的肩髖分離角、肩外旋角、跨步距離等數值在物理上無意義，但介面不會有任何提示。
- **成因**：`pitch_widget.py:1571-1573` 的分析路徑固定只跑 `pose_estimater_2`（程式碼原註解：「只對主視角（側面）進行分析」），讀的是 `frame_2`。而 `pitch_widget.py:1968-1971` 在單影片模式下執行 `video_paths = [video_paths[0], video_paths[0]]`，把選中的影片同時指派給 `video_path1` 與 `video_path2`——若選的是 CF，`frame_2` 就變成正面畫面，分析照跑不誤。
- **影響**：所有單影片模式 + 選 CF 的分析結果不可信。
- **可能解法（待討論）**：(a) 單影片模式下檢查檔名前綴，非 `CS_` 時跳出警告或拒絕分析；(b) 單影片模式強制只接受側面影片；(c) 允許使用者明確指定「這支是哪個視角」。

### [P1-002] 單影片模式分析結束時崩潰：`person_df_by_frame` 屬性不存在

- **登記日期**：2026-08-19（2026-09-17、2026-09-20 重複遇到）
- **狀態**：`FIXED`（2026-09-22，commit `6fb5aad`）
- **實際修法**：在 `detect_skeleton.py` 補上 `person_df_by_frame`，四處純新增（`__init__:42`、`mergePersonData:161`、`setProcessedData:498`、`reset:518`），未修改任何既有邏輯。已由使用者實測驗證。
- **未做的部分**：新版實作中，此字典同時用於讓 `getPersonDf` 變成 O(1) 查找（取代全表掃描）。本次只恢復正確性、未套用該效能優化，因為修改查詢路徑會影響即時模式與雙影片模式，風險不對等，應併入架構遷移一併處理。
- **優先序**：高
- **症狀**：2D 分頁單影片模式勾選「檢視骨架影片」，完整掃描跑完後跳出錯誤對話框「單影片分析失敗：'PoseEstimater' object has no attribute 'person_df_by_frame'」。
- **成因**：`pitch_widget.py:2203` 呼叫 `_mirror_single_video_analysis()`，該函式在 `pitch_widget.py:2144-2147` 存取 `self.pose_estimater_2.person_df_by_frame`。但 `pitch_widget.py` import 的是**舊版** `skeleton/detect_skeleton.py` 的 `PoseEstimater`，該類別沒有此屬性；有此屬性的是**新版** `skeleton/detect_skeleton_new.py`。屬於未完成的重構——呼叫端已改用新版 API，import 卻仍指向舊版。
- **影響**：單影片模式完全無法完成分析。雙影片模式不受影響（不走此路徑）。
- **可能解法（待討論）**：(a) 比對新舊版 `PoseEstimater` 差異，將 import 切換到新版並驗證相容性；(b) 將缺少的屬性/邏輯補回舊版；(c) 完成重構、移除舊版。需先做差異分析再決定。

### [P1-003] 2D 分頁沒有讀取已分析 JSON 的功能，每次載入都重跑推論

- **登記日期**：2026-09-22
- **狀態**：`FIXED`（2026-10-11，同學 PR #1：`pitch_widget._load_saved_analysis`、`save_current_analysis`、`restart_video_analysis`；待使用者實機確認）
- **優先序**：高（嚴重影響操作效率）
- **症狀**：在「回放」模式下載入影片時，即使該影片先前已分析過、資料夾內已有骨架 JSON，系統仍會從頭跑一次完整推論，等待時間長。
- **成因**：`pitch_widget.py` 完全沒有使用 `JsonLoader`——全檔搜尋顯示 `is_processed` 只在第 400 行被設為 `False`，之後從未被讀取；也沒有任何 `loadProcessedData()` 之類的方法。相對地，3D 分頁（`video_widget_2.py`）有兩條載入路徑：`loadVideo()`（重跑推論）與 `loadProcessedData()`（用 `JsonLoader` 讀既有結果）。**2D 分頁只實作了前者**。
- **判斷**：這不是壞掉，是功能未實作。`cv_utils/cv_control.py:346` 的 `JsonLoader` 已經存在可用。
- **可能解法**：仿照 `video_widget_2.py` 的做法，在 `play_video_from_item()` 中檢查對應 JSON 是否存在，有則走 `setProcessedData()` 路徑（該方法已存在於 `PoseEstimater`，且 2026-09-22 的修復已讓它一併重建 `person_df_by_frame`）。

### [P1-004] 影片樹選取狀態被強制清除，導致重複點選時載入錯誤影片

- **登記日期**：2026-09-22
- **狀態**：`OPEN`
- **優先序**：高
- **症狀**：點選另一支影片後，載入的仍是前一支影片。樹狀圖上可觀察到多個項目同時呈現反白狀態。
- **成因**：`pitch_widget.py:502` 將事件綁定在 `itemSelectionChanged`（選取狀態一變就觸發），而 `play_video_from_item()` 的結尾（約 1998-2000 行）又執行：
  ```python
  for item in self.tree.selectedItems():
      item.setSelected(False)
  ```
  形成遞迴觸發：點選 → 載入 → 清除選取 → 選取再次改變 → 再次觸發（此時 `selectedItems()` 為空，於 1920-1921 行提早返回）。清除後樹狀圖沒有任何「目前選中」項目，下次點選時選取狀態容易不一致；再配合 1936-1944 行「若沒選到影片節點就自動抓資料夾底下所有影片」的分支，可能抓到殘留項目。
- **可能解法（待討論）**：(a) 移除結尾的清除選取邏輯；(b) 清除時用 `blockSignals()` 避免遞迴觸發；(c) 改綁 `itemClicked` 或 `itemDoubleClicked`，語意上更符合「使用者主動選片」的操作意圖。

### [P1-005] MER（肩最大外旋）與 BR（球離手）關鍵幀經常偵測不到

- **登記日期**：2026-09-22
- **狀態**：`FIXED`（2026-10-11，同學 PR #1；待使用者實機確認）。**真正的根本原因不是 140° 門檻**：2D 分析（`pitch_widget.py`、`utils/analyze.py`、`utils/vis_image.py`）讀取「右肩外旋」角度，但實際使用的 `skeleton/detect_skeleton.py` 沒有定義它（只有未使用的 `detect_skeleton_new.py` 有 `'右肩外旋': [10, 8, 8]`，P2-002 未完成遷移的遺留）→ 角度永遠算不出、MER 無法確認、BR 也不會開始偵測。PR 補上定義。此角度是 2D 投影的「右前臂相對手肘水平線」，不是解剖學真實肩外旋
- **優先序**：中
- **症狀**：多支影片分析後，FC（前導腳著地）正常顯示且數值合理（跨步距離 127～129 cm），但「肩最大外旋」與「球離手」兩格始終空白。
- **成因**：`_track_max_shoulder_rotation()` 中，MER 需同時滿足兩個條件才會確認並顯示：
  ```python
  elif self.max_shoulder_angle_value > 140 and (峰值 - 當前值) > 3.0:
  ```
  即 **最大外旋角必須超過 140 度**，且已從峰值回落超過 3 度。若未達門檻則永不觸發。BR 的偵測通常依賴 MER 先確認，故一併失效。
- **待釐清**：需輸出實際追蹤到的角度值，判斷是 (a) 投球動作真的未達 140°、(b) 側面視角關節點估測精度不足、(c) 門檻設定過嚴。**在釐清前不應直接調整門檻值**，那會掩蓋真正的原因。

### [P1-006] 3D 分頁載入影片時崩潰：找不到 `CS_..._BRandRapsodo.json`

- **登記日期**：2026-10-07（使用者實機錄影後開 3D 分頁時發現）
- **狀態**：`FIXED`（2026-10-07，commit 2b1d1bc；以實際錄影資料夾測過檔案搜尋，待使用者在 GUI 確認）
- **優先序**：高（3D 分頁無法開啟新錄影，也擋住校正快照的實機驗證）
- **症狀**：`FileNotFoundError: ...\CS_20261007_1811_<選手資料夾>_P01_BRandRapsodo.json`，接著 `reset()` 中 `self.viewer3d.reset()` 報 `'NoneType' object has no attribute 'reset'`。
- **成因**：2D 分頁（`pitch_widget.py`）把球離手資料存成 **`CF_`**`..._BRandRapsodo.json`，3D 分頁（`video_widget_2.py:495`）卻用 `video_name_2`（**`CS_`**）組檔名，且 `display_roi_from_json` 沒有檔案存在檢查。第一次崩潰使 `viewer3d` 停在 `None`，之後的 `reset()` 再崩潰。`Db\Record` 內所有既有的 BRandRapsodo 檔皆為 `CF_` 開頭。非本輪校正修改造成（該行來自 234609e 前人程式碼）。`video_widget_compare.py:650,651,696` 有相同寫法。
- **建議修正**：先找 `CF_`、再找 `CS_`（與 `pitch_widget.py:2073` 一致），都沒有就略過 ROI 顯示；`reset()` 對 `viewer3d is None` 防呆。

### [P1-007] 3D 分頁載入影片時崩潰：Rapsodo 球速資料為空

- **登記日期**：2026-10-07（P1-006 修正後，使用者驗證校正快照時發現）
- **狀態**：`OPEN`（暫緩：使用者表示目前尚不使用 3D 分析）
- **優先序**：中（3D 分頁目前無法載入任何錄影，但 3D 分析暫未使用）
- **症狀**：`AttributeError: 'NoneType' object has no attribute 'get'`（`video_widget_2.py:638`）
- **成因**：`BRandRapsodo.json` 的 `metrics` 在所有錄影中皆為 `null`（球速轉速靠 Rapsodo 平板 OCR 取得，而 OCR 初始化一直失敗，見 P3-002）。`data.get("metrics", {})` 在鍵存在但值為 null 時回傳 None；即使有 dict，`'N/A'` 也無法套用 `:.1f` 格式
- **建議修正**：`metrics = data.get("metrics") or {}`，球速/轉速缺值時顯示 N/A（約 3 行）
- **2026-12-09**：P3-002 修好後，新錄影只要讀到數字就有 `metrics`。但舊錄影、沒讀到數字的球仍是 null，這裡仍需修正
- **附帶**：欄位為 `velocity_mph`，畫面標示卻是 `kph`，單位不一致，有資料後會差 1.6 倍
- **連帶待驗證**：錄影校正快照的「3D 分頁讀取」端尚未實機驗證（崩潰發生在 `applyCalibration` 之前）。錄影端已驗證：5 球皆有 `calibration.json`

### [P1-009] 2026-05-05 錄影的 3D 使用了相機移動前的 F

- **登記日期**：2026-10-12
- **狀態**：已修正（2026-10-12，使用者同意）：本機 `Db\Record\NCKU_Bullpen\20260505\UnNamed01～03` 共 30 個錄影資料夾已寫入 `calibration.json`；程式預設值與學姊雲端原始資料未改。
- **症狀**：`video_widget_2.py` 內建的預設 F（標註 `#0505`）與 5/5 錄影的相機擺位不符；沒有 `calibration.json` 的舊錄影在 3D 分頁都使用這組 F。
- **查證**（校正照片 `N:\Bullpen_Data\TSG\Pitcher\TSGBullpen_Calibrate_Picture\`，20 對、每對 6 個手點）：
  - 照片分兩次拍：01–10 約 11:27、11–20 約 13:21。兩次之間 cs 相機背景位移約 290 px、cf 約 5–10 px（SIFT 背景單應比對），是兩種擺位。
  - 程式 F 依程式慣例（`E = K_Rᵀ F K_L`，L＝側面）換算後，在 01–10 手點上對極誤差中位數 1.6 px（吻合），在 11–20 上 54.7 px（不吻合）。
  - 5/5 的 UnNamed01～03 錄影（13:45–14:09）背景與 11–20 吻合（1–3 px），與 01–10 差約 300 px → 錄影是在相機移動後拍的，卻用了移動前的 F。
  - `fundamental matrix.txt`（內點 22/120）是兩次擺位的照片混在一起算的，也不能用。
- **修正方式**：用 11–20 的手點重算 F（樣本內 1.27 px、留一對交叉驗證 1.71 px），以 `calibration.json` 校正快照寫入 5/5 錄影資料夾（只動本機 `Db\Record` 工作複本，不改學姊雲端原始資料、不改程式預設值）。
- **修正後檢查**（7 筆有兩視角骨架的錄影）：2D 骨架點對 F 的對極誤差中位數 55.8 px → 14.6 px；3D 骨架內部形狀與關節角度變化很小（手肘、膝蓋角度差中位數 0.65°、90% 2.2°），影響主要在骨架整體方位。兩視角影格錯開 0 格時誤差最小，同步正常。
- **校正照片位置**：使用者已於 2026-10-12 從 Ncku 移到 `N:\Bullpen_Data\TSG\Pitcher\TSGBullpen_Calibrate_Picture\`。
- **附帶發現**：比對 F 時必須注意方向慣例（cf→cs 或 cs→cf），轉置錯誤會讓正確的 F 看起來差幾十 px。

### [P1-008] 校正取樣角點維度越界，重新掃描相機缺少結果提示

- **登記日期**：2026-10-09
- **狀態**：已修正；13 項回歸測試通過，實際重掃找到兩台相機，待現場棋盤格取樣驗證。
- **症狀**：`calibrate.py` 按空白鍵取樣，經 `Collector.capture_sample()` 進入 `calib.py` 第 328 行，出現 `numpy.AxisError: axis 2 is out of bounds for array of dimension 2`。使用者另回報重新掃描不能用。
- **成因**：重複樣本判斷固定用 `axis=2`，未統一角點的 `(N, 2)`／`(N, 1, 2)` 形狀；兩種形狀混用還會廣播成所有點兩兩比較，漏掉重複樣本。精靈掃描無成功／零台提示，並把舊校正序號與線上序號合併且保留舊選擇；本機 SDK 連續兩次掃描均成功，尚無 SDK 失效證據。
- **影響範圍**：單台 `calib.py` 與整合 `calibrate.py` 的棋盤格取樣；整合工具設定頁的相機重掃與角色預選。
- **修正**：統一角點形狀後逐點算位移，角點數不符時拒收；重掃顯示本次結果，連線序號優先，保留可用角色及離線匯入用途。測試見 `Src/UI_Control/tests/test_calibration_capture.py`。

### [P1-012] 投球事件判定（PR #4 的 pitch_events.py）在多數錄影找不到 FC／MER／BR

- **登記日期**：2026-10-20
- **狀態**：已查證，待決定由誰調整（演算法作者為同學 ChocoLa-1484，PR #4 只用 P02～P04 回歸）。
- **統計**（讀既有 CS 骨架 JSON、fps 取自影片；77 球）：

| 資料 | 全部找到 | 找不到抬腿 | 找不到 FC | 找不到 MER | 找不到 BR |
|---|---|---|---|---|---|
| 5/5 台鋼（30 球） | 24 | 0 | 5 | 0 | 1 |
| 3/27 台鋼（33 球） | 6 | 6 | 18 | 3 | 0 |
| 10/08 成大（14 球） | 5 | 8 | 1 | 0 | 0 |

- 失敗球的骨架檔都只有一人、無重複幀，排除資料格式問題。
- **FC 失敗例（5/5 P01）**：FC 要求前腳踝連續 3 幀晃動 < 腿長 4%（約 13 px），且只在第一個抬臂幀之前找；此投手前腳在側面畫面滑動到第 77 幀，抬臂也從第 77 幀開始，搜尋範圍在腳踩穩前就結束。MER、BR 必須先有 FC，所以三個都顯示「未找到」。
- 「找不到抬腿」：要求膝蓋抬到接近髖部高度（髖 y − 膝 y > −0.2 × 腿長），快投或抬腿較低的投法不符合。
- 錄影 fps 記錄為 64～78（P2-003），判定的時間門檻依 fps 換算。
- 逐球結果：本機 `local/extrinsic/out/events_survey.csv`；統計程式 `local/extrinsic/events_survey.py`。

### [P1-014] 2D 分頁切換影片時畫面消失、卡住白屏或閃退

- **登記日期**：2026-12-10（使用者回報「影片切換會造成畫面不見及直接卡頓白屏」）
- **狀態**：`FIXED`（2026-12-10，待使用者實機確認）
- **重現**：真的骨架模型＋擷取卡，在 2D 回放每 6 秒切換一球（`P07`、`P08`、`P09` 的複本）。
- **成因**（四個，互相疊加）：
  1. **Rapsodo OCR 卡死**：每次讀取用 6 條執行緒同時讀各欄位，多條同時進入 EasyOCR（同一個 GPU 模型的 LSTM 與 GPU 複製）時會互相等待、永不返回，兩條執行緒各吃滿一顆 CPU。同一張畫面連讀約 6～14 次就出現。OCR 原本在主程式內執行，UI 執行緒跟著停住，視窗變白，Windows 判定「沒有回應」。
  2. **OCR 與 UI 搶 Python GIL**：沒卡死時，6 條 OCR 執行緒也讓切換一球時的 UI 停頓由約 4 秒拉長到 4～11 秒。
  3. **還原已存分析是 O(n²)**：`_load_saved_analysis` 對每一幀呼叫 `is_left_ankle_landed`，每次都把之前所有幀逐列建 pandas Series。一球 180 幀約 4 秒，影片越長越久，不接擷取卡也會停頓。
  4. **播放中切換影片**：播放計時器沒停，載入中呼叫 `playBtnClicked` 跳出「影片讀取中」對話框，對話框的事件迴圈裡又執行新影片的設定，測試中 access violation 閃退。快速連點時，舊的讀檔執行緒還沒讀完就被丟掉（「QThread: Destroyed while thread is still running」，程式結束）。
- **修正**：
  1. `base_ocr_reader._OneAtATimeReader`：EasyOCR 一次只辨識一個欄位（每次數十毫秒），Tesseract 仍並行。同一畫面連讀 60 次都讀對、每次 1.9～2.5 秒，未再卡住。
  2. OCR 移到另一個行程（`Src/rapsodo/ocr_process.py`，`python -m Src.rapsodo.ocr_process`，經 stdin／stdout 傳 pickle）。擷取執行緒交出畫面後繼續送裁切圖；讀取中又有新畫面時只留最新一張。
  3. `is_left_ankle_landed` 只取最後 5 個有腳踝的幀，與原寫法逐一比對 12,646 次結果相同；還原一球約 4.1 秒降到 0.7 秒。
  4. 切換前先停止播放；播放計時器遇到載入中只停止、不跳對話框；`VideoLoader` 換影片時保留未讀完的舊執行緒到它結束，並忽略它的結果。
- **驗證**：同一重現情境讓 OCR 不停地讀（擷取卡已拔除，以假裝置送先前擷取的 Rapsodo 畫面），90 秒內 15 次切換都準時、沒有閃退，UI 最長停頓 1.34 秒。
- **測試**：`test_ocr_process.py`、`test_video_loader.py`，`test_rapsodo_source.py`、`test_pitch_replay.py` 新增項目。

### [P1-013] 沒有 `Db\Record` 時主程式開啟即崩潰

- **登記日期**：2026-11-15（合併 PR #7 時由 `test_pitch_hand_ui` 發現）
- **狀態**：`FIXED`（2026-11-15，使用者同意）：`load_video_list` 開頭資料夾不存在就留空列表並 return，不主動建立資料夾（錄影時才建立）。回歸測試 `test_pitch_replay.test_video_list_tolerates_missing_record_folder`；`test_pitch_hand_ui` 在沒有 Db 的電腦也通過。
- **症狀**：`Main()` 建立 2D 分頁時 `FileNotFoundError: ...\Db\Record`。
- **成因**：`pitch_widget.load_video_list()` 直接 `os.listdir(root_folder)`，沒有先確認資料夾存在；main 在 PR #7 之前就是如此（建構子、錄影後與重新整理共三處呼叫）。
- **影響**：照 README 全新安裝、還沒錄過影的電腦，第一次開主程式就當掉；實驗室主機已有 `Db\Record`，所以沒出現過。
- **建議修法**：`load_video_list` 開頭資料夾不存在就清空列表後 return（或建立資料夾）。

### [P1-011] 骨架目標逐幀切換至旁人

- **登記日期**：2026-10-13
- **狀態**：`FIXED`（選人邏輯及回歸測試完成；待現場確認）
- **症狀／成因**：`detect_skeleton.py` 逐幀挑最大框、依偵測排序編號；手動選 ID 1 實際只保留當幀第一個候選，不能鎖定同一個人。空框仍送入 MMPose 全圖推論。
- **影響範圍**：使用主線 `PoseEstimater` 的即時與離線新骨架推論；已存 JSON 不受影響。
- **修正**：`pitcher_target.py` 起始只接受框中心 x=25–75%、y=15–85% 的人物，距畫面中心最近者優先；框面積至少全圖 0.5%、高度至少 10%。鎖定後以位移、IoU、面積變化配對，不再依排列編號或每幀最大框選人，允許跨步離開起始區。漏偵測輸出空結果，連續 15 幀後解除鎖定、下一幀再由中央取得目標；不推論舊框。只輸出一人，邏輯 ID 固定 1。
- **限制**：空間配對不是外觀辨識；兩人高度重疊仍可能混淆，低信心關節與動作模糊也需另行評估。

### [P1-010] SB 旗標誤傳到 corners 參數，造成大量棋盤格漏偵測

- **登記日期**：2026-10-13
- **狀態**：`FIXED`（16 項回歸測試通過，正式偵測流程 CF／CS 各 87/87 成功）
- **成因／影響**：`cv_utils/chessboard_metric.py` 的 `findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)` 在目前 Python binding 中第三參數是輸出 corners，而非 flags，正規化未按預期啟用；影響 `calibrate_chessboard.py` 的照片篩選。`calib.py` 使用傳統角點偵測，不走此呼叫。
- **驗證**：同一批 CF／CS 各 87 張，在暫存診斷腳本中改成明確 `flags=` 後，SB 成功數由 80／8 提升到 87／85；剩餘兩張加 EXHAUSTIVE 均成功。未更新原 detections.json、intrinsics.json。

### [P2-003] 自動錄影實際只有約 66～69 FPS，不是 179 FPS

- **登記日期**：2026-10-07
- **狀態**：`OPEN`（待調查）
- **優先序**：中（影響時間解析度：球離手、速度計算）
- **症狀**：相機回報 179 FPS，但 `[AutoRecord] Actual recorded FPS` 為 66～69，存檔影片 FPS 同為 66～69。
- **已確認非新問題**：2026-05-05、08-17、09-10 的既有錄影也都是 66～69 FPS（2025-08 為 60）。先前文件中「自動錄影保持 179 FPS」的說法有誤。
- **成因已查明（2026-10-08）**：
  1. `cv_thread.py` 擷取迴圈 `count % 3 == 0` 才 emit `frame_ready`，而自動錄影 `cv_control.buffer_frame` 就是接這個訊號 → 錄影只拿到 1/3 幀，實際約 59.7 FPS。`cv_control.py` 註解「自動錄影不受採樣影響，每幀都存」與事實不符
  2. `stop_auto_recording` 寫死預錄 30 幀，實際 `pre_frames` 為 45 幀 → FPS 高估成 66～69。**已修正**（commit「Fix auto-recording FPS: subtract the real pre-roll count」），模擬驗證 60.0
- **影響**：既有錄影標示 66～69 FPS、實際約 60 → 時間被壓縮約 12%。2D 速度（`analyze.py` 用影片 FPS）與 3D 速度（`analyze_3d.py` 寫死 dt=0.014 即 69 FPS）都高估約 10～15%
- **待辦**：(a) 接相機跑量測腳本（scratchpad `measure_fps.py`：只取像／取像+轉色／取像+轉色+複製，各 10 秒），確認同步下實際上限；(b) 錄影改為每幀都存、顯示仍 1/3，建議存原始 Bayer（2 MB/幀）寫檔時再轉色。本機 127 GB RAM 足夠（一球約 3.5 秒：彩色約 7.8 GB、Bayer 約 2.6 GB），筆電需另評估；(c) `analyze_3d.py` 的 dt 改讀影片 FPS
- `cv_control_compare.py` 有同樣的寫死 30 幀，但沒有任何程式 import 它，未修改
- **進度（2026-10-08）**：
  - 實測相機上限（scratchpad `measure_fps.py`）：只取像 179.5、取像+轉色 179.4、取像+轉色+複製彩色 172.0 FPS → 存原始 Bayer 可錄滿
  - **已完成全幀率錄影**（commit「Add optional full-rate (179 FPS) auto recording」）：2D 分頁「相機設定」新增「錄影幀率」選單（預設 60）；179 模式由擷取執行緒保留每一幀原始 Bayer（預錄 135 幀），寫檔時轉彩色；停止條件改為顯示幀數（兩模式皆約 2.25 秒）。真相機測試：60 模式 180 幀；179 模式 541 幀 @ 179.3 FPS，顏色一致。使用者在主程式實錄 `Db\Record\<場地代碼>\20261008\<選手資料夾>\20261008_2249_P01`（Db 改版後已不在本機）：530 幀 @ 179，寫檔約 15 秒
  - 60 模式算出 62.2 FPS（理論 59.7），推測為 Qt 訊號佇列延遲造成計時誤差，影響小，未處理
  - **未完成**：(1) `analyze_3d.py` dt 寫死 0.014 改讀影片 FPS —— **使用者決定暫緩**（目前不用 3D）。影響：速度顯示變正確，但 `video_widget_2._detect_foot_contact` 的「腳踝速度 ≤ 3.0 m/s」門檻是在偏高 19% 的速度下調的，改 dt 時要一併驗證門檻；179 FPS 影片在改之前速度只有實際約 4 成；(2) 播放時「正面/側面錯開 2 幀」（`pitch_widget.py` 雙影片模式 `frame_offset=2`、`video_widget_2.py` `setFrameOffset(-2)`）是否正確**尚未查明**：錄影是成對寫入、硬體同步，理論上應為 0。20261008_2249_P01 只有緩慢手部動作，互相關在 ±8 幀內無明顯峰值，無法判定；需重錄瞬間事件（拍手、球落地、敲桌）再分析。**不要直接把 2 乘以 3**
    - 2026-10-08 再測：`20261008_2258_P02`（60 FPS）手碰滑鼠，兩台**同在第 26 幀**接觸 → 幀差約 0（±1），支持「錯開 2 幀是錯的」。`20261008_2303_P01`（179 FPS）無瞬間事件，無法判定
    - 179 FPS 影片每約 3 幀有明暗起伏，推測為室內燈光 120 Hz 閃爍（179−120≈59 Hz），會干擾以影格差為基礎的自動分析
    - 牛棚資料（原始檔在 `N:\Bullpen_Data\Ncku\Baseball_pitcher_data\NckuBullpen_20261008_pitcher_videos\`，60 FPS，CF 為正面、CS 為投手後方）`Db\Record\NCKU_Bullpen\20261008\UnNamed02\20261008_1050_P02`：兩台**同在第 121 幀手臂伸直**、122 幀正面可見球離手 → 幀差約 0。與實驗室結果一致
    - **交接文件《交接程式操作文件_Ui_20260828》第 154 段只寫「雙影片預設 offset 為 2；單影片 offset 為 0」，沒有說明原因**；程式註解為「補償相機延遲」；git 歷史無紀錄（隨 2026-08-19 補存前人程式一起進來）
    - **推論的根本原因（未驗證）**：`FlirCameraSystem.get_grayscale_image` 在第一次取像時才 `BeginAcquisition`，`DualFlirSystem.get_grayscale_images` 先取正面再取側面 → 正面（自由拍攝、送觸發）先開始，側面（等觸發）較晚就緒，錯過的觸發讓正面暫存區多出 K 張，之後永久錯位 K 張，且 **K 每次開相機可能不同**。另外取像失敗時只重啟該台相機的擷取（line ~105），也可能中途改變錯位
    - **驗證方法**：scratchpad `startup_offset.py`（照主程式方式開相機 5 次，讀前 6 對 FrameID 比對）。2026-10-08 使用者已無接相機，待下次在實驗室執行
    - 若推論成立，正解是**先讓側面開始擷取、再讓正面開始**，而不是調 offset 數值
    - **影響範圍**：2D 生物力學數值只用側面影片，不受影響；靜態校正不受影響；**只影響 3D 配對**。使用者目前不用 3D → 暫不處理
- 「錄影幀率」選單重開程式會回到 60，使用者表示暫不需要記住設定
- **【更正 2026-10-09】60 FPS 是學姊刻意的設計**：論文（`Ms2026_Sports_ShihYiYing/Doc/Thesis/..._ThesisMs_20260824_V1B3_En_施邑穎.docx`）第 118 段「相機 180 fps，後續姿態估計以 30 fps 進行，先重新取樣以降低計算成本」；口試簡報（`TSG_Bullpen/..._20260707_V5B3_施邑穎_Oral_J.pptx`）第 5 頁：觸發後錄 180 frames (60fps)、FIFO 預錄 60 frames。原設計預錄 60 張（程式現為 45）。以下「本意是全幀率」的推論**是錯的**，保留供參考：
- （已推翻）`cv_control.py` 原註解「自动录影（不受采样影响，每帧都存）」→ 曾推論前人本意是全幀率；交接文件第 85 段寫「前 60 幀緩衝」但程式為 45、FPS 計算寫 30，三處不一致；第 269 段「錄影時無法顯示骨架，以降低錄影處理負載」→ 前人有考慮處理負載。未找到「模型只能吃 60 FPS」之類說明
- **179 FPS 改為預設前必須先驗證**（使用者要求：先尊重原設計，測試證明較好才換）：用真實投球的 179 FPS 影片測 (1) 一球分析時間；(2) 前腳著地／最大外旋／球離手是否都偵測得到、位置合理（分析程式有以「幀數」為單位、在 60 FPS 下調的門檻）；(3) 與同一球 60 FPS 比較能否抓到 60 漏掉的瞬間。任一項不行就維持預設 60
- 2D 分頁「更新速率」選單（`pitch_ui.comboBox`）是前人留下的介面，**沒有任何程式讀取它**，目前無作用

### [P3-002] 平板擷取 OCR 初始化失敗

- **登記日期**：2026-10-07
- **狀態**：`FIXED`（2026-12-09，待平板橫放的實機 OCR 驗證）
- **修正（2026-12-09）**：
  - OCR V2 的 `config.py` 加上 `from __future__ import annotations`，可在 Python 3.8 載入。
  - 補裝 easyocr、pytesseract、pygrabber 0.1 等套件，並加入鎖定清單；install.bat 用 winget 安裝 Tesseract。
  - EasyOCR 在 torch 之後載入的 OpenMP 衝突以 `KMP_DUPLICATE_LIB_OK` 解決。
  - 來源改為擷取卡（可選、會記住），程式一開就讀取。裁切與 OCR 依偵測到的平板畫面對位。
  - 詳見 DEVELOPMENT.md〈Rapsodo 擷取卡〉。
- **優先序**：低（不影響錄影與分析）
- **症狀**：每次錄完都印 `[TabletCapture] error: OCR init failed: 'type' object is not subscriptable`。
- **推測成因**：此訊息通常是 Python 3.9+ 型別寫法（如 `list[str]`）在 Python 3.8 執行所致，待查是 `capture_tablet_images.py` 還是其相依套件。
- **功能說明（2026-10-11 查證）**：錄完一球、影片載入回放時（`pitch_widget.checkVideoLoad` → `startTabletCapture(enable_ocr=True)`），從鏡頭（`tablet_source="0"`，例如 DroidCam）擷取 Rapsodo 平板畫面，裁出固定 ROI 做 OCR，結果顯示在 2D 分頁 Rapsodo 區並寫入 `*_BRandRapsodo.json`（學姊論文第 253 段）。
- **影響**：因 OCR 一直失敗，所有錄影的 `metrics`（球速、轉速、旋轉方向）**從來沒有讀到**，Rapsodo 整合功能實際上沒有運作，也連帶造成 P1-007
- 平板擷取資料夾（2026-10-30 由 `Db\Record\TabletCapture\` 改為 `Db\Rapsodo\`）永遠是空的：建立資料夾的程式還在，但存裁切圖的 `_save_crop` 呼叫已被註解（`capture_tablet_images.py:342`），可忽略或刪除
- **優先序待使用者決定**：取決於牛棚是否需要 Rapsodo 數據

### [P2-002] 未完成的架構遷移：新舊兩套推論後端並存

- **登記日期**：2026-09-22（分析 P1-002 時發現）
- **狀態**：`OPEN`
- **優先序**：中（現行舊架構可運作，新架構是效能優化性質）

學長姐曾進行一次**完整的推論後端更換**，四個組件中三個已完成、一個缺件，整體未啟用：

| 角色 | 現行（使用中） | 新版（已寫好但未啟用） |
|---|---|---|
| Model | `utils/model.py` | `utils/model_v1.py` |
| PoseEstimater | `skeleton/detect_skeleton.py`（505 行） | `skeleton/detect_skeleton_new.py`（1040 行） |
| 人物偵測 | mmdet `inference_detector` | ultralytics YOLO `.track()` |
| 姿態推論 | mmpose `inference_topdown`（PyTorch） | ONNX Runtime + TensorRT |
| 模型檔 | `Db/pretrain/vitpose_Sk26.pth` | `Db/pretrain/ViTPose_26kpts_fixed.onnx` ← **缺件** |

**注意命名陷阱**：這裡的 `model_v1.py` 是**新**版、`model.py` 是**舊**版，與 `UI_Control_v1`（舊版）的命名邏輯相反。

**新版對 Model 的額外要求**（現行 `model.py` 不滿足）：`run_pose()`、`pose_input_shape`、`detector.track()`。這些只有 `model_v1.py` 有。

**證據顯示新版曾實際運作過**：`Src/UI_Control/trt_cache/` 內有兩個約 330MB 的 TensorRT engine 檔（`*_sm120.engine`），是編譯後的推論引擎快取，代表 ONNX 模型確實被載入執行過。

**關於缺件**：`ViTPose_26kpts_fixed.onnx` 是姿態估測模型（26 關節點，對應 HALPE-26）。它應是由 `vitpose_Sk26.pth`（1.18GB，仍在）**轉檔**產生，而非另外訓練——專案內有 `Src/legacy/experiments/pth2onnx.py` 這支轉檔工具。因此若要啟用新架構，是「重新轉檔」而非「重新訓練」，成本可控。

**待評估**：是否要完成這次遷移。效益是推論速度（ONNX+TensorRT 通常顯著快於 PyTorch），成本是需重新轉檔、驗證分析結果一致性、並確認 ultralytics 追蹤行為與現行 mmdet 是否等價。

### [P2-001] 系統存在兩套互相矛盾的相機校正參數

- **登記日期**：2026-09-20
- **狀態**：`FIXED`（2026-10-07，待實機驗證）：3D 分頁改讀每筆錄影的 `calibration.json` 快照；無快照的舊錄影仍用寫死值
- **優先序**：中（影響 3D 重建精度，但 2D 分析不受影響）
- **症狀**：`stereo_calib.json` 與 `video_widget_2.py` 寫死的參數數值差異極大（正面內參 fx：1060.45 vs 7927.87，約 7.5 倍）。
- **成因**：`video_widget_2.py:193-233` 將 `K_F`、`K_S`、`F` 直接寫死在建構子中，且保留 5 組被註解的歷史版本 `F` 矩陣（僅 `#0505` 那組生效）。3D 分頁實際使用的是寫死的這套，不是 JSON 檔。
- **附帶發現**：產生 `stereo_calib.json` 內參的原始校正程式碼**已確認不存在**——搜尋過 git 全歷史（含已刪除的 `UI_Control_v1`）與 Google Drive 交接資料夾，均無任何 `stereoCalibrate` / `calibrateCamera` 呼叫。
- **可能解法**：與下方「內參重新校正」待辦一併處理，校正完成後改為統一從單一設定檔讀取。

### [P3-001] 正面攝影機畫面全黑

- **登記日期**：2026-09-10
- **狀態**：`OPEN`
- **優先序**：低（疑為硬體/場地因素，非程式問題）
- **症狀**：即時模式下正面攝影機（camera1, SN 25462483）畫面全黑。
- **推測成因**：50mm 長焦鏡頭視角窄，室內測試環境距離不足導致對焦/取景範圍不符。待實際場地測試確認。

### 已解決紀錄

| 編號 | 日期 | 問題 | 解法 |
|---|---|---|---|
| — | 2026-08-19 | 環境建置多項失敗（SSL 憑證、DLL、opencv 版本） | 見 [DEVELOPMENT.md](DEVELOPMENT.md) |
| — | 2026-09-10 | `main.py` 相機分頁呼叫參數不匹配 | 移除多餘的 `self.model` 參數 |
| — | 2026-09-10 | 雙相機無法同步擷取 | 確認需接 GPIO 同步線，接上後正常 |
| — | 2026-09-10 | `UI_Control_v1` 造成混淆 | 確認為實驗性沙盒且無引用，已移除 |

---

## 第三部分：待辦清單

### 進行中：2D 分頁問題修復（目前焦點）

- [ ] 修復 [P1-001] 單影片模式視角錯誤
- [ ] 修復 [P1-002] `person_df_by_frame` 崩潰
- [ ] 比對 `detect_skeleton.py` 與 `detect_skeleton_new.py` 差異，決定重構方向

### 程式碼健檢

- [ ] 檢查 `video_widget_2.py`、`video_widget_compare.py` 是否有類似的未完成重構痕跡
- [ ] 確認「人體骨架」「人物框」等 UI 選項是否真的有對應功能
- [ ] `protobuf` 版本衝突確認（`onnx` 要求 `>=3.20.2`，實裝 `3.20.1`），用到 `pth2onnx.py` 前需驗證

### 相機與校正

- [ ] 重新規劃並實作內參校正流程。2026-09-17 台鋼場勘確認新架構為 **8 台相機、4 種焦距**（8mm×4、6mm×2、35mm×1、25mm×1 備案），與舊的 3 台架構（50mm 正面 + 8mm 側面）完全不同。內參與鏡頭綁定，舊校正資料不適用，需重做並建立可追溯的流程。
- [ ] 木框 PnP、雙棒八球（PR #5）用實體相機與實物拍攝驗證，並以已知距離和其他外參方法比較
- [ ] 解決 [P2-001] 參數來源統一問題
- [ ] 評估第二支側面相機整合（現有程式僅支援 `SN1`/`SN2` 兩台）

### GB10（MSI EdgeXpert / ARM64）— 已降級為次要任務

**2026-09-21 定位變更**：GB10 只作為「監看 5 支攝影機畫面」之用，**不跑骨架分析**。分析主力維持 Windows + RTX 4090（未來可能換 5090）。因此原本規劃的「整套 GUI 系統移植到 ARM64」不再需要，相關測試計畫文件已由使用者移出專案。

- [x] 確認 FLIR 有 ARM64 Linux 版 Spinnaker SDK — 廠商已提供 `spinnaker-4.4.0.246-noble-arm64-pkg.tar.gz`
- [ ] （暫停）其餘 GB10 相關驗證，待實際需要監看功能時再啟動

### 顯卡升級至 RTX 50 系列（2026-10-11 使用者提出，之後再處理）

分析主機未來可能換 5090。**現行環境（Python 3.8 + PyTorch 2.0.1 + CUDA 11.8）無法在 50 系列執行**（Blackwell 需 CUDA 12.8 + PyTorch ≥ 2.7，未實機驗證）。40 系列以前的卡沿用現行環境即可。

- [ ] 升級牽動整套環境：PyTorch 2.7 不支援 Python 3.8 → 改 3.10；mmcv 無對應預編譯版本需自行編譯；PySpin 需換新版 Spinnaker 的 cp310 wheel
- [ ] 另開分支在新卡上重建環境並更新 `environment/` 鎖定檔；升級後須比對骨架、關鍵幀結果與舊環境一致

### 台鋼場地架設（未來，非當前工作）

場勘圖：`docs/TSG_Bullpen_Carmera_Positionpicture.jpg`

- [ ] **相機介面選型待決策**：場勘規劃線長 8～32 公尺（編號 1-3 至收線箱 1：30m/25m/22m；編號 4-8 至收線箱 2：32m/24m/19m/21m/8m），遠超過 USB3 被動線材約 3 公尺的極限。若改用 GigE 網路型相機，`camera_objects/single_camera/flir_camera_system.py` 需調整（GigE 的初始化參數、頻寬設定與同步機制皆與 USB3 不同，GPIO 實體線同步可能改為 PTP 網路時間同步）。若沿用 USB3 則需驗證主動式延長線或光纖延長方案在 179fps 下的穩定性。

---

## 附錄：硬體規格速查

**舊架構（論文，3 台）**
- 相機：FLIR Grasshopper3 GS3-U3-23S6C，1920×1084，179fps，BayerRG8
- 鏡頭：側面 KOWA LM8HC 8mm F/1.8 ×2；正面 KOWA LM50HC 50mm F/1.4 ×1
- 同步：GPIO 硬體觸發（camera1 Primary 輸出 `ExposureActive`，camera2 Secondary 由 `Line3` 接收）
- 序號：`SN1=25462483`（正面 camera1）、`SN2=25462481`（側面 camera2），寫死於 `cv_utils/cv_thread.py:68-69`

**新架構（2026-09-17 台鋼場勘，8 台）**
- 投手區：左右各 1 台 6mm、正上方 1 台 8mm、正後方 1 台 8mm、正前方 1 台 25mm（備案 35mm）
- 打擊區：左右各 1 台 8mm、正前方 1 台 35mm

**畫面左右對應**（`pitch_widget.py` → `FrameView` / `FrameView_2`）
- 左 = `FrameView` = `frame` = camera1 = **正面**
- 右 = `FrameView_2` = `frame_2` = camera2 = **側面** ← 分析只用這一路
