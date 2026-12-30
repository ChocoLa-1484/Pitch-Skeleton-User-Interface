# 相機校正與量測

給開發者看的校正說明：主流程、分步工具，以及各種校正方法與量測工具。首次到場請先看第 9 節〈第一次到場：實際校正操作單〉，包含程式入口、道具、照片數、左右投設定與場地座標步驟。

**2026-10-28 預設規格**：棋盤格為 **8 × 7 內角點、每格 100 × 100 mm**（完整棋盤為 9 × 8 格）。**2026-12-08 起**校正精靈 `calibrate.py` 預設改為 **8 × 5 內角點（9 × 6 格）、每格 80 mm**；**2026-12-09 起** `calib.py` 也預設 8 × 5、80 mm；棋盤格 PnP／8Points 仍是 8 × 7、100 mm，用不同棋盤時請在畫面上改。下方 2026-10-08 歷史照片仍是 7 × 7，重算舊照片需明確傳 `--pattern 7 7`。木框改用本次重測座標，並新增非直角形狀校正及指定世界參考組；見第 4 節。

**2026-12-25 更正**：木框側面的方向原本寫反（Z 應為負、側面 ID 1 也是逆時針 90° 安裝），算出的側面相機會跑到錯的一邊、差 6 m；已改正。木框視窗現在可以直接匯入手動錄影、一組靜止姿態也能算，算完會檢查是否符合現場（第 4 節）；3D 分頁會自動挑相機位置相符的校正（第 10 節）。

> 2026-10-11 由以下文件整併而成；2026-10-20 將舊十字架章節更新為木框與手動座標流程：`DEVELOPMENT.md`「相機校正流程」一節、README 的校正細節、`CHESSBOARD_STRIDE.md`、`CROSS_CALIBRATION.md`、`FLUORESCENT_BALL_EXTRACTION.md`、`MAIN_METRIC.md`（第 3～6 節原作者：ChocoLa-1484）。

## 目錄

1. 整合校正工具 `calibrate.py`（校正桿 + F 矩陣）
2. 分步工具與 `Db\Calibration` 檔案結構
3. 棋盤格內參、PnP 與 8-point 真實距離量測
4. 木框 PnP 外參與手動座標標註
5. 獨立螢光粉球提取
6. `main_metric.py` 公制量測入口
7. 雙棒八球 8-point 拍照與外參 UI
8. RoMa 外參校正（不需校正道具，研究測試中）
9. 第一次到場：實際校正操作單
10. 校正是否符合現場、3D 分頁怎麼選校正檔

**程式位置（2026-10-14 整理）**：校正相關程式都在 `Src/calibration/`，可從任何資料夾執行。

| 位置 | 內容 |
|---|---|
| `Src/calibration/calibrate.py` | 整合校正精靈（內參 → 外參；「外參方法」可選校正桿、木框或先不做） |
| `Src/calibration/calib.py` | 單台內參視窗：即時拍攝（自動擷取）或讀照片資料夾，存到 `Intrinsic_<日期>/Right_CF|Right_CS|Left_CF|Left_CS`（精靈內部也用它） |
| `Src/calibration/calib_store.py`、`calibration_workflow.py` | 共用：校正檔讀寫與發布、校正桿 F 計算 |
| `Src/calibration/chessboard_cross/` | 同學（ChocoLa-1484）的公制方法：棋盤格內外參、螢光球提取（十字架計算 2026-10-21 由原作者移除，資料夾名稱沿用） |
| `Src/calibration/calibrate_wood_frame.py`、`wood_frame.py`、`wood_frame_aruco.py` | 同學的木框 PnP 外參：視窗、計算、標記角點（第 4 節） |
| `Src/calibration/frame_recording.py` | 從手動錄影（`CF_*.mp4`＋`CS_*.mp4`）找出木框停住的時段，每段平均成一組照片 |
| `Src/calibration/environment_check.py` | 外參是否符合現場：相機距離、夾角、高度，投手的腳、身高與左右肢段（第 10 節） |
| `Src/calibration/camera_position.py` | 相機在校正後有沒有移動：比對兩張畫面的固定背景，只有轉動時可修正（第 10 節） |
| `Src/calibration/calibrate_wood_frame_geometry.py`、`wood_frame_geometry.py` | 單台已校正相機、多張同時可見兩面的照片，估計木框實際夾角與兩面相對位置 |
| `Src/calibration/calibrate_two_rods.py`、`two_rod_calibration.py` | 同學的雙棒八球 8-point 外參：視窗與計算（第 7 節） |
| `Src/calibration/calibrate_manual_coordinates.py`、`manual_coordinates.py` | 同學的手動原點／XYZ／尺度標註：視窗與資料格式（第 4 節） |
| `Src/calibration/calibration_import.py` | 木框與雙棒共用的背景照片匯入 |
| `Src/calibration/calibration_center.py` | **校正中心**（`start_calibrate.bat` 開啟）：所有內參、外參方法集中在一個視窗點選執行 |
| `Src/calibration/roma/` | RoMa 外參（第 8 節）：`roma_extrinsic.py`，校正中心的 RoMa 項目會用 Roma 環境呼叫它 |
| `Src/tools/measure_stride_pnp.py`、`measure_stride_8point.py` | 跨步量測（使用棋盤格 `stereo.json`） |
| `Src/legacy/calibration/` | 學姊的 `03_3d.py`：校正桿 3D 驗證（01、02 已整合進 `calibrate.py`，2026-10-20 刪除） |

舊設備工具（`calib_extrin.py`、`calib_from_folder.py`、`extract_calib.py`、`calibrated_3d_viewer.py`、`view_3d_animation.py`）主程式沒用到，已刪除，需要時可從 git 歷史找回。

## 1. 整合校正工具 `calibrate.py`（校正桿 + F 矩陣）

建議使用新的整合入口（在專案根目錄執行）：

```powershell
conda activate Pitcher
python .\Src\calibration\calibrate.py
```

先在「外參方法」選內參之後要做什麼（也可用 `--extrinsic wand|wood_frame|none` 指定）：

| 外參方法 | 內參之後 |
|---|---|
| 校正桿（預設） | 同一視窗：雙機拍校正桿 → 左右標註 →「計算並儲存校正」，得到 F 矩陣（沒有實際尺寸） |
| 木框 | 發布內參後自動開木框視窗並帶入兩台序號與內參，得到有實際尺寸的外參（第 4 節） |
| 先不做 | 只更新兩台內參與正面／側面角色，外參之後再用 RoMa、棋盤格或木框 |

按「開始校正」後依畫面進行。棋盤格每台至少擷取 15 組，校正桿至少 4 組，左右每張依相同球心順序標註 6 點。校正桿算完會列出由外參推算的兩台相機夾角與距離（以第 1、4 球 340 mm 換算），夾角不在 40°–140° 時會先詢問才發布，多半是左右球號順序不同。

已校正內參且鏡頭、焦距及影像尺寸／裁切未變時，可勾選「沿用這兩台已有內參」。外參照片也可匯入包含 `cf`、`cs` 的資料夾，兩邊檔名必須相同。完整通過後才更新目前校正檔；每次的原始照片、點位、內參樣本、誤差報告與被取代檔案的備份保存在 `Db\Calibration\sessions\<日期_時分秒>_wand_SN<正面>_SN<側面>\`（只做內參時方法為 `intrinsic`），供之後與棋盤格外參方法比較。這版先實作校正桿方法。

設定頁左邊是相機（序號選單先列出偵測到的相機，「偵測相機」可重新掃描），右邊是棋盤格規格與外參門檻，下方會顯示內角點對應的實體格數。視窗有「校正流程」與「相機參數」兩個分頁；「相機參數」與主程式「相機設定」分頁左半部相同，左右是正面／側面即時畫面，下方調整曝光、增益與白平衡，改了立即生效並存檔，數值最多到小數點後一位且不超出相機範圍。視窗大小會依螢幕調整，筆電顯示比例 125%／150% 時也不會超出畫面。

**木框 PnP 外參**：執行 `python Src/calibration/calibrate.py --wood-frame`（只開木框視窗，內參沿用已有的）。**手動原點／XYZ 軸／尺度**：執行 `python Src/calibration/calibrate.py --manual-coordinates`，選擇正面及側面圖片後標註並匯出 JSON。兩種視窗的操作與限制見第 4 節。**雙棒八球 8-point**：執行 `python Src/calibration/calibrate.py --two-rods`，見第 7 節。三種方法也都可以從校正中心（`start_calibrate.bat`）開啟。

**只提取螢光粉球**：執行 `python Src/calibration/chessboard_cross/extract_fluorescent_balls.py`，不需要內參或 PnP。可用 `--input` 指定單張或資料夾，輸出遮罩、彩色前景、候選球心 JSON 與預覽圖；詳見 本文件第 5 節〈獨立螢光粉球提取〉。

新入口以程式位置解析路徑，可從任意工作目錄啟動。舊有分步工具仍可使用：

```
python Src/calibration/calib.py                        # 1. 每台相機內參（角色由校正精靈或主程式「場地與左右投相機」指定）
python Src/UI_Control/main.py                         # 2.「2D 相機」分頁拍校正桿照片
python Src/calibration/calibrate.py                   # 3–4. 標註球心、計算 F（原 01、02，已整合）
python Src/legacy/calibration/03_3d.py                 # 5.（選用）舊尺度驗證
```

詳細步驟與注意事項見本文件第 2 節。

## 2. 分步工具與 `Db\Calibration` 檔案結構

所有校正結果都存在 `Db\Calibration\`（不進 git），程式會自動讀取，不必再手動把數字貼進程式碼。

**整合入口（2026-10-09）**：專案根目錄執行 `python Src/calibration/calibrate.py`。以校正精靈整合下面的 1–5 步，不載入骨架模型；內參重用 `calib.CalibWindow` 的取樣、角點與品質評估，計算放到背景執行，結果先暫存於本次 session。兩台內參及外參都成功後，才一起寫入現用校正檔。

- 全新內參每台至少 15 組；評為「不合格」（RMS 超過 1 px，或算出的焦距和填的鏡頭差太多）的內參不會採用，因為它會等比例放大之後所有 3D 距離。覆蓋區域、傾斜角度等建議列在紀錄。保留原始棋盤格照片與 NPZ 角點，方便重算。
- 外參照片至少 4 組、每張 6 點，正面與側面必須同名；拍照與標註都在同一視窗。左右 1–6 必須對應同一實體球心。滾輪縮放、Ctrl＋拖曳平移、右鍵撤銷。最後一張不必再切換即可保存。
- `Src/calibration/calibration_workflow.py` 提供驗證、RANSAC、內點重估、誤差與發布處理。F 方向維持 `x_front^T F x_side = 0`，固定隨機種子；至少 12 內點且比例 ≥ 50% 才接受。門檻預設 3 px、可調，**誤差採左右兩側點到對極線距離的較大值**，與舊 `02` 的單側 1 px 門檻不同，比較報告時須使用一致門檻與資料。
- 目前 3D 消費端使用原始像素；本工具也維持 `raw_pixels` 的 F，未單獨對外參點去畸變，以免座標系不一致。若日後改成去畸變的棋盤格外參，須同步修改重建端。擬合誤差不能代替獨立尺寸／3D 精度驗證；這版未自動完成舊步驟 6 的 340 mm 尺度驗證。
- `sessions/<日期_時分秒>_wand_SN<正面>_SN<側面>/` 包含 `session.json`（角色、內參快照、棋盤格規格、狀態）、`cf/`、`cs/`、`selected_points_cf.json`、`selected_points_cs.json`、`intrinsic/`、`report.json`；`cf/`、`cs/`、`intrinsic/` 有寫入照片時才建立。點位逐次保存為草稿，中途取消不改現用值。草稿保留供檢查，尚未提供重開精靈後的自動續作。
- 發布前備份被取代的檔案到 session 的 `previous_calibration/`，逐檔以暫存檔取代；遇一般寫入例外會回復本次已取代檔案。這不是跨檔案的斷電交易，請勿同時開多個校正工具寫入。既有錄影快照不受影響。
- 雙機取像沿用現有 `DualFlirSystem` 的 GPIO 設定，取像／釋放在同一工作執行緒；仍需現場驗證同步線與曝光。影像依兩台相機的時間戳配對（2026-12-26 起，見 [DEVELOPMENT.md](DEVELOPMENT.md)〈兩台相機的時間差〉）。

回歸測試（使用合成幾何、模擬相機，不會修改現用校正資料）：

```powershell
conda activate Pitcher
python -m unittest discover -s Src/UI_Control/tests -v
```

以下為原本仍保留的分步工具流程：

**`calib.py` 內參視窗（2026-11-11 改版，2026-12-09 調整）**：相機畫面在左，選項在右欄，依序為 1 校正方法（即時拍攝／讀取照片資料夾）、2 相機、3 儲存至（右投／左投、CF 正面／CS 側面）、4 棋盤格規格、5 鏡頭焦距（選填）、6 擷取與校正。

- 樣式與主程式一致（青綠色調、字最小 12 號）。畫面下方的位置／角度／距離卡片固定高度，筆電上不會被壓扁；下方「樣本」標題右邊的「輔助線」顯示三等分線與中心十字。
- 另有「相機設定」分頁（排在第一個，但視窗開啟時停在「內參校正」），與主程式「相機設定」左半部相同：按「連接相機」（連線中變青綠色、改為「中斷連接」）連接右上角所選手別（右投／左投，預設是校正中心或主程式的手別，與「儲存至」同步）的正面 CF、側面 CS，可調曝光、增益、白平衡；「連接相機」與「輔助線」在右上角，和「正面 CF」「側面 CS」標題同一行，錯誤或鎖定訊息只在有內容時出現在畫面下方。切換分頁時會先關閉離開那一頁的相機（「內參校正」的相機也會中斷，已拍樣本保留；重新連接同一台相機時接著拍，但對焦或焦距（電控鏡頭讀得到時）和拍樣本時不同就作廢重拍，手動鏡頭轉環無法偵測，轉過請自己按「清空樣本」，換別台相機才清空）；停在這頁時空白鍵不會擷取。由校正精靈 `calibrate.py` 開的內參視窗沒有這個分頁（精靈自己有「相機參數」）。
- 角點一律用 `findChessboardCornersSB`（全解析度；找不到時改窮舉模式，再改半解析度並以 `cornerSubPix` 細修）。
- 即時拍攝：「擷取與校正」可切換「自動擷取」與「手動擷取」。自動：按「開始自動擷取」後每隔設定秒數（預設 3 秒）擷取一次；板子在預覽中拿穩、且與每一組已拍樣本平均位移超過 25 px 才收下，偵測在背景執行緒進行。手動：按「擷取一組」或空白鍵擷取一組（自動模式下空白鍵也能手動補拍）；切到手動會停止自動擷取。照片存到 `Db/Calibration/Intrinsics/Intrinsic_<日期>/Right_CF|Right_CS|Left_CF|Left_CS/<序號>_<日期>_<隨機碼>/<組數>_<時間>.png`，每次開始拍攝（連接相機或清空樣本後）都建立新的資料夾，同一天可以拍很多次；清空樣本時可選擇一併刪除本次照片與資料夾。
- 預覽下方顯示九宮格位置、角度（正對、上下、左右、斜向傾斜 ≥ 20°）與距離（近、遠，僅建議）各有幾組，並列出還缺哪些。角度用棋盤格的仿射壓縮估計，不需要內參。
- 讀取照片資料夾：每次選一台相機的資料夾，不會遞迴混入其他相機照片。選本程式拍的 `<序號>_<日期>_<隨機碼>` 資料夾時，序號、左右投、CF／CS 與日期自動帶入（序號欄可留空；填了但與資料夾名稱不同時以填入的為準並提示）；其他資料夾要先填序號，結果存到當天日期。無角點、尺寸不符、壞檔與重複照片會略過並記錄原因；取消或整批失敗會保留原樣本。
- 有樣本時，方法、儲存位置、棋盤格規格會鎖住，清空樣本後才能改。
- 鏡頭焦距不參與計算，只用來檢查 fx；≥ 25 mm 會自動勾選「鎖住畸變」，這一項會改變結果。沒填焦距時依算出的 fx 判斷，算出來是長焦就鎖住畸變再算一次。
- 至少 10 組才能按「執行校正」（建議 15 組以上）。結果只存在 `Intrinsic_<日期>/Intrinsics_all.json`，不再另存 npz。鍵為「序號＋位置」，例如 `24380115_Right_CF`：同一台相機可以同時當右投與左投的 CF，兩個位置各存一筆，互不覆蓋（換位置後重新對焦，內參就不同）；同一天同一位置重做才會覆蓋。每筆有 `serial_number`、`pitch_hand`、`view`、`capture_dir`、內參與品質，以及與 `source_images` 一一對應的 `per_image_rms`、`tilt_deg`。`source_images` 與 `capture_dir` 存成相對於該 `Intrinsic_<日期>` 資料夾、以 `/` 分隔的路徑（例如 `Left_CF/24380115_20261112_a1b2c3/001_101500_123.png`），整個 `Db` 搬到別台電腦仍對得上；照片在其他磁碟機時無法相對，才保留絕對路徑。程式讀取用 `calib_store.resolve_intrinsic_path(路徑, 日期資料夾)`，舊的絕對路徑也能讀。

`Db/Calibration/Intrinsics/` 底下沒有總表：讀內參時合併所有 `Intrinsic_<日期>/Intrinsics_all.json`，依位置挑選——同序號＋同左右投＋同 CF/CS 最優先，其次同序號＋同 CF/CS（校正精靈不記左右投，鍵為 `<序號>_CF`），最後才用同序號的任何一筆（舊資料）；同一層取日期最新、同一天取 `calibrated_at` 最晚。左右投設定（`pitch_camera_profiles.json`）依手別取，舊的 `camera_roles.json` 視為右投。舊格式只以序號為鍵的檔案，下次寫入同一天時會依條目裡的 `pitch_hand`／`view` 自動改成新鍵。
- 原本的「指定正面／側面」區塊已移除；角色由校正精靈或主程式「相機設定 → 場地與左右投相機」指定。整合精靈 `calibrate.py` 內部仍用這個視窗取樣，但照片存在精靈自己的工作階段資料夾。

| 步驟 | 執行 | 要接什麼 | 產出 |
|---|---|---|---|
| 1. 內參（每台各做一次） | `python Src/calibration/calib.py`，選相機 → 連接 → 選左右投、CF／CS → 自動擷取 15~20 組 → 執行校正 | 只要 USB，同步線可接可不接 | `Intrinsics\Intrinsic_<日期>\`（`Right_CF…\<序號>_<日期>_<隨機碼>\` 照片、`Intrinsics_all.json`） |
| 2. 指定正面/側面 | 校正精靈（`calibrate.py`），或主程式「相機設定 → 場地與左右投相機」 | — | `camera_roles.json`／`pitch_camera_profiles.json` |
| 3. 拍外參照片 | `python Src/UI_Control/main.py` →「2D 相機」分頁 →「拍照」 | 兩台 + GPIO 同步線 | `Db\Calibration\photos\<日期_時分>\cf\`、`cs\`（每次開相機一個資料夾） |
| 4–5. 標註對應點、算 F 矩陣 | `start_calibrate.bat`（`calibrate.py`）校正桿流程：左右各點 6 個球心 → RANSAC 求 F（原 `01`、`02` 已整合並刪除） | — | `extrinsic\selected_points_*.json`、`extrinsic\fundamental.json` |
| 6. 驗證 | `python Src/legacy/calibration/03_3d.py`（用第 1、4 點實距 340 mm 換算尺度，畫出 3D 點） | — | — |

**注意事項**
- 上方命令從專案根目錄執行；舊分步工具已移到 `Src/legacy/calibration/`。目錄對照見 [DEVELOPMENT.md〈程式目錄與攝影機設定〉](DEVELOPMENT.md)。
- 相機序號不再寫死：`cv_thread.py` 依序採用「呼叫端指定 → `camera_roles.json` → 舊版 `camera_serials.json` → 自動偵測 → 預設值」
- `01` 每次執行會從空白開始並覆蓋 JSON。若只是打開看看就關掉，會把結果清空（2026-10-07 演練時發生過）
- `02` 每次跑出的 F 會略有不同（RANSAC 隨機抽樣，未固定種子）
- **錄影時會把當下的校正值存進該筆錄影資料夾**（`calibration.json`），3D 分頁開啟錄影時用這份快照重建。所以重新校正不會影響舊錄影；沒有快照的舊錄影則沿用程式內建的舊設備參數。校正尚未完成（兩台內參 + F + 角色）就錄影的話，終端機會印出「未存校正快照」與原因

**2026-10-07 實驗室演練結果**（正面 SN24380119 為 8mm 鏡頭，僅為熟悉流程）：外參 4 組照片 × 6 點 = 24 點，內點 12/24。原因是內點門檻 1 px 對手點球心太嚴（實際中位誤差 2.86 px），加上沒有做去畸變。

## 3. 棋盤格內參、PnP 與 8-point 真實距離量測

獨立離線流程，依賴現有環境的 OpenCV、NumPy、SciPy，不需要相機 SDK、Qt 或骨架推論模型，不改動木框校正與 `fundamental.json`。

### 2026-10-08 歷史資料設定

- 照片：`Db/Record/Calibrate_Picture_Chessboard/{cf,cs}`，各 142 張。
- 棋盤：**7×7 內角點，每格 100×100 mm**。首尾內角點有 6 個間隔，即 600 mm。
- 影片：`Db/Record/NCKU_Bullpen/20261008/UnNamed01/20261008_1130_P05`（`CF_20261008_1130_UnNamed01_P05.mp4`、`CS_…`），依 CF/CS 前綴尋找。
- 兩影片均為 1920×1084、181 幀、67 fps。
- 使用者確認的量：**最初站立時的後腳腳跟，到前腳落地時同一隻原支撐後腳的腳跟**。本片預設右腳，HALPE-26 索引 25，左腳索引 24。
- 60–70 cm 僅在量測後比較，從未用於內參、外參或尺度擬合。

### 三個程式

在專案根目錄執行：

```powershell
conda activate Pitcher

# 1. 只算內參、畸變與角點檢測
python Src/calibration/chessboard_cross/calibrate_chessboard.py --pattern 7 7

# 2. 只算外參：讀取上一步內參，分別輸出 PnP 與 8-point
python Src/calibration/chessboard_cross/calibrate_chessboard_extrinsic.py --method both

# 3. 量測：讀取已存的外參，不再重算校正
python Src/tools/measure_stride_pnp.py
python Src/tools/measure_stride_8point.py
```

亦可用 `conda run --no-capture-output -n Pitcher python ...`。本機直接呼叫環境內 `python.exe` 而未啟用 Conda，可能在 OpenCV PnP 遇到 DLL 延遲載入錯誤；上述兩種方式已驗證。

內參入口只寫 `intrinsics.json`、`detections.json` 與角點預覽。獨立外參入口不需要投球影片，固定內參後計算 R／t 與尺度，寫 `pnp/stereo.json`、`8point/stereo.json` 及各自的 `calibration_summary.txt`；可用 `--method pnp` 或 `--method 8point` 只算一種。JSON 格式維持 `metric_stereo_v1`，原 3D 回放及公制量測入口可繼續讀取。

外參預設沿用內參資料夾的角點；也可另指定**同棋盤規格、相同相機／鏡頭設定與解析度**的同步照片，左右放在 `cf`、`cs` 並以同名配對。相機位置須與待分析影片一致，多個棋盤位置需保持兩台相機不動：

```powershell
python Src/calibration/chessboard_cross/calibrate_chessboard_extrinsic.py --calibration Db/Calibration/chessboard --images "D:/外參棋盤照片" --output Db/Calibration/chessboard_new_rig --method both
python Src/tools/measure_stride_pnp.py --stereo Db/Calibration/chessboard_new_rig/pnp/stereo.json --annotate
```

每個 `stereo.json` 旁會存一組當時的畫面 `reference_cf.jpg`、`reference_cs.jpg`，供 3D 分頁比對相機之後有沒有移動；同一天再校正一次會存到新的資料夾（`…_2`，規則見第 10 節）；摘要也會寫出兩台相機的距離與夾角是否合理。

外參的 `--output` 是輸出根目錄，其下依方法建立 `pnp`／`8point`；`--images` 產生的角點另存 `extrinsic_detections.json`，不覆寫內參角點。量測的 `--stereo` 可直接指定外參檔，省略時讀取 `--calibration` 下的 `<方法>/stereo.json`；缺檔會提示先執行外參命令。量測才會輸出影片幀圖，沒有量測點時 `run_status.json` 為 `needs_annotations`。

### 跨幀選點與量距離

```powershell
# 115 是目視檢查起始值，可在視窗逐幀調整精確落地時刻
python Src/tools/measure_stride_pnp.py --annotate --reference-frame 0 --frame 115 --heel right --ground-plane

# 完全相同的選點用另一條路徑比較
python Src/tools/measure_stride_8point.py --annotations Db/Calibration/chessboard/pnp/annotations.json
```

視窗依序要求：

1. 在最初站立幀，點 CF 後腳腳跟，再點 CS 同一腳跟。
2. 自動切到事件幀，再點 CF、CS 同一隻後腳腳跟。
3. 有 `--ground-plane` 時，再點三個地面點，每點先 CF 再 CS。它們必須在選定的同一水平地面、分散且不共線，不可跨不同高度的平台或斜坡。
4. Enter 儲存並計算。

`j/l` 前後一幀，`a/d` 前後十幀，`u` 撤銷一點，`r` 重選，Esc 取消。最初兩點未完成時，切換的是起始幀；之後切換的是事件幀。請選腳跟，不能用腳踝替代。

顯示影像會縮小，儲存時還原成原始像素。相機必須維持校正時的位置、焦距、焦點和裁切；跨幀量測時也不能移動相機。CS 對應幀為 `CF frame + --cs-frame-offset`，預設 0；相同幀號不保證曝光完全同步，請目視檢查。

有地面點才輸出 `ground_distance_cm`；未提供時只算三維直線距離 `distance_3d_cm`，地面距離和 60–70 cm 的地面驗證結果為 null。棋盤為手持直立且每張會移動，不能把棋盤 XY 或相機 XY 當地面。

### 這組影片發現的問題

既有事件 JSON 的 `Keyframes.FC.frame` 是 **95**，不指定 `--frame` 時程式讀取它。但目視第 95 幀前腳仍離地；約第 110–120 幀才接近落地，需確認精確接觸時刻。程式沒有自動偵測或驗證落地事件。

CF 骨架 JSON 只有 **0、138** 幀，CS 才有 0–180。不得用 JSON 陣列下標配對、把 CF 138 當成 95，或把插值當真實腳跟。

CS 既有骨架的核對線索如下，單位為原始像素，**不是厘米量測**：

| 幀 | 右腳跟 (x, y) | 左腳跟 (x, y) |
| --- | --- | --- |
| 0 | (845.02, 797.35) | (879.07, 796.39) |
| 95 | (845.50, 801.77) | (1039.32, 764.49) |
| 115 | (842.89, 799.57) | (1068.66, 813.14) |
| 120 | (842.99, 799.90) | (1062.24, 823.24) |

原支撐右腳此時幾乎原地不動。**同一後腳前後位移，與初始後腳到落地前腳的跨步，是不同的量**；已確認的定義可能與 60–70 cm 不一致。程式保留使用者指定的同一後腳定義，沒有更換終點去符合預期數值。

有完整骨架時可執行：

```powershell
python Src/tools/measure_stride_pnp.py --pose-annotations --reference-frame 0 --frame 115 --heel right
```

它讀取確切 `frame_number`、HALPE-26 腳跟索引、信心值 ≥0.5，同幀只能一人。這組資料 CF 缺 115 幀，會明確拒絕，請用 `--annotate`。模型腳跟與鞋底實際接觸點仍可能有誤差。

### 算法

內參用 `findChessboardCornersSB` 依棋盤設定偵測角點：新預設 8 × 7 為 56 點，本節歷史 7 × 7 資料為 49 點。各相機獨立校正，預設等距抽樣最多 60 個有效視角，依每張重投影 RMS 排除明顯異常；k3 固定 0，其餘徑向／切向係數和 fx、fy、cx、cy 估計。輸出逐張 RMS、內參標準差、覆蓋率、失敗名單和角點預覽。

2026-10-13 修正 SB 旗標傳法：明確傳入 `flags=CALIB_CB_NORMALIZE_IMAGE`，失敗時加 `CALIB_CB_EXHAUSTIVE` 重試；兩次皆失敗才列入失敗名單。成功視角的 `detector`／`detection_flags` 記錄實際方法與旗標。第一次套用修正時請不要加 `--reuse-detections`，否則會沿用舊角點與漏偵測結果；如需保留原校正，請以 `--output` 指定新的輸出資料夾。

PnP 路徑對每對棋盤求兩個 `solvePnP` 位姿，利用固定相機幾何的一致性解決角點編號方向（正方形棋盤有八種方向）；再以 `stereoCalibrate(CALIB_FIX_INTRINSIC)` 聯合精修共同雙目位姿。棋盤 100 mm 物件座標直接提供尺度。

8-point 路徑共用已對齊角點。PnP **只用於辨識點序**，此路徑 R、t、尺度並未使用 PnP 的數值：

1. 去畸變至像素座標，RANSAC 篩選對應點，明確用 `FM_8POINT` 擬合 F。
2. 需多個不同位置／深度的棋盤；單一平面不足以唯一決定 F，程式會檢查 homography 支配率並拒絕退化資料。
3. `E = K_cs.T @ F @ K_cf`，修正奇異值，枚舉四個 R/t 解並檢查正深度。
4. 只用影像對應點精修 R 與單位 t 的極線誤差，避免修正 E 奇異值後極線偏移。
5. 用去畸變正規化座標三角測量，以相鄰棋盤邊長中位數求 `scale = 100 mm / reconstructed_edge`，把 t 與三維點恢復成毫米。

每五對棋盤保留一對，不參與雙目 R/t 和尺度擬合，檢查邊長、重投影、正深度和視差。這些照片可能參與過內參校正，相鄰照片也相似，所以是自洽性檢查，**不是獨立實尺驗證**。

三維輸出為 CF 相機座標，`X_cs = R_cs_from_cf @ X_cf + t_cs_from_cf_mm`。內部距離單位 mm，cm 輸出才除以 10。量測點重投影 >3 px、深度為負或射線夾角 <1° 時拒絕量測。

API 定義見 [OpenCV 相機校正與三維重建文件](https://docs.opencv.org/4.12.0/d9/d0c/group__calib3d.html)。

### 本批實測（2026-10-10）

| 內參 | CF | CS |
| --- | ---: | ---: |
| 偵測角點 | 117 / 142 | 121 / 142 |
| 採用內參照片 | 59 | 59 |
| RMS | 0.3828 px | 0.5073 px |
| fx | 9428.18 px | 1451.46 px |
| fy | 8597.88 px | 1464.07 px |

| 雙目流程（預設自由 fx/fy） | PnP | 8-point |
| --- | ---: | ---: |
| 訓練 / 保留 / 排除對數 | 28 / 7 / 5 | 28 / 7 / 5 |
| 相機間基線 | 23.077 m | 22.917 m |
| 保留棋盤邊長 RMSE 中位數 | 1.433 mm | 3.169 mm |

CF 的 fx/fy 約 1.097，且部分雙目重投影超過 3 px，已記錄警告。小的單目 RMS 不足以保證毫米尺度正確。

另做**假設像素正方形、固定 fx/fy=1** 的敏感度試算，保存在 `Db/Calibration/chessboard_aspect1/`，未覆蓋預設：PnP / 8-point 基線約 21.284 / 21.184 m，保留棋盤邊長 RMSE 中位數約 0.849 / 1.533 mm。雖然雙目檢查較好，仍需確認相機規格與是否做過非等比例縮放；不能只挑較符合預期跨步長度的模型。

若確認 fx/fy 比例，可明確指定：

```powershell
python Src/calibration/chessboard_cross/calibrate_chessboard.py --pattern 7 7 --fix-aspect-ratio 1 --output Db/Calibration/chessboard_square_pixels
python Src/calibration/chessboard_cross/calibrate_chessboard_extrinsic.py --calibration Db/Calibration/chessboard_square_pixels --method both
python Src/tools/measure_stride_pnp.py --calibration Db/Calibration/chessboard_square_pixels --annotate --reference-frame 0 --frame 115 --ground-plane
```

同批檢測重擬合內參可加 `--reuse-detections`，僅限影像內容與 `--pattern` 未變。內參命令的 `--max-views` 控制內參取樣，外參命令的 `--max-pairs` 控制雙目取樣；量測命令不再接受 `--max-pairs`。`--preview-every 0` 關閉角點預覽。

### 輸出

預設寫入 `Db/Calibration/chessboard/`：

- `intrinsics.json`：K、畸變、照片與品質資料。
- `detections.json`、`corners/`：角點與預覽。
- `pnp/stereo.json`、`8point/stereo.json`：各自毫米外參、尺度來源和驗證。
- 各方法的 `video_audit.json`、`pose_motion_audit.json`、起始／事件幀圖：影片核對。
- `annotations.template.json`：手填原始像素的格式，缺點會拒絕量測。
- 選點後的 `annotations.json`：保存兩時刻、兩相機像素，可供另一算法重用。
- 量測後的 `measurement.json`、`measurement.csv`、`*_initial_measurement.jpg`、`*_contact_measurement.jpg`。
- `summary.txt`、`run_status.json`：本次狀態。開始先設 incomplete，失敗時不把舊結果標成功。以本次 `measurement` 欄位為準；null 表示沒有新量測，目錄內先前的量測檔不是本次結果。

`--output` 可指定輸出目錄，重跑更新程式生成的報告，原始照片／影片保持不變。所有輸出仍標 `independently_validated_for_measurement=false`，須以同一端點、同一事件的實尺距離驗證。`Db` 已被 `.gitignore` 排除，實測輸出需另行保存。

測試：

```powershell
conda run --no-capture-output -n Pitcher python -m unittest discover -s Src/UI_Control/tests -p test_chessboard_metric.py -v
```

涵蓋已知幾何、去畸變、PnP 基線、8-point 獨立尺度、平面退化、棋盤點序、地面投影、跨幀欄位，以及缺點、錯點和影像尺寸不符時的拒絕行為。

## 4. 木框 PnP 外參與手動座標標註

木框外參使用既有相機內參及木框三維點位。預設為 2026-10-28 重測值（cm 換成 mm），側面方向與夾角在 2026-12-25 依照片更正；也可載入形狀校正後的目標 JSON。舊十字架計算程式與專用測試已移除，既有 `Db/` 照片及校正資料保留；舊工作階段須保留當時的 target，不能直接拿新尺寸重算舊木框。

### 木框不垂直時：先校正形狀

執行 `python -m Src.calibration.calibrate_wood_frame_geometry`。使用一台已完成內參的相機，收集 **12–20 張**不同姿態、傾斜與距離的照片（至少 5 張），**每張都必須同時看見 F1–F4、S1–S4 八點**。選相機序號對應的內參、匯入照片、依固定實體 ID 標八點，儲存工作階段並計算 `target.json`；再於木框 PnP 視窗載入。

目前這個木框由照片量得兩面夾角約 **87°**（2026-10-29：87.4 ± 0.5°；2026-12-10：85.5 ± 1°），已是木框 PnP 視窗的預設值；沒有改裝就不必重做這一步。

模型固定正面實測點及側面自身尺寸，估計兩面之間的完整剛體變換，不強制 90° 或假設鉸鏈位置。兩台未知外參的相機若各只看一面，不能單靠那些照片同時辨識木框角度與雙機外參。木框拆裝或變形後須重做。

已保存標記可離線重算：

```powershell
python -m Src.calibration.calibrate_wood_frame_geometry --session path/to/geometry_session.json --output path/to/target.json
```

### 木框 PnP 視窗

```powershell
conda activate Pitcher
python Src/calibration/calibrate.py --wood-frame
# 亦可直接啟動
python Src/calibration/calibrate_wood_frame.py
```

1. 選擇正面 CF、側面 CS 的既有內參，核對相機角色、序號及影像尺寸。鏡頭、焦距／對焦、影像裁切或解析度改變後，需先重做適用的內參。
2. 核對「木框兩面夾角」（預設 87°）或載入修正形狀的 `target.json`。新圖 F2 的 Y＝232 mm，側面已含 3 mm 厚度，不能再加一次。DICT_4X4_50：**正面 ID 0、側面 ID 1**（使用者已確認以圖案為準）。四點是邊長 232 mm 的黑色標記外框四角，不是紙張／木框外角。
3. 收集木框姿態，三種方式擇一：連接雙相機逐組拍攝、匯入含 `cf/`、`cs/` 且兩邊檔名相同的照片，或**匯入主程式「相機設定」的手動錄影資料夾**（`CF_*.mp4`＋`CS_*.mp4`）。錄影時把木框擺好停 1 秒、換角度再停 1 秒；程式每 0.1 秒找一次標記，停住 0.3 秒以上的時段各平均成一組照片，姿態相同的合併。匯入在背景執行、顯示進度並可取消，單次可只補一組；取消或失敗會保留既有照片與標記。每組兩張必須是同一木框姿態，兩台相機保持固定。**建議 5 組以上、每組換 20–30° 的傾斜角度**，約 15 組最準；其中**至少一組把木框直立放在平地上**，並設為場地原點。
4. 拍照／匯入自動辨識各面的四角，逐張核對疊圖。可自動補齊空白標記、重新偵測本組或手動修正；模糊、遮擋或誤拍的照片可取消「採用這組」略過，原始照片仍保留。點位與略過設定自動保存到 `Db/Calibration/sessions/<時間>_wood_frame/session.json`；可在設定頁載入工作階段接續標註。尺寸與標記錯誤不能靠增加照片數修正。
5. 可按「加入投球骨架…」選幾球在同一相機位置錄的投球（要先在 3D 分頁分析過）：用來檢查外參是否符合現場，姿態少時也用來修正正面相機的高度。
6. 計算後看結果頁的檢查表（第 10 節）：相機距離、夾角、高度，投手的腳是否踩在地上、身高、左右肢段是否一致。結果先存至該工作階段的 `best_stereo.json`；「儲存」匯出到 `Db/Calibration/<場地>/wood_frame/<日期>_CF<序號>_CS<序號>/stereo.json`，旁邊存 `reference_cf.jpg`、`reference_cs.jpg`（當時的畫面），3D 分頁的「可用校正」會自動列出。`<日期>` 是照片或錄影拍攝的那一天；同一天再校正一次會存到 `…_2`，不蓋掉前一次（第 10 節）。檢查有不符合的項目時會先詢問才儲存。

**姿態數決定準不準**（`wood_frame.fit_frame_pairs`）：

| 不同傾斜角度 | 做法 | 夾角誤差 |
|---|---|---|
| 5 種以上 | 所有姿態一起擬合一組雙機外參，木框兩面的實際夾角也一起求出 | 5 種約 ±0.3–0.5°，15 種約 ±0.2° |
| 5 組以上，但只換了位置、傾斜差不到 8° | 一樣全部一起擬合，但兩面的夾角求不出來，沿用填入的值（差 1° 就差 1°） | 約 2–4° |
| 1–4 種，或照片很多但姿態幾乎相同 | 逐一檢查平面 PnP 的各組解：先選最多組姿態同意的，再去掉相機在地面下等不可能的位置，並用投球骨架決定正面相機高度；夾角完全取決於填入的木框夾角 | 約 2–4° |

**相機高度與地面從哪一組算**（`wood_frame.standing_scene`）：用設為場地原點的那一組（傾斜 15° 以內）；沒有設定時用最直立的一組，地面取所有姿態裡最低的點。傾斜是和兩台相機的水平比出來的（`cameras_up`）：相機常往下看、較少左右歪，所以畫面的水平線比仰俯重要。相機架高往下看時，直立的木框不會因此被當成歪的。

木框只要歪 5°，20 m 外的相機高度就差 1.7 m，所以：

- 全部都是傾斜姿態時，外參照樣算得出來，但高度顯示「無法判斷」。
- 沒有設場地原點，又有幾組差不多直立、算出的高度相差 0.5 m 以上時，高度標「–」只供參考。把直立放在地上的那一組設為場地原點再算一次，就能確定。
- 算出的高度不可能（例如低於地面），但木框歪 3° 就能解釋時，仍會給結果，高度標「–」；差得更多才拒絕。
- **只有一種姿態時，木框一定要放正**：這時有好幾組解都符合照片，要靠「木框直立」才選得出對的。木框歪 8° 時，外參可能差到 10° 左右，歪越多差越多；傾斜超過 5° 時，檢查表的「木框直立」會標 ✘。

遠處的正面標記只有約 94 px，過曝時偵測到的角點會往內縮 1 px（距離差 2 %），所以辨識後會用標記所有黑白格邊界重新定位四角（`wood_frame_aruco.refine_corners`）。

兩組點使用同一木框世界座標，單位全部為 mm：

| 視角／點位 | X | Y | Z |
|---|---:|---:|---:|
| 正面 F1 | 0 | 232 | 0 |
| 正面 F2 | 232 | 232 | 0 |
| 正面 F3 | 232 | 0 | 0 |
| 正面 F4 | 0 | 0 | 0 |
| 側面 S1 | 363 | 232 | −106 |
| 側面 S2 | 363 | 232 | −338 |
| 側面 S3 | 363 | 0 | −338 |
| 側面 S4 | 363 | 0 | −106 |

軸向：X 向右、Y 向上、Z 朝正面相機；側面板從正面板往後延伸，所以 **Z 是負的**。每一面都從自己的相機看，1 左上、2 右上、3 右下、4 左下。圖上只寫 10.6／33.8 cm 沒有正負號，2026-12-25 之前誤填成正值（側面 ID 1 也誤當成標準方向），算出的側面相機會跑到錯的一邊、差 6 m；用 10/29 與 12/10 的木框照片確認後更正。上表是 90° 的名義值，視窗會再依填入的夾角（87°）把側面轉到實際方向。

**舊工作階段**：用舊座標標好的工作階段開啟時會自動換成新的點位與座標，原檔另存成 `session_old_target.json`；舊的木框 `stereo.json` 不會自動改，請重新計算。

正面與側面標註的是不同平面上的各自四點，各平面仍可能有姿態歧義，需檢查品質結果與實際相機位置。拍攝時若移動木框，各組世界外參以該組木框座標為準，不能直接平均。上表是名義幾何；載入形狀校正 JSON 後，以該檔保存的實際三維點為準。

正面 ID 0 與側面 ID 1 的安裝方向都是標準圖案逆時針 90°；[OpenCV 的解碼角點順序](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html)依標記本身的方向，不能依畫面左上角排序。對應為 ID 0 → F4/F1/F2/F3、ID 1 → S4/S1/S2/S3。形狀校正視窗匯入照片也會自動辨識八角。解碼後程式會沿黑框四邊量明暗交界：黑框外沒有清楚白邊，或角點離交界超過 2 px（沒有白邊、反光、失焦或標記太小時，ID 仍可能解得出來，但角點會偏 5–25 px），就不自動填點，改提示補拍或手動標記；偵測到的角點保留在工作階段的 `rejected_points` 供核對。舊檔保留舊 target，沒有 ArUco 設定時仍可手動標記；新厚度請建立新工作階段重新校正。

需要固定場地座標時，先拍約 15 組不同姿態，再把木框放在已量測且可重現的基準位置，於同一工作階段補拍 **3 組固定基準照片**。指定其中一組為世界座標參考組，再計算與匯出；基準組仍需通過品質檢查。F4 為原點、F4→F3 為 +X、F4→F1 為 +Y；本次 +Y 向上，不能誤寫成 +Z 向上。最後另拍 5 組獨立已知距離照片檢查尺度，步驟見第 9 節。

外參沿用 OpenCV 方向：`X_camera = R_world_to_camera @ X_world + t_world_to_camera_mm`。`t` 是世界原點在相機座標中的位置；相機的世界位置是 `C = -R.T @ t`。像素重投影誤差用於挑選照片，但不等於整個投球範圍的實際量測精度；使用前仍需以未參與校正的已知距離核對。

輸出使用 `metric_stereo_v1`，頂層 `R_cs_from_cf`／`t_cs_from_cf_mm` 為 CF→CS 相對外參，供既有三角化流程讀取。`world.cameras.cf/cs` 保存相機相對於指定參考組木框的外參，`world.source_pair_id` 指出來源；未指定時沿用最佳組。檔案也保留內參快照、最佳組 ID、全部來源點位、各組診斷、檢查表（`environment_check`）與評分。`T_world_from_camera_mm` 可把同一校正的相機三維點轉到木框世界座標；目前主程式 3D 檢視仍以側面相機座標顯示，並不自動套用此世界變換。

主程式「3D」頁的「可用校正」會列出這個場地、這兩台相機的木框外參，並自動挑相機位置相符的一組（第 10 節）；也可以自己選檔。`main_metric.py` 可用 `--calibration <stereo.json 路徑>` 指定。匯出木框外參不會自動取代舊校正桿的 `fundamental.json` 或舊錄影快照。

```python
from Src.calibration.wood_frame import load_wood_frame_rig

rig = load_wood_frame_rig("Db/Calibration/NCKU_Bullpen/wood_frame/20261210_CF25462481_CS24380117/stereo.json")
front_pose = rig["world"]["cameras"]["cf"]
rotation = front_pose["R_camera_from_world"]
translation_mm = front_pose["t_camera_from_world_mm"]
```

### 2026-12-10 成大牛棚的木框外參（2026-12-25 計算）

來源 `Db/NCKU_Bullpen_1210/ManualRecord/20261210_093611`（正面 SN25462481、側面 SN24380117，466 幀，木框從頭到尾只有**一個**姿態），加上同一相機位置的 7 球骨架。內參用當天棋盤格錄影另外算的（正面 fx 8533 ± 9 px，側面 1412 px）；`Db/NCKU_Bullpen_1210/Calibration/intrinsic/` 裡原本的正面 fx 10926 px 偏大 28 %，沒有採用。存在 `Db/Calibration/NCKU_Bullpen/wood_frame/20261210_CF25462481_CS24380117/`。

| 項目 | 木框 | 當天棋盤格（獨立核對） |
|---|---|---|
| 兩台相機相距 | 21.51 m（側面相機在左 3.18 m、前方 21.27 m） | 21.75 m |
| 兩台相機夾角 | 103.2° | 105.0° |
| 鏡頭高度 正面／側面 | 0.94 / 1.04 m | — |
| 兩台骨架對應誤差 | 5.2 px（上限 12） | 5.2 px |
| 腳離地面 | −22 mm | — |
| 站直時頭頂到腳底 | 1.71 m | 1.73 m |
| 左／右 大腿、小腿、上臂 | 381/381、395/395、266/266 mm | — |
| 柱子、牆面是否直立（另外用兩張畫面裡的直線核對） | 正面差 0.6°、側面差 0.1° | — |

**結論：位置與尺寸符合現場環境**；夾角和獨立的棋盤格差約 2°，因為木框只有一個姿態。用更正前的座標算，側面相機會在錯的一邊、差 6 m；原本 Db 裡的外參則是骨架對不上（142 px）、投手 2.30 m 高。

**當天相機被動過**，所以每一球要用自己那個相機位置的校正：

| 投球 | 和木框錄影（09:36）相比 | 3D 分頁的處理 |
|---|---|---|
| 0902_P01–0956_P02（7 球） | 沒有移動 | 直接使用 |
| 1029_P06、1038_P07、1040_P08 | 側面相機轉了 4.1° | 自動修正後使用 |
| 1058_P01–1101_P06（6 球） | 正面相機換了位置 | 不使用，需要那個位置的校正 |

### 手動原點、XYZ 方向與尺度視窗

```powershell
python Src/calibration/calibrate.py --manual-coordinates
# 亦可直接啟動
python Src/calibration/calibrate_manual_coordinates.py
```

1. 分別選擇正面與側面圖片；可使用與木框校正不同的一組照片。
2. 在每個視角標記原點，以及 X、Y、Z 正方向的影像端點。兩張圖須表達相同的實體原點與軸方向，像素位置則各自記錄。
3. 在各視角的「真實尺度」面板另選照片，標出已知距離的 A、B 兩端，輸入真實長度與 mm／cm／m 單位。座標與尺度照片可以不同，但同一視角的相機、解析度及拍攝設定應相同，參考線段需盡量與量測物位於同一深度。
4. 按「匯出結果 JSON」選擇位置（預設 `Db/Calibration/wood_frame/manual_coordinates.json`）；之後可按「讀取標記 JSON」接續修改。輸出 `manual_coordinates_v1` 保留影像路徑及尺寸、原始像素點位、軸方向、尺度端點、真實長度與局部 `mm_per_pixel`。

程式讀取時使用驗證器，它會檢查版本並重新計算尺度，將相對影像路徑解析到 JSON 所在資料夾：

```python
from Src.calibration.manual_coordinates import load_document

annotations = load_document("Db/Calibration/wood_frame/manual_coordinates.json")
front = annotations["views"]["CF"]
origin_px = front["origin_px"]
x_direction = front["axis_unit_directions_px"]["X"]
scale_mm_per_pixel = front["scale"]["mm_per_pixel"]
```

影像座標原點為左上角，x 向右、y 向下，顯示縮放不改變保存的原圖像素。尺度線段提供該段位置／方向的像素與真實長度關係；透視影像中，不同深度與方向不保證共用同一個比例。這份標註 JSON 用於保存人工定義，**不是由兩張照片的 2D 軸與單條尺度就得到完整透視 3D 外參**。完整公制 3D 重建仍需內參、足夠的已知三維對應點或其他可解的幾何約束。

## 5. 獨立螢光粉球提取

入口：`Src/calibration/chessboard_cross/extract_fluorescent_balls.py`。
核心：`Src/calibration/chessboard_cross/fluorescent_balls.py`。

只需要 OpenCV 與 NumPy，不讀內參，不計算 PnP，不載入 Qt、相機 SDK 或骨架模型。此獨立工具保留，不依賴已移除的十字架幾何計算。

### 執行

在專案根目錄執行，下列預設會處理 `Db/Record/Calibrate_Picture_Auto` 內所有照片：

```powershell
conda activate Pitcher
python Src/calibration/chessboard_cross/extract_fluorescent_balls.py
```

單張照片、單一相機或其他資料夾皆可，不要求 cf/cs 配對。資料夾會遞迴搜尋；保留來源子目錄結構，檔名包含原始副檔名，避免同名 JPG/PNG 衝突。

```powershell
python Src/calibration/chessboard_cross/extract_fluorescent_balls.py --input Db/Record/Calibrate_Picture_Auto/cf/01.jpg
python Src/calibration/chessboard_cross/extract_fluorescent_balls.py --input Db/Record/Calibrate_Picture_Auto/cs
python Src/calibration/chessboard_cross/extract_fluorescent_balls.py --input "D:/新照片" --output "D:/提取結果/run01"
```

預設輸出至新的 `Db/Record/Ball_Extraction/<時間>/`。自訂輸出目錄必須尚不存在，且不能放在輸入資料夾內，以免下次把遮罩和標註圖當成來源照片。

### 調整 HSV 與 ROI

```powershell
python Src/calibration/chessboard_cross/extract_fluorescent_balls.py --input Db/Record/Calibrate_Picture_Auto/cf --roi 800 650 350 350 --h-min 135 --h-max 168 --s-min 105 --v-min 50
```

- OpenCV 8-bit HSV：H=0–179，S/V=0–255。預設 H=135–168、S≥105、V≥50 是從現有照片調出的起點，新光源與曝光下應查看遮罩再調整。
- `--roi X Y W H` 指全圖搜尋範圍，同次執行會套用到每張照片。不同相機要用不同 ROI 時，請分開執行。範圍超過某張影像時，該張會記錄錯誤。
- `--min-radius-px`、`--min-area-px`、`--max-area-px` 可調整球大小的篩選條件。
- `--expected-count 8` 只檢查候選數量，不會刪成八顆或補造缺球。其他裝置可改數量，`--expected-count 0` 關閉數量檢查。

處理順序為 BGR → HSV → 顏色門檻 → 小幅開運算 → 距離轉換分割黏連色塊 → 各區域重心。完全遮蔽或嚴重重疊的球仍可能無法分開。

### 輸出

每張原始照片（例如 `cf/01.jpg`）產生：

| 檔案 | 內容 |
| --- | --- |
| `cf/01.jpg.mask.png` | HSV 與開運算後的二值遮罩 |
| `cf/01.jpg.foreground.png` | 用上述遮罩提取的原始彩色前景，背景為黑色；可能仍含被球形／面積篩選排除的色塊 |
| `cf/01.jpg.annotated.jpg` | 全圖候選球心、候選編號與數量檢查 |
| `cf/01.jpg.detail.jpg` | 候選球所在區域的 2 倍放大圖；無候選時不產生 |
| `cf/01.jpg.centers.json` | 候選中心 `[x,y]`、區域面積、距離峰半徑、是否從黏連區分割，以及錯誤資訊 |
| `detections.json` | 全批設定、來源、逐張結果及統計 |

球心使用**原始全圖像素**，原點在左上角，x 向右、y 向下。使用 ROI 後也不會變成裁切圖座標，尚未去畸變。

**c1、c2… 是每張圖內按 y 再 x 排序的候選 ID，不是實體 ball1～ball8，也不是跨影格追蹤 ID。** 找到八個候選只代表數量符合，不能證明沒有誤檢或球號正確。此工具不進行實體球號配對與三維幾何檢查。

數量不足或過多會保留結果並標示 `count mismatch`；讀圖等錯誤會記錄於報告，繼續處理其餘照片。退出碼 0 表示全部照片處理完成，數量不一定符合；有讀圖／處理錯誤則為 2。

### 從其他程式呼叫

從專案根目錄（`Src` 可被 Python import 的環境）使用：

```python
from Src.calibration.chessboard_cross.fluorescent_balls import DetectionConfig, detect_balls, read_image

image = read_image("照片.png")
config = DetectionConfig(hue_min=135, hue_max=168, saturation_min=105, value_min=50)
candidates, mask = detect_balls(image, config, roi=None)
centers = [candidate["center_px"] for candidate in candidates]
```

這個核心函式也能直接處理相機提供的 NumPy BGR 影像陣列。CLI 本身只讀照片，不啟動相機。

## 6. `main_metric.py` 公制量測入口

```powershell
conda activate Pitcher
python Src/UI_Control/main_metric.py
```

保留 `main.py` 的相機、2D、3D、回放比較頁，新增「校正量測（後腳）」。3D 頁現在也能選擇 PnP／8Points 棋盤外參重建，詳見 [3D 回放與校正說明](MAIN_REPLAY_FIX.md#3d-回放與棋盤外參)。2D 與舊回放比較仍使用原算法；新增量測頁提供四張原圖的人工點選、品質檢查與獨立報告。

預設載入 `Db/Calibration/chessboard/pnp/stereo.json` 和 P05 影片。量測定義固定為**初始後腳腳跟 → 前腳落地時同一後腳腳跟**，預設右腳。

1. 確認校正、影片資料夾、初始幀、落地幀及 `CS = CF + offset`。預設 FC 來自既有事件檔，須目視確認；本片可先從 115 幀附近檢查。
2. 按「載入／重設選點」。依序選 `reference`、`heel`，各在 CF／CS 圖上點同一實體腳跟。滾輪放大、拖曳平移、雙擊還原。變更幀或校正設定後須重新選點。
3. 勾選地面距離時，再選三組分散且不共線、位於同一水平面的地面對應點。沒有地面點時取消勾選，僅量三維直線位移。
4. 可用「讀取腳跟 JSON」帶入既有骨架，或在完整入口用「重新辨識 4 張影像」，再人工核對。缺幀、低信心、多個人物或幾何品質不合格均拒絕量測。
5. 按「計算後腳位移」，可選另一份 8-point `stereo.json` 以完全相同選點比較。兩模型相近不代表已驗證實際精度。
6. 匯出至影片資料夾下的 `metric_measurements/<時間>/`，包含 `measurement.json/csv`、`annotations.json`、校正快照，以及四張選點影像。結果記錄校正雜湊、幀號、腳跟定義、品質數值與目視確認狀態。

原程式內的影片可透過頂端「量測目前影片」帶入；CS／CF 的相機順序與幀偏移會轉換成量測頁的定義。

只使用量測介面、不載入 GPU 模型及相機 SDK：

```powershell
python Src/UI_Control/main_metric.py --measurement-only --frame 115
```

命令列檢查（`--check` 缺資料／品質不合格回傳 2，距離為 null）：

```powershell
python Src/UI_Control/main_metric.py --check --frame 115
python Src/UI_Control/main_metric.py --check --frame 115 --annotations path/to/annotations.json --output path/to/new_report
```

這組原始 CF 骨架只有 0、138 幀，直接讀 JSON 不能量 115 幀；需人工選點或重新辨識。棋盤內參有條件性警告，目前尚無獨立實尺精度驗證；不應宣稱已達厘米級精度，60–70 cm 也不參與任何尺度擬合。

本機四張原圖重新辨識流程已執行。預設 PnP 校正搭配自動辨識的第 0／115 幀腳跟，最大重投影約 25.25 px，超過 3 px 門檻，因此程式拒絕輸出距離；仍需核對左右腳、對應點、同步與相機設定，不能將這次自動結果視為準確量測。

校正算法、影像條件與限制見 本文件第 3 節〈棋盤格內參、PnP 與 8-point 真實距離量測〉。

## 7. 雙棒八球 8-point 拍照與外參 UI

```powershell
conda activate Pitcher
python Src/calibration/calibrate.py --two-rods
# 獨立入口
python Src/calibration/calibrate_two_rods.py
```

兩根棒子各有四顆直徑 50 mm 的螢光粉球。使用者已確認以下為**球心到球心**間距，不加球半徑或直徑：

| 棒子 | 實體上端至下端 | 相鄰球心距離 (mm) | 第一顆到各顆累積距離 (mm) |
|---|---|---|---|
| A | A1、A2、A3、A4 | 200、120、180 | 0、200、320、500 |
| B | B1、B2、B3、B4 | 100、140、210 | 0、100、240、450 |

1. 選取兩台既有內參與實體相機序號。相機、鏡頭、解析度與裁切固定，接好 GPIO 同步線後連接雙機；兩棒都停穩再拍。空白鍵拍一組，預設 15 組，可增加至 200 組。
2. 或匯入含 `cf/`、`cs/` 的資料夾，兩側檔名一一對應。**15 組代表每台至少 15 張、合計至少 30 張**。可分批補照片、單次只補一組，但同一工作階段的相機擺位必須相同。背景匯入提供進度與取消按鈕；完成尺寸驗證及保存後才提取球心。取消、讀圖或儲存失敗會清理本次匯入照片，保留既有照片與標記。
3. 提取沿用 `extract_fluorescent_balls` 使用的 `fluorescent_balls.detect_balls`，不需先執行 CLI 或產生提取 JSON。設定頁可調整 HSV、最小半徑與面積；標記頁可按「調整提取參數」重試本組。
4. 以去畸變球心的共線性與四點交比提出 A/B 分組。四點交比不能識別整根棒子的倒序，**必須核對兩張照片的實體 A/B 棒與上下編號**；A1/B1 始終指同一個實體上端，不能隨照片上的位置重新編號。可反轉指定視角某根棒子的順序，或選球號後手動點選球心。每組按「確認本組兩視角球號」；修改或重新提取後須再次確認。
5. 補拍提示依已收集、未略過的球心計算：各影像的棒子中心九宮格涵蓋、直立／斜向／接近水平投影角度，以及同一根棒在不同照片中的影像長度變化。A/B 棒在單張照片中的大小差異不算遠近變化。請在共同可見的量測區改變位置、方向、距離與前後傾斜，避免球互相遮擋。影像大小變化也可能受傾斜影響，不能當作真實深度或三維角度的量測。涵蓋提示不強制要求拍到兩相機無法共同看見的區域。
6. 至少完成並確認 15 組不同姿態才可計算。計算前會檢查重複姿態：若兩視角對應球心的 RMS 位移都不超過 1 px，即使檔名不同仍拒收，避免重複照片同時進入擬合與保留驗證。依提示取消重複組的「採用這組」，再改變棒子位置或角度補拍。原圖與草稿保存於 `Db/Calibration/sessions/<日期_時分秒>_two_rods_SN<正面>_SN<側面>/session.json`，可從設定頁讀回。
7. 約 80% 組別用於外參與尺度擬合，約 20%（每第 5 組）保留檢查。RANSAC 選內點，normalized 8-point 估計 F，再求 E、判定正深度及極線最佳化；以每根棒子內的已知距離恢復毫米尺度。**不假設兩根棒子間距固定，也不使用 PnP。** 結果列出各組重投影及棒長誤差；退化幾何、錯配、尺度不一致或保留組驗證不佳會拒絕輸出。
8. 工作階段自動保存 `stereo.json`；另按「匯出 8-point 外參」存到 `Db/Calibration/<場地>/two_rods/<日期>_CF<序號>_CS<序號>/stereo.json`（同一天再做一次存到 `…_2`）。主程式「3D → 校正設定」的「可用校正」會列出。此工具不改寫舊 F 矩陣或錄影快照。

結果為 `metric_stereo_v1`、`method=8point`、單位 mm，世界座標基準為正面相機。輸出包含內參、CF→CS 的 R/t、雙棒規格、原始點位、訓練／保留組別與診斷，可用既有 `Src.calibration.chessboard_extrinsic.load_rig(path)` 讀取。球的影像區域中心近似球心投影，近距離及畫面邊緣仍可能有偏差，正式使用需以額外已知距離驗證精度。

## 8. RoMa 外參校正（不需校正道具，研究測試中）

> 2026-10-13 加入，尚在測試，還沒取代校正桿／棋盤格流程。

**做法**：RoMa（CVPR 2024）是稠密影像匹配模型，可以直接在正面、側面兩台相機「同一時間」的畫面之間找出大量對應點，不需要校正桿、棋盤格或手點。`roma_extrinsic.py` 從每一球的錄影取幾幀，用 MAGSAC 去除錯誤匹配，合併所有球後求一個 F。F 的方向慣例與 `calibrate.py` 的校正桿外參相同（`x_front^T F x_side = 0`），主程式可直接使用。

**用途**：
- 不帶道具重新求外參，例如相機被碰過、或忘了拍校正照片時，直接用當天的錄影算。
- 檢查相機有沒有被移動：工具會做「留一球交叉驗證」，某一球的誤差明顯偏大時會提醒。
- 限制：F 本身沒有真實尺度，距離類數值仍需要已知長度（例如棋盤格或捲尺量的距離）；內參仍需用棋盤格校正。

**安裝（另建 `Roma` 環境，不要裝進 Pitcher）**：RoMa 需要 Python ≥ 3.9、PyTorch ≥ 2.5，和主程式的環境不相容。

```
conda create -n Roma python=3.10 -y
conda activate Roma
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install git+https://github.com/ZhengMo1220/RoMa.git@77f8d68803526dcddfd9b7a46bc76125bdc25f15
```

第一次執行會自動下載模型權重（約 2 GB，需要網路），之後會使用快取。

**使用（建議）**：雙擊 `start_calibrate.bat` 開啟校正中心 → 選「RoMa」→ 加入錄影資料夾、勾選選項 →「開始計算」。校正中心會自動用 Roma 環境執行，訊息顯示在視窗下方。

**內參從哪來**：RoMa 只算外參；`--save`／`--snapshot` 會搭配 `Db/Calibration` 裡現有的內參與正面／側面角色。在校正中心選「即時拍攝棋盤格」（外參方法預設「先不做」），兩台內參完成後就會寫入內參與角色（不拍校正桿、不動既有外參），接著再用 RoMa 算外參。

**使用（指令版）**（在專案根目錄）：

```
conda activate Roma
python Src/calibration/roma/roma_extrinsic.py Db/Record/NCKU_Bullpen/20261008/UnNamed01
python Src/calibration/roma/roma_extrinsic.py Db/Record/NCKU_Bullpen/20261008/UnNamed01 --save
python Src/calibration/roma/roma_extrinsic.py Db/Record/NCKU_Bullpen/20261008/UnNamed01 --save --snapshot
```

- 不加選項：只計算、印出結果，不寫任何檔案。
- `--save`：寫入 `Db/Calibration/<場地代碼>/extrinsic/fundamental.json`（會蓋掉 02 工具算的 F，檔案內記錄 `method: RoMa` 與來源影片）。之後錄影存的校正快照就會使用它。
- `--snapshot`：再替每一球寫入 `calibration.json`，讓 3D 分頁讀到這組 F（已有的不覆蓋，加 `--force` 才覆蓋）。
- `--frames 0,30,60`：每球取哪幾幀；`--pitcher-region`：只用投手附近的匹配點（依 CS 骨架 JSON 的人物框，研究中）。

**現場建議**：相機架好後，錄幾球一般投球即可；畫面中有人在投手丘附近活動比空場好。拍攝期間相機不能被碰到。

## 9. 第一次到場：實際校正操作單

> 2026-11 由 PR #7 的 `FIRST_SITE_CALIBRATION.md`（作者 ChocoLa-1484）併入，內容未改寫。

本單依目前程式整理，更新於 2026-10-28。建議順序是：確認左右投相機 → 每台內參 → 木框形狀校正（使用木框時）→ 每組相機外參 → 固定場地原點與方向 → 獨立實尺檢查 → 試錄。

**「1 組雙機照片」＝CF 正面 1 張＋CS 側面 1 張，共 2 張。** 左投／右投是投手的投球手；CF／CS 是相機角色，兩者不同。以下照片數都是成功辨識、清晰且採用的數量；現場可多拍 20%，失敗照片不算。

### 1. 到場先準備、固定與確認

- 電腦、相機、原鏡頭、腳架、USB 線與雙機 GPIO 同步線；拍照前關閉占用相機的 SpinView／其他程式。
- 硬質平整棋盤格：**長 8 × 寬 7 個內角點，共 56 點；每格 100 × 100 mm**。完整黑白格通常為 **9 × 8 格**，約 900 × 800 mm，不含外緣。8 × 7 是內角點數，不是黑白方格數，也不是整塊板的尺寸。實際量格距，板子不可彎曲。
- 依選用方法帶木框、六球校正桿，或雙棒八球；另備捲尺／剛性量尺、水平儀／鉛垂線、膠帶、筆與可辨識的端點標記。
- 記錄每台相機的序號、鏡頭、對焦位置、影像解析度與裁切，以及腳架位置。正式錄影與校正必須使用相同成像設定。
- 確認「右投 CF／CS」及「左投 CF／CS」各是哪兩台。前方相機可共用，但側方可能不同；每個不同序號的機身＋鏡頭都要各做內參，每組相機配對都要各做外參。切投手方向不能只交換影片名稱。

先在專案根目錄開 Anaconda Prompt：

```powershell
conda activate Pitcher
python Src/calibration/calibration_center.py
```

也可雙擊 `start_calibrate.bat`。校正中心會分別開啟工具；同一時間只讓一個工具連接相機。

### 2. 內參：每台相機各拍 20–30 張

| 項目 | 現場操作 |
|---|---|
| 開哪個程式 | 校正中心「即時拍攝棋盤格」→ `calibrate.py`，外參方法選「先不做」（或直接選木框接著做）；或 `python Src/calibration/calib.py` 逐台做 |
| 用什麼 | 上述 8 × 7 內角點、每格 100 mm 的平整棋盤 |
| 拍幾張 | **每個相機序號 20–30 張**不同位置／距離／傾斜角；精靈至少 15 張，單台工具計算下限 10 張。最低數量不代表校正品質足夠 |
| 怎麼拍 | 棋盤停穩、完整入鏡；拍中央、四周與四角，改變遠近，左右及上下傾斜。至少有明顯約 20° 以上的傾斜，避免全部正對相機、全部置中或連拍幾乎相同畫面 |
| 存什麼 | `Db/Calibration/Intrinsics/Intrinsic_<日期>/Intrinsics_all.json`（內參、品質、每張照片的誤差與傾斜角，不存 npz），保留原始照片與本次工作階段；`Intrinsics/` 底下沒有總表 |

1. 選序號，連接相機，確認畫面確實來自該台。填入 8、7、100 mm；旋轉棋盤時仍依程式的長／寬定義辨識，不把拍攝方向誤當成換板規格。
2. 拍攝並計算，查看 RMS、覆蓋及傾斜提醒。精靈要求內參 RMS ≤1 px；仍須檢查角點是否對、棋盤是否平整及樣本是否多樣。
3. 換下一台。共用的 CF 已用相同鏡頭／設定完成後可重用內參；左右兩台不同 CS 必須分別做。
4. 已有照片時，開 `calib.py`，校正方法選「讀取照片資料夾」，填照片所屬相機序號後選資料夾；每次只讀一台相機的資料夾。用 `calib.py` 即時拍攝時，照片與結果存在 `Db/Calibration/Intrinsics/Intrinsic_<日期>/`（照片在 `Right_CF|Right_CS|Left_CF|Left_CS/<序號>_<日期>_<隨機碼>/`，每次拍攝一個資料夾）。

相機位置改變通常重做外參；換鏡頭、對焦／變焦、解析度、裁切或縮放改變，需先重做或提供相符的內參。

### 3. 使用木框前：先量兩個面的實際關係

圖上的數值依已確認的 **cm** 換成程式使用的 **mm**。以下採用補上厚度後的新圖：正面上緣統一為 23.2 cm，側面 X＝36.3 cm、Z＝−10.6／−33.8 cm（往正面板後方，2026-12-25 更正），**已含 3 mm 厚度，不再加一次**。

| 實體點 | X (mm) | Y (mm) | Z (mm) |
|---|---:|---:|---:|
| F1 | 0 | 232 | 0 |
| F2 | 232 | 232 | 0 |
| F3 | 232 | 0 | 0 |
| F4（原點） | 0 | 0 | 0 |
| S1 | 363 | 232 | −106 |
| S2 | 363 | 232 | −338 |
| S3 | 363 | 0 | −338 |
| S4 | 363 | 0 | −106 |

使用者確認以圖案為準：**DICT_4X4_50，正面 ID 0、側面 ID 1**。上表是 ArUco **黑色外框四角**，每塊黑色標記外框邊長 232 mm，不含外部白邊／紙張。正面 ID 0、側面 ID 1 都相對標準圖案逆時針轉 90°。外圍保留至少約 3 cm 的白色留白，避免黑邊與木框或背景連成一片；程式會檢查黑框外是否有清楚的白邊，沒有就不自動填點。

程式以解碼後的固定角點順序對應：ID 0 的標準左上、右上、右下、左下 → **F4、F1、F2、F3**；ID 1 → **S4、S1、S2、S3**。木框整體旋轉不改 ID；不要重新旋轉板子在木框上的安裝方向。請核對角點疊圖，不能改點紙張或木框外角。

**兩個面不是 90°：目前這個木框由照片量得約 87°，已是預設值，沒有改裝就可以跳過這一步。** 要重量時，用一台已完成內參的相機，拍 12–20 張木框照片，每張都同時看清八個點。 程式下限為 5 張；改變木框姿態、傾斜與距離，不能用幾乎一樣的連拍湊數。這一步可在架設正式雙機前完成；保持木框剛性、鏡頭設定與內參一致。木框若重新拆裝、鬆動或變形，就重做。

```powershell
python -m Src.calibration.calibrate_wood_frame_geometry
```

在視窗選擇相機序號對應的內參、匯入照片，程式會在背景自動辨識八角。逐張核對疊圖；偵測失敗時可補拍、手動標記或按「重新偵測本張 ArUco」。再計算並儲存木框 `target.json` 與工作階段。程式固定正面量測點，估計側面相對正面的旋轉和平移，保留側面自身實測尺寸；不強迫兩面垂直。請檢查結果角度、各張重投影誤差與診斷。

厚度與點位更新後，請建立新工作階段重新校正幾何；不要載入先前尺寸的 `target.json`。舊工作階段仍保留原本座標，沒有 ArUco 對應的舊檔維持手動標記，不會偷偷套用新點位。

這個形狀校正視窗負責匯入與標記。拍攝可用 SpinView 選定同一相機，以自由取像模式逐張保存 PNG／BMP；影像尺寸、鏡頭、對焦與內參一致，不縮放、不旋轉、不裁切。每次移動木框並停穩再保存，拍完關閉 SpinView 後再使用其他相機工具。

重新計算已保存的標記可用：

```powershell
python -m Src.calibration.calibrate_wood_frame_geometry --session "D:/校正/木框/geometry_session.json" --output "D:/校正/木框/target.json"
```

只有「CF 看正面四點、CS 看側面四點」的照片，且雙機外參也未知，不能獨立判定到底是木框角度錯還是相機外參錯。形狀校正必須取得上述**單張同時看到兩面的照片**。完成後，在木框 PnP 視窗載入修正後的 `target.json`。

### 4. 外參：每組左右投相機分別完成，選一種主要方法

以下照片拍攝期間，**兩台相機和鏡頭設定全程固定**；只移動道具。每組照片中道具先停穩，兩張必須是同一時刻／同一姿態。匯入資料放 `cf/`、`cs/` 子資料夾，成對檔名相同。左右投使用不同相機時，資料及輸出另存到 `right/`、`left/`，不可互相覆蓋。

| 方法 | 開哪個程式 | 用什麼 | 現場拍攝數量 | 結果／限制 |
|---|---|---|---|---|
| 木框 PnP | 校正中心「木框 PnP」；`python Src/calibration/calibrate.py --wood-frame` | 木框（夾角預設 87°） | **15 組不同傾斜角度＝30 張**（至少 5 組，每組換 20–30°），另加下節固定原點的 3 組；也可以改成手動錄影：擺好停 1 秒、換角度再停 1 秒 | `wood_frame/<日期>_CF…_CS…/stereo.json`，有毫米尺度，算完會檢查是否符合現場 |
| 雙棒八球 8-point | 校正中心「雙棒八球 8-point」；`python Src/calibration/calibrate.py --two-rods` | A/B 兩棒各四球、已知球心間距 | **20–30 組＝40–60 張**；程式至少 15 組確認且不同姿態 | `two_rods/stereo.json`，有毫米尺度，仍須另定場地原點與軸 |
| 棋盤格 PnP | 校正中心「棋盤格 PnP／8Points」；或下方命令 | 相同 8 × 7、100 mm 棋盤，兩台都看得到全部角點 | **20–30 組＝40–60 張**，變換位置、傾斜與深度 | `chessboard/.../pnp/stereo.json`，棋盤格距提供毫米尺度 |
| 棋盤格 8-point | 同上，方法選「8Points」或「兩種都算」 | 同一棋盤及同一批配對照片 | **20–30 組＝40–60 張**，必須分布於不同深度；可與 PnP 共用照片 | `chessboard/.../8point/stereo.json`；單一位置的平面照片不足以穩定求解 |
| 六球校正桿／F | 校正中心「校正桿手點」；`python Src/calibration/calibrate.py`，勾沿用內參 | 六球校正桿，左右每張各點相同順序 6 個球心 | **10–15 組＝20–30 張**；程式至少 4 組 | `extrinsic/fundamental.json`；F 沒有實尺尺度。舊 `03_3d.py` 用已知 340 mm 球距做尺度檢查 |
| RoMa／F（研究中） | 校正中心「RoMa」→加入當天錄影資料夾→開始計算 | 同步錄影，有共同可見的場景紋理與深度變化；不需外參道具 | 建議 **3–5 球雙機錄影**，預設每球取 0、30、60 幀，共 **9–15 組畫面＝18–30 張影格** | 程式至少需一球有可用匹配，3 球以上才做留一球檢查；仍需內參，F 本身無毫米尺度 |

棋盤格離線內參至少需要每台 6 張有效照片；雙機外參經排除後至少需 3 組訓練＋1 組保留，8-point 還需足夠非平面分布與三組可三角化棋盤來求尺度。這些是計算下限，現場仍按上表 20–30 組拍攝，避免剔除後不足。

#### 木框與雙棒的標記要點

木框：核對夾角 → 選 CF／CS 內參 → 拍照、匯入照片或匯入手動錄影 → 自動偵測 CF 的 ID 0、CS 的 ID 1 → 核對 F1–F4／S1–S4 疊圖 → 加入投球骨架（有的話）→ 計算 → 看檢查表是否符合現場 → 儲存。可按「自動補齊全部 ArUco」處理空白標記，已有手動標記不會被自動覆寫；要重抓目前組別才按「重新偵測本組 ArUco」。找不到指定 ID 或同 ID 重複出現時會提示，不使用另一面代替。編號綁定實體點，木框旋轉後不能按畫面左上角重新編號。

雙棒：每根四球，球直徑 50 mm。A 棒相鄰球心距為 **200、120、180 mm**，B 棒為 **100、140、210 mm**。不要加球半徑。自動找球後，逐組確認 A/B 與上下順序，再按「確認本組兩視角球號」。兩棒要分散、改變前後深度及傾斜，避免重疊；兩棒之間不要求固定距離。

#### 棋盤格指令範例

以下示範右投；左投用獨立的 `left` 資料與輸出目錄再跑一次。第一步只算內參，第二步只算外參；也可用 `--images` 指定另一批外參同步照片。

```powershell
python Src/calibration/chessboard_cross/calibrate_chessboard.py --input "D:/校正/right/chessboard" --output "Db/Calibration/right/chessboard" --pattern 8 7 --square-mm 100
python Src/calibration/chessboard_cross/calibrate_chessboard_extrinsic.py --calibration "Db/Calibration/right/chessboard" --method both
```

舊的 7 × 7 棋盤資料必須明確傳 `--pattern 7 7`，不能套新預設重新偵測。

### 5. 最後確定場地坐標系：固定木框拍 3 組，再另拍 5 組檢查尺度

**內參決定成像方式，雙機外參決定相機彼此的姿態，已知長度提供尺度；場地原點與方向需要另外指定。** 每次手持木框換位置，木框座標也跟著移動，所以不能把任意最佳照片的原點當成投手丘固定原點。

#### A. 取得數值化的場地座標變換

1. 在地面用膠帶標出可重現的原點 O，以及 +X、+Z 方向，並記錄相對投手板／本壘板的實測位置。按照本次圖示，**木框 F4 是 O，F4→F3 是 +X，F4→F1 是 +Y（向上）**。用水平儀／鉛垂線核對垂直與水平；+Z 朝正面相機，依同一右手座標約定標記，不能因木框側面歪斜就把側面直接當正交軸。
2. 將已校正形狀的木框放在這個基準位置，固定不動。**在前述 15 組變換姿態的同一木框工作階段，最後再拍 3 組同步照片，共 6 張**。記下這三組 ID；相機仍維持完全不動。
3. 標完最後三組，在其中一組清晰的固定基準照片勾選「以本組木框位置設定場地原點／XYZ」，再計算。其餘不同姿態照片用於排除平面多解並檢查雙機外參；參考組要通過品質檢查。
4. 匯出 `stereo.json`，確認 `world.source_pair_id` 是所指定的基準照片。`world.cameras.cf/cs.T_world_from_camera_mm` 即相機座標轉到此木框／場地基準的變換；保留基準照片、木框擺位照片與地面標記尺寸。

若主要外參採雙棒、棋盤格或 RoMa，仍可另外完成這套木框基準校正作為獨立的 PnP 結果。不能只把另一份檔案的 world 欄位貼到原外參檔，就宣稱兩套估計已共同校正；使用同一份內外參及其對應變換。

**目前主程式 3D 檢視仍以側面相機座標顯示；保存世界外參不代表 UI 已自動換成場地座標。** 需要數值轉換時，用同一份木框校正檔的 CS 變換：

```python
import numpy as np
from Src.calibration.wood_frame import load_wood_frame_rig

rig = load_wood_frame_rig("Db/Calibration/right/wood_frame/stereo.json")
T = np.asarray(rig["world"]["cameras"]["cs"]["T_world_from_camera_mm"])
# points_cs_mm 是由這份校正重建的 N×3 側面相機座標，單位必須為 mm。
points_world_mm = points_cs_mm @ T[:3, :3].T + T[:3, 3]
```

主程式的公制 3D 骨架使用公尺；取出這類座標時先乘 1000，轉成上例所需的毫米。不要把公尺座標直接與毫米平移量相加。

左右投若要比較同一場地座標，兩套相機都要拍到**同一實體基準擺位**，保留相同原點、軸向與尺寸。換側面相機後不要改原點定義。

#### B. 保存看得懂的原點、軸與尺度照片

開校正中心「手動座標標註」，或：

```powershell
python Src/calibration/calibrate.py --manual-coordinates
```

使用上面固定基準的 1 組照片（2 張），每個視角標 O、+X、+Y、+Z。若軸端點不容易辨識，放置有明確端點的水平尺與鉛垂線後再補拍 1 組。另拍 1 組已量好長度的尺／兩端點，填真實長度並匯出 `manual_coordinates.json`；同張照片看得清時可重用。

這份 JSON 保存人工影像標記及局部像素比例，不能單靠它求完整 3D 外參，也不會自動改寫主程式 3D 座標。完整三維變換使用 A 步驟的外參。

#### C. 獨立檢查：另拍 5 組，共 10 張

把有兩個清晰端點的剛性尺／已量測球心距離的棒放在投球實際活動區，選 **5 個不同位置／深度／方向**，每個位置拍 1 組同步照片。包括投手起始位置、落腳區與較高位置；實際長度先用尺量好。

這 5 組**不要加入內參、外參或木框形狀擬合**。使用同一校正三角化端點，比較三維距離與實尺；另核對 +X／+Y／+Z 的正負方向、原點位置及重投影。保存每組照片、標記、真值、重建值與誤差。程式的低 RMS 或保留組表現不能取代這一步，也不要調整校正值去迎合預期的投球跨步長度。

### 6. 左右投設定與試錄

校正結果分開保存；每份檔案都記錄相機序號、左右投、鏡頭、日期與場地。在 `main.py` 的「相機設定」→「場地與左右投相機」，選場地、校正日期與投球手別，從下拉選單選偵測到的 CF／CS 序號（或直接輸入）後儲存；「設定狀態」顯示右投、左投是否都已設定。校正中心直接沿用這裡的場地、日期、手別與序號。外參不再手動指定檔案：依手別的序號自動找最新的日期外參。側面距離也已從介面移除；之前存過的距離仍保留並用於 2D 公分換算，沒有時 2D 不換算公分。同一組兩個角色不能使用同一序號；兩組之間可以共用 CF。

設定寫入 `Db/Calibration/<場地>/pitch_camera_profiles.json`；棋盤格、木框、雙棒的外參都依資料夾名稱 `<日期>_CF<序號>_CS<序號>`（同一天第二次以後加 `_2`、`_3`）找，不必指定。序號空白的手別會先填入偵測到的前兩台，但 USB 枚舉順序不代表正面／側面，請核對畫面後再儲存。用「2D 相機」拍的校正照片會分到 `Db/Record/Calibrate_Picture/right/` 或 `left/`。

完成後開 `python Src/UI_Control/main.py`：先選右投，確認 2D 相機預覽／2D 投球分頁確實接到右投的 CF／CS；再切左投，同樣核對。左右投選擇會同步至 2D／3D 設定，已連接的相機會重新連接對應組別，錄影中先停止再切。兩邊各錄 1 段測試，開始前核對投手方向；新錄影的 `recording_context.json` 保存方向與相機角色，並保存適用校正快照。3D 回放優先依該筆錄影的方向及快照，不能用目前選到的另一組相機覆蓋錄影資訊。

最後備份：所有原始校正照片、工作階段 JSON、各序號內參、左右投外參、木框 `target.json`、基準照片、座標標記與獨立尺度檢查。`Db/` 不進 git，需另行備份。

## 10. 校正是否符合現場、3D 分頁怎麼選校正檔

> 2026-12-25 加入。重投影誤差小只代表角點彼此一致，不代表相機真的在那個位置；而且**相機一被碰到，外參就失效**（2026-12-10 當天就轉了一次、搬了一次，都沒有人發現）。

### 3D 分頁自動選校正

「校正設定」的「可用校正」列出這一球場地（`Db/Calibration/<場地>/`）、這兩台相機序號的棋盤格、木框、雙棒外參，新的在前，同一天棋盤格優先；同一天做了好幾次的標「（第 2 次）」。預設「自動」：逐一比對這一球的背景與校正當時的畫面（`reference_cf.jpg`、`reference_cs.jpg`），結果分四種：

| 狀態 | 意思 | 處理 |
|---|---|---|
| 相機位置相符 | 背景移動不到 3 px | 直接使用 |
| 相機轉動過，已修正 | 只在腳架上轉動，遠近背景一起移動 | 用背景算出轉動量修正，存成該球資料夾的 `calibration_<方法>_turned.json` |
| 相機位置不同 | 遠近背景移動不一致，相機被搬過 | 不使用 |
| 無法確認位置 | 沒有存當時的畫面，或畫面太暗、模糊 | 自動不使用，可自己選 |

都不符合時不計算 3D，並說明原因；不會拿不對的校正算出錯的數字。沒有記錄相機序號的舊投球仍用內建的舊設備參數（F 矩陣）。

**同一天校正好幾次**：相機一天可能動好幾次，所以每次校正各有自己的資料夾和畫面。

- 資料夾已經有別次的校正時存到 `…_2`、`…_3`；同一個工作階段或同一批照片重算，才會更新原來的檔案。儲存視窗會直接開在這個資料夾，照預設按「存檔」就對。
- 儲存失敗時（檔案被占用、磁碟滿了），原本的校正檔和畫面都會保留。
- 存成別的檔名時，畫面也跟著檔名（`stereo_b.json` → `stereo_b_cf.jpg`、`stereo_b_cs.jpg`）。自動清單只讀 `stereo.json`。
- 錄影時存進該球資料夾的校正（`calibration_pnp.json`）會連同畫面一起複製（`calibration_pnp_cf.jpg`、`calibration_pnp_cs.jpg`），之後重新校正也不會對到新的畫面。更早的投球沒有這兩張，只有原本的校正檔內容沒變時才拿它的畫面比對。

### 檢查校正與現場

3D 分頁分析完會自動檢查，按「檢查校正與現場」看整張表；木框視窗的結果頁與棋盤格外參的摘要也用同一套規則（`environment_check.py`）。

| 項目 | 合理範圍 | 對不上時通常是 |
|---|---|---|
| 相機位置 | 和校正當時相同，或只有轉動且已修正 | 相機被碰過 |
| 兩台相機相距 | 1–60 m，請用捲尺核對 | 內參焦距錯、棋盤格尺寸填錯 |
| 兩台相機夾角 | 40°–140° | 左右照片球號或角點順序不同 |
| 木框直立（只有一種木框姿態、而且傾斜超過 5° 時才列出） | 和兩台相機的水平相差 5° 以內 | 木框沒放正，可能選到錯的那組解；畫面裡的柱子也一樣歪時，則是相機歪了 |
| 鏡頭離地高度（木框外參才有） | 0.3–3.5 m | 平面標記選到錯的那組解，或木框沒放正 |
| 兩台骨架對應誤差 | ≤ 12 px（人體本身約 5–9 px） | 相機移動過、兩支影片不同步 |
| 腳離地面 | ±120 mm；投手在投手丘上、木框在平地時約差 250 mm | 高度或距離不對 |
| 站直時頭頂到腳底 | 1.45–2.10 m，請和投手身高核對 | 尺寸不對 |
| 大腿、小腿、上臂左右長度 | 相差 ≤ 10 %，且在成人範圍 | 夾角不對、左右腳認錯 |

結果有三種：✔ 符合、✘ 不符合、– 只供參考。高度和腳的位置要靠木框直立才知道地面在哪裡，所以看不出哪一組木框是直立的，或超出範圍但可能是木框歪 3°、投手丘造成的，都標「–」並說明原因，不算不符合；這時結論會寫「但…無法確定，請看檢查表的說明」。

**這套檢查看不出來的事**：只有一個木框姿態時的 2–4° 夾角誤差、投球區以外的精度，以及兩台相機是否真的同時曝光。要當成量測結果使用，仍要做第 9 節的獨立實尺檢查。
