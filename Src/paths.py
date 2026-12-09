"""Stable resource paths, independent of the launcher or working directory."""
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
UI_DIR = SRC_DIR / "UI_Control"
DB_DIR = ROOT_DIR / "Db"
# Db 底下的資料分類：Record 只放投球；其他輸出各自一個資料夾
RECORD_DIR = DB_DIR / "Record"                          # 每球錄影：<場地代碼>/<日期>/<選手英文名>/<日期_時分>_P<球號>（不明選手：UnNamed）
OLD_RECORD_DIR = ROOT_DIR / "Db_old" / "Record"         # 改版前的錄影（唯讀參考，回放清單仍可點選）
MANUAL_RECORD_DIR = DB_DIR / "ManualRecord"             # 「2D 相機」分頁手動錄影：<日期_時分秒>/
CALIB_PHOTO_DIR = DB_DIR / "Calibration" / "photos"     # 舊位置；「2D 相機」拍照現在存到 Calibration/<場地>/photos/
RAPSODO_DATA_DIR = DB_DIR / "Rapsodo"                   # Rapsodo 平板擷取與 OCR 輸出
CAMERA_CONFIG_DIR = SRC_DIR / "cameras" / "config"
RAPSODO_DIR = SRC_DIR / "rapsodo"
