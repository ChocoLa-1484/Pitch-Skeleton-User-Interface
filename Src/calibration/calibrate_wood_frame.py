"""Guided wooden-frame stereo PnP calibration (Python 3.8 / PyQt5)."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import copy
import json
import re
import time
from datetime import datetime

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QKeySequence
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QAbstractItemView, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QProgressDialog, QPushButton, QScrollArea, QShortcut, QSpinBox, QSplitter,
    QStackedWidget, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

from Src.UI_Control.widgets.appearance import ask_save_path, fit_to_screen
from Src.calibration import calib_store
from Src.calibration.calibration_workflow import (
    save_json, validate_intrinsic, validate_roles,
)
from Src.calibration.wood_frame import (
    JOINT_FIT_PAIRS, MEASURED_FACES_ANGLE_DEG, corrected_points, faces_angle, fit_frame_pairs,
    keep_old_session, outdated_target, save_wood_frame_rig, validate_target, wood_frame_target,
)
from Src.calibration.calibrate import CaptureWorker, Job, write_image
from Src.calibration.calibrate_manual_coordinates import AnnotationCanvas
from Src.calibration.calibration_import import PairImportWorker, remove_staged_images
from Src.calibration.camera_position import save_with_pictures
from Src.calibration.environment_check import check_environment, join_matches, skeleton_matches, verdict
from Src.UI_Control.widgets.environment_table import EnvironmentTable
from Src.calibration.frame_recording import recording_videos, stage_recording
from Src.calibration.wood_frame_aruco import detect_frame_markers, marker_config


ROLES = ("cf", "cs")
POINT_IDS = {"cf": ["F1", "F2", "F3", "F4"], "cs": ["S1", "S2", "S3", "S4"]}
MEASURED_SOURCE = "重新實測座標（圖上 cm 換算為 mm）"
# Tilts decide how well the angle between the cameras comes out; moving the frame
# without turning it adds almost nothing.
GUIDANCE = (
    "中央位置：木框站直、完整入鏡，兩面標記都要清楚。",
    "木框向左轉約 20–30°，兩面都還看得見。",
    "木框向右轉約 20–30°，兩面都還看得見。",
    "木框往前傾約 20–30°，扶穩再拍。",
    "木框往後傾約 20–30°，扶穩再拍。",
    "木框向左側倒約 20–30°（像時鐘指針轉動）。",
    "木框向右側倒約 20–30°。",
    "前傾加左轉，四點不要重疊。",
    "前傾加右轉，四點不要重疊。",
    "後傾加左轉，四點不要重疊。",
    "後傾加右轉，四點不要重疊。",
    "移到投手板附近再換一個傾斜角度。",
    "移到前腳落地處附近再換一個傾斜角度。",
    "提高木框並傾斜，避免標記貼近畫面邊界。",
    "回到測量區域中央站直，最後確認兩台相機都沒有移動。",
)


def qimage_from_bgr(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                  QImage.Format_RGB888).copy()


def read_image(path):
    # AnnotationCanvas uses unrotated source pixels. Ignore JPEG EXIF orientation
    # here too, including 180-degree rotations which keep width/height unchanged.
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("無法讀取影像：" + str(path))
    return image


def load_intrinsic_choices(path):
    """Accept both serial-indexed intrinsics and the existing chessboard file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("內參 JSON 必須為物件格式。")
    if data.get("schema") == "chessboard_intrinsics_v1":
        entries = data["cameras"]
    else:
        entries = data
    if not isinstance(entries, dict):
        raise ValueError("內參 cameras 必須為物件格式。")
    result = {}
    for key, entry in entries.items():
        if isinstance(entry, dict) and "intrinsic_matrix" in entry:
            try:
                validate_intrinsic(entry)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("內參 {} 格式無效：{}".format(key, exc)) from exc
            result[str(key)] = entry
    if not result:
        raise ValueError("檔案中沒有可用的相機內參。")
    return result


class WoodFrameWindow(QMainWindow):
    point_ids = POINT_IDS
    session_schema = "wood_frame_session_v1"
    session_suffix = "_wood_frame"
    minimum_pairs = 1       # from JOINT_FIT_PAIRS tilted poses on, all are fitted together
    maximum_pairs = 30
    import_text = "匯入照片（cf／cs）或錄影資料夾…"

    def target_definition(self):
        return copy.deepcopy(self.selected_target)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("木框 PnP 外參校正")
        fit_to_screen(self, 1280, 860)
        self.session = None
        self.pairs = []
        self.cameras = {}
        self.roles = ()
        self.capture = None
        self.after_capture = None
        self.job = None
        self.result = None
        self.last_capture_time = None
        self.last_preview_time = None
        self.import_dialog = None
        self.close_after_import = False
        self.capture_error = None
        self.index = 0
        self.phase = "setup"
        self.entries = {}
        self.selected_target = wood_frame_target(MEASURED_FACES_ANGLE_DEG)
        self.target_source = MEASURED_SOURCE
        self.world_pair_id = None
        self.skeleton_folders = []      # pitches recorded with the cameras in this position
        self.intrinsic_source = str(Path(calib_store.latest_intrinsics_json()))
        self._build_ui()
        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self.update_preview)
        self.preview_timer.start(100)
        self.shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        self.shortcut.activated.connect(self.capture_pair)
        self._load_defaults()

    @staticmethod
    def button(text, callback, layout):
        button = QPushButton(text)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        title = QLabel("木框外參校正")
        title.setStyleSheet("font-size: 23px; font-weight: 600;")
        self.title_label = title
        self.steps = QLabel("1 設定內參  →  2 拍攝約 15 組，或匯入錄影  →  3 核對自動辨識角點  →  4 檢查是否符合現場並儲存")
        self.steps.setWordWrap(True)
        heading = QHBoxLayout()
        heading.setSpacing(18)
        heading.addWidget(title)
        heading.addWidget(self.steps, 1)
        layout.addLayout(heading)
        self.instruction = QLabel()
        self.instruction.setWordWrap(True)
        self.instruction.setStyleSheet("background:#eaf2fb; color:#15334e; padding:8px 12px;")
        layout.addWidget(self.instruction)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        setup = QWidget()
        form = self.setup_form = QVBoxLayout(setup)
        geometry = QLabel()
        geometry.setWordWrap(True)
        self.geometry_label = geometry
        form.addWidget(geometry)
        self.faces_angle = QDoubleSpinBox()
        self.faces_angle.setRange(60., 120.)
        self.faces_angle.setDecimals(1)
        self.faces_angle.setSingleStep(.5)
        self.faces_angle.setSuffix("°")
        self.faces_angle.setValue(MEASURED_FACES_ANGLE_DEG)
        self.faces_angle.valueChanged.connect(self.use_measured_target)
        if self.session_schema == "wood_frame_session_v1":
            self.update_target_label()
            angle_row = QHBoxLayout()
            angle_row.addWidget(QLabel("木框兩面夾角"))
            angle_row.addWidget(self.faces_angle)
            angle_note = QLabel("照片量出約 87°。{} 組以上不同傾斜角度會自動算出實際夾角；組數較少時直接用這個值，"
                                "差 1° 相機夾角就差 1°。".format(JOINT_FIT_PAIRS))
            angle_note.setWordWrap(True)
            angle_row.addWidget(angle_note, 1)
            form.addLayout(angle_row)
            target_actions = QHBoxLayout()
            self.button("載入木框幾何 JSON…", self.choose_target, target_actions)
            self.button("使用重新實測座標", self.use_measured_target, target_actions)
            self.button("開啟木框幾何／夾角校正", self.open_geometry, target_actions)
            form.addLayout(target_actions)
        choices = QGroupBox("使用已校正的內參")
        fields = QFormLayout(choices)
        self.intrinsic_label = QLabel()
        self.intrinsic_label.setWordWrap(True)
        fields.addRow(self.intrinsic_label)
        self.combos = {}
        self.serials = {}
        from PyQt5.QtWidgets import QLineEdit
        for role, title in zip(ROLES, ("正面 CF", "側面 CS")):
            combo = QComboBox()
            self.combos[role] = combo
            fields.addRow(title + " 內參", combo)
            serial = QLineEdit()
            serial.setPlaceholderText("實體相機序號（即時拍攝必填）")
            self.serials[role] = serial
            fields.addRow(title + " 序號", serial)
            combo.currentTextChanged.connect(
                lambda key, r=role: self.serials[r].setText(self._serial_of(key)))
        self.target_count = QSpinBox()
        self.target_count.setRange(1, 30)
        self.target_count.setValue(15)
        fields.addRow("目標雙機組數", self.target_count)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.1, 10)
        self.threshold.setValue(3)
        self.threshold.setSuffix(" px")
        fields.addRow("單張重投影 RMS 上限", self.threshold)
        form.addWidget(choices)
        setup_actions = QHBoxLayout()
        self.button("選擇內參 JSON…", self.choose_intrinsics, setup_actions)
        self.button("載入未完成的工作階段…", self.resume_session, setup_actions)
        self.button("開始木框校正", self.start_session, setup_actions)
        form.addLayout(setup_actions)
        note = QLabel("先用 calib.py 完成兩台內參。拍外參時保持相機位置、焦距、解析度及裁切不變；相機只要轉動過就要重拍。\n"
                      "每一組是同一木框姿態的正面＋側面照片；即時拍攝需接 GPIO 同步線。\n"
                      "也可以用主程式「相機設定」的手動錄影：木框擺好停 1 秒、換角度再停 1 秒，之後匯入錄影資料夾。")
        note.setWordWrap(True)
        form.addWidget(note)
        form.addStretch()
        self.setup_page = QScrollArea()   # all settings are taller than a laptop screen
        self.setup_page.setWidgetResizable(True)
        self.setup_page.setFrameShape(QScrollArea.NoFrame)
        self.setup_page.setWidget(setup)
        self.pages.addWidget(self.setup_page)

        pair_page = QWidget()
        self.pair_page = pair_page
        pair_layout = QVBoxLayout(pair_page)
        row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(260)
        row.addWidget(self.progress, 1)
        self.pair_label = QLabel()
        self.pair_label.setWordWrap(True)
        row.addWidget(self.pair_label, 3)
        pair_layout.addLayout(row)
        splitter = QSplitter(Qt.Horizontal)
        self.views, self.point_combos = {}, {}
        for role, title in zip(ROLES, ("正面 CF · F1 → F4", "側面 CS · S1 → S4")):
            pane = QWidget()
            col = QVBoxLayout(pane)
            col.setContentsMargins(0, 0, 0, 0)
            col.addWidget(QLabel(title))
            view = AnnotationCanvas()
            self.views[role] = view
            view.clicked.connect(lambda x, y, r=role: self.mark_point(r, x, y))
            col.addWidget(view, 1)
            row = QHBoxLayout()
            combo = QComboBox()
            combo.addItems(self.point_ids[role])
            self.point_combos[role] = combo
            row.addWidget(QLabel("目前標記"))
            row.addWidget(combo)
            self.button("撤銷一點", lambda checked=False, r=role: self.undo_point(r), row)
            self.button("符合視窗", view.fit_image, row)
            col.addLayout(row)
            splitter.addWidget(pane)
        pair_layout.addWidget(splitter, 1)
        self.capture_bar = QWidget()
        row = QHBoxLayout(self.capture_bar)
        row.setContentsMargins(0, 0, 0, 0)
        self.connect_button = self.button("連接雙相機", self.connect_pair, row)
        self.shot_button = self.button("拍攝一組（空白鍵）", self.capture_pair, row)
        self.shot_button.setEnabled(False)
        self.stop_button = self.button("停止相機", lambda: self.stop_capture(), row)
        self.import_button = self.button(self.import_text, self.import_pairs, row)
        self.annotate_button = self.button("完成拍攝，開始標記", self.begin_annotation, row)
        pair_layout.addWidget(self.capture_bar)
        self.annotation_bar = QWidget()
        row = QHBoxLayout(self.annotation_bar)
        row.setContentsMargins(0, 0, 0, 0)
        self.include_pair = QCheckBox("採用這組（取消可略過誤拍）")
        self.include_pair.setChecked(True)
        self.include_pair.toggled.connect(self.set_pair_included)
        row.addWidget(self.include_pair)
        self.world_reference = QCheckBox("以本組木框位置設定場地原點／XYZ")
        self.world_reference.toggled.connect(self.set_world_reference)
        self.world_reference.setVisible(self.session_schema == "wood_frame_session_v1")
        row.addWidget(self.world_reference)
        self.previous_button = self.button("上一組", lambda: self.move_pair(-1), row)
        self.next_button = self.button("下一組", lambda: self.move_pair(1), row)
        self.button("返回拍攝／補拍", self.return_to_capture, row)
        self.calculate_button = self.button("計算並比較所有組", self.calculate, row)
        pair_layout.addWidget(self.annotation_bar)
        self.annotation_bar.hide()
        self.aruco_bar = QWidget()
        aruco_actions = QHBoxLayout(self.aruco_bar)
        aruco_actions.setContentsMargins(0, 0, 0, 0)
        self.button("重新偵測本組 ArUco", lambda: self.detect_aruco_pairs([self.index], overwrite=True), aruco_actions)
        self.button("自動補齊全部 ArUco", lambda: self.detect_aruco_pairs(list(range(len(self.pairs)))), aruco_actions)
        self.skeleton_button = self.button("加入投球骨架…", self.add_skeleton_folder, aruco_actions)
        self.skeleton_button.setToolTip("選一球在相機目前位置錄的投球資料夾（已在 3D 分頁分析過）。\n"
                                        "用來檢查外參是否符合現場；木框姿態少時也用來修正正面相機的高度。")
        self.skeleton_label = QLabel()
        aruco_actions.addWidget(self.skeleton_label, 1)
        pair_layout.addWidget(self.aruco_bar)
        self.aruco_bar.hide()
        self.pages.addWidget(pair_page)

        result_page = QWidget()
        result_layout = QVBoxLayout(result_page)
        self.result_summary = QLabel()
        self.result_summary.setWordWrap(True)
        self.result_summary.setStyleSheet("font-size:16px; padding:10px;")
        result_layout.addWidget(self.result_summary)
        self.result_table = QTableWidget(0, 6)
        self.result_table.setHorizontalHeaderLabels(
            ["組別", "結果", "正面 RMS (px)", "側面 RMS (px)", "跨組誤差 (px)", "說明"])
        self.result_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.result_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.result_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        tables = QSplitter(Qt.Horizontal)
        tables.addWidget(self.result_table)
        self.environment_table = EnvironmentTable()
        self.environment_table.setVisible(self.session_schema == "wood_frame_session_v1")
        tables.addWidget(self.environment_table)
        tables.setSizes([520, 700])
        result_layout.addWidget(tables, 1)
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(115)
        result_layout.addWidget(self.result_text)
        row = QHBoxLayout()
        self.button("檢視最佳組照片", self.show_best_pair, row)
        self.button("返回標記／修正", self.begin_annotation, row)
        self.button("儲存外參…", self.export_result, row)
        self.button("開啟手動原點／XYZ／尺度 UI", self.open_manual, row)
        result_layout.addLayout(row)
        self.pages.addWidget(result_page)
        self.result_page = result_page
        bottom = QHBoxLayout()
        self.status = QLabel("準備設定。")
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, 1)
        self.reset_button = self.button("新工作階段", self.reset, bottom)
        layout.addLayout(bottom)
        self.set_setup()

    def set_setup(self):
        self.phase = "setup"
        self.pages.setCurrentWidget(self.setup_page)
        self.instruction.setText("選擇正面與側面內參後開始。木框停在一個姿態只能算出相機位置，兩台相機的夾角可能差 2–4°；"
                                 "拍 {} 組以上、每組換 20–30° 的傾斜角度才準。".format(JOINT_FIT_PAIRS))

    def validate_wood_target(self, target):
        ids, _ = validate_target(target)
        if (set(ids) != set(POINT_IDS["cf"] + POINT_IDS["cs"])
                or target.get("view_point_ids") != POINT_IDS):
            raise ValueError("木框需包含 F1–F4、S1–S4，且 cf 使用 F 點、cs 使用 S 點。")
        if "aruco" in target:
            marker_config(target)

    def update_target_label(self):
        points = {p["id"]: p["xyz_mm"] for p in self.selected_target["points"]}
        lines = ["木框座標（mm）：" + self.target_source]
        for role, title in (("cf", "正面"), ("cs", "側面")):
            lines.append(title + "：" + " → ".join(
                "{} ({})".format(key, ",".join("{:g}".format(v) for v in points[key]))
                for key in POINT_IDS[role]))
        lines.append("兩面夾角 {:.1f}°。各面從自己的相機看：1 左上、2 右上、3 右下、4 左下；厚度已包含在內。".format(
            faces_angle(self.selected_target)))
        if "aruco" in self.selected_target:
            config = self.selected_target["aruco"]
            lines.append("自動偵測 {}：正面 ID {}、側面 ID {}；座標為黑色外框四角。".format(
                config["dictionary"], config["markers"]["cf"]["id"], config["markers"]["cs"]["id"]))
        self.geometry_label.setText("\n".join(lines))

    def choose_target(self):
        if self.phase != "setup" or self.job is not None or self.capture is not None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "選擇木框幾何 target JSON",
                                              str(Path(calib_store.CALIB_DIR) / "wood_frame"), "JSON (*.json)")
        if path:
            try:
                target = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                target = target.get("wood_frame", target)       # a finished rig also holds the frame it fitted
                self.validate_wood_target(target)
                if outdated_target(target):
                    raise ValueError("這是舊版木框座標（側面板放錯邊），算出的外參會錯，請改用「使用重新實測座標」。")
                self.selected_target, self.target_source = copy.deepcopy(target), str(path)
                self.update_target_label()
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                self.fail("無法載入木框幾何：" + str(exc))

    def use_measured_target(self, *_):
        if self.phase != "setup" or self.job is not None or self.capture is not None:
            return
        self.selected_target = wood_frame_target(self.faces_angle.value())
        self.target_source = MEASURED_SOURCE
        self.update_target_label()

    def open_geometry(self):
        from Src.calibration.calibrate_wood_frame_geometry import WoodFrameGeometryWindow
        if not hasattr(self, "geometry_window"):
            self.geometry_window = WoodFrameGeometryWindow()
        self.geometry_window.show()
        self.geometry_window.raise_()

    def fail(self, message):
        self.status.setText(message)
        QMessageBox.warning(self, "木框校正", message)

    def _load_defaults(self):
        try:
            if Path(self.intrinsic_source).exists():
                self.set_intrinsics(load_intrinsic_choices(self.intrinsic_source), self.intrinsic_source)
            saved = calib_store.load_roles() or calib_store.roles_from_intrinsics(self.entries)
            if saved:
                for role, sn in zip(ROLES, saved):
                    # Keys are <serial>[_Right]_CF; pick this camera's entry for this view if present.
                    keys = [k for k in self.entries if self._serial_of(k) == sn]
                    keys.sort(key=lambda k: not k.upper().endswith("_" + role.upper()))
                    index = self.combos[role].findText(keys[0]) if keys else -1
                    if index >= 0:
                        self.combos[role].setCurrentIndex(index)
                    self.serials[role].setText(sn)
        except (ValueError, KeyError, OSError) as exc:
            self.status.setText("尚無完整內參，請選擇內參 JSON：" + str(exc))

    def _serial_of(self, key):
        """Keys are now <serial>_Right_CF; the serial field must get the physical serial only."""
        if key in ROLES:
            return ""
        entry = self.entries.get(key) or {}
        return str(entry.get("serial_number") or key)

    def set_intrinsics(self, entries, source):
        self.entries = entries
        self.intrinsic_source = str(source)
        self.intrinsic_label.setText(str(source))
        keys = list(entries)
        for i, role in enumerate(ROLES):
            self.combos[role].clear()
            self.combos[role].addItems(keys)
            if role in keys:
                self.combos[role].setCurrentText(role)
            else:
                self.combos[role].setCurrentIndex(min(i, len(keys) - 1))

    def use_cameras(self, serials, entries):
        """Front and side camera with their intrinsics, straight from the calibration wizard."""
        named = {"{}_{}".format(sn, role.upper()): dict(entries[sn], serial_number=str(sn))
                 for role, sn in zip(ROLES, serials)}
        self.set_intrinsics(named, "校正精靈剛使用的兩台內參")
        for role, sn, key in zip(ROLES, serials, named):
            self.combos[role].setCurrentText(key)
            self.serials[role].setText(str(sn))

    def choose_intrinsics(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇內參 JSON", self.intrinsic_source, "JSON (*.json)")
        if path:
            try:
                self.set_intrinsics(load_intrinsic_choices(path), path)
            except (ValueError, KeyError, OSError) as exc:
                self.fail(str(exc))

    def start_session(self):
        try:
            keys = [self.combos[r].currentText() for r in ROLES]
            if not all(k in self.entries for k in keys) or keys[0] == keys[1]:
                raise ValueError("請分別選擇正面、側面兩組不同內參。")
            cameras = {r: copy.deepcopy(self.entries[k]) for r, k in zip(ROLES, keys)}
            for role, camera in cameras.items():
                validate_intrinsic(camera)
                serial = self.serials[role].text().strip()
                if serial:
                    stored_serial = camera.get("serial_number")
                    if stored_serial and str(stored_serial) != serial:
                        raise ValueError("所選內參序號與 {} 拍攝相機序號不符。".format(role.upper()))
                    camera["serial_number"] = serial
            # 與 calibrate.py 共用命名：<日期_時分秒>_<方法>_SN<正面>_SN<側面>
            session = Path(calib_store.new_session_dir(
                self.session_suffix.lstrip("_"), [self.serials[r].text().strip() for r in ROLES]))
            for role in ROLES:
                (session / role).mkdir(parents=True, exist_ok=True)
            self.cameras, self.session = cameras, session
            self.roles = tuple(self.serials[r].text().strip() for r in ROLES)
            self.pairs, self.result = [], None
            self.world_pair_id = None
            self.skeleton_folders = []
            self.last_capture_time = None
            self.active_target_count = self.target_count.value()
            self.active_threshold = self.threshold.value()
            self.persist()
            self.return_to_capture()
        except (ValueError, OSError) as exc:
            self.fail(str(exc))

    def persist(self):
        if self.session is None:
            return
        save_json(self.session / "session.json", {
            "schema": self.session_schema, "target": self.target_definition(),
            "target_source": self.target_source, "world_pair_id": self.world_pair_id,
            "cameras": self.cameras, "roles": list(self.roles),
            "target_count": self.active_target_count, "max_rms_px": self.active_threshold,
            "intrinsic_source": self.intrinsic_source, "pairs": self.pairs,
            "skeleton_folders": self.skeleton_folders,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        })

    def resume_session(self, path=None):
        if self.job is not None or self.capture is not None:
            return False
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "選擇工作階段 session.json",
                                                  str(Path(calib_store.CALIB_DIR) / "sessions"), "JSON (*.json)")
        if not path:
            return False
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("工作階段 JSON 必須為物件格式。")
            if data.get("schema") != self.session_schema:
                raise ValueError("工作階段格式或木框點位不符。")
            if self.session_schema == "wood_frame_session_v1":
                self.validate_wood_target(data["target"])
            elif data["target"] != self.target_definition():
                raise ValueError("工作階段格式或目標點位不符。")
            cameras = data["cameras"]
            for role in ROLES:
                validate_intrinsic(cameras[role])
            pairs = data["pairs"]
            if not isinstance(pairs, list):
                raise ValueError("工作階段 pairs 必須為陣列。")
            names = set()
            for pair in pairs:
                if not isinstance(pair, dict) or not isinstance(pair.get("excluded", False), bool):
                    raise ValueError("工作階段組別格式無效。")
                if not isinstance(pair["id"], str) or pair["id"] in names:
                    raise ValueError("工作階段含重複組別。")
                names.add(pair["id"])
                for role in ROLES:
                    if not isinstance(pair[role], dict) or not isinstance(pair[role].get("points"), dict):
                        raise ValueError("工作階段的標記 points 必須為物件。")
                    image = read_image(pair[role]["path"])
                    size = [image.shape[1], image.shape[0]]
                    if size != list(cameras[role]["image_size"]) or size != pair[role]["image_size"]:
                        raise ValueError("工作階段照片與內參尺寸不符。")
                    for key, point in pair[role]["points"].items():
                        xy = np.asarray(point, float)
                        if (key not in self.point_ids[role] or xy.shape != (2,)
                                or not np.isfinite(xy).all() or np.any(xy < 0)
                                or xy[0] >= size[0] or xy[1] >= size[1]):
                            raise ValueError("工作階段包含無效標記。")
            target_count = int(data["target_count"])
            threshold = float(data["max_rms_px"])
            if not self.minimum_pairs <= target_count <= self.maximum_pairs or not np.isfinite(threshold) or not 0.1 <= threshold <= 10:
                raise ValueError("工作階段的取樣數或誤差門檻無效。")
            roles = data["roles"]
            if not isinstance(roles, list) or len(roles) != 2 or not all(isinstance(r, str) for r in roles):
                raise ValueError("工作階段缺少相機序號欄位。")
            world_pair_id = data.get("world_pair_id")
            if (world_pair_id is not None
                    and (not isinstance(world_pair_id, str) or not any(
                        p["id"] == world_pair_id and not p.get("excluded", False) for p in pairs))):
                raise ValueError("場地原點參考組必須存在且不能略過。")
            folders = data.get("skeleton_folders", [])
            if not isinstance(folders, list) or not all(isinstance(f, str) for f in folders):
                raise ValueError("工作階段的投球骨架資料夾無效。")
            old_target = outdated_target(data["target"]) if self.session_schema == "wood_frame_session_v1" else None
            if old_target:
                keep_old_session(path)
            self.session, self.pairs, self.cameras = Path(path).parent, pairs, cameras
            self.skeleton_folders = [f for f in folders if Path(f).is_dir()]
            if self.session_schema == "wood_frame_session_v1":
                self.selected_target = copy.deepcopy(data["target"])
                self.target_source = data.get("target_source", "工作階段保存的木框幾何")
                if old_target:
                    self.correct_old_target(old_target)
                self.update_target_label()
            self.world_pair_id = world_pair_id
            self.roles = tuple(roles)
            self.active_target_count, self.active_threshold = target_count, threshold
            self.intrinsic_source = data.get("intrinsic_source", "")
            self.result, self.last_capture_time = None, None
            if self.pairs:
                self.begin_annotation()
            else:
                self.return_to_capture()
            if old_target:
                self.status.setText("這個工作階段用的是舊版木框座標（側面板放錯邊），已改成正確座標；角點會重新對應，請核對後重算。")
                self.detect_aruco_pairs(list(range(len(self.pairs))))
            return True
        except (ValueError, KeyError, TypeError, AttributeError, OSError, cv2.error) as exc:
            self.fail("無法載入工作階段：" + str(exc))
            return False

    def correct_old_target(self, version):
        """The right frame coordinates for a session saved with wrong ones."""
        self.selected_target = wood_frame_target(self.faces_angle.value())
        self.target_source = MEASURED_SOURCE
        for pair in self.pairs:
            for role in ROLES:
                detection = pair[role].get("aruco_detection") or {}
                pair[role]["points"] = corrected_points(pair[role]["points"], detection.get("points"), version)
                if detection.get("points"):
                    detection["points"] = corrected_points(detection["points"], detection["points"], version)

    def return_to_capture(self):
        if self.job is not None:
            return
        self.phase = "capture"
        self.result = None
        self.last_preview_time = None
        for view in self.views.values():
            view.clear_image()
        self.pages.setCurrentWidget(self.pair_page)
        self.capture_bar.show()
        self.annotation_bar.hide()
        self.aruco_bar.hide()
        self.update_progress()

    def update_progress(self):
        total = len(self.pairs)
        self.progress.setMaximum(max(total, self.active_target_count))
        self.progress.setValue(total)
        self.pair_label.setText("已拍攝／匯入 {} 組（目標 {} 組，每組正面＋側面各一張）".format(
            total, self.active_target_count))
        self.instruction.setText("第 {} 組提示：{}\n相機全程保持固定，木框停穩後再拍。".format(
            total + 1, GUIDANCE[total % len(GUIDANCE)]) if total < self.active_target_count else
            "已達目標組數。可繼續補拍，或按「完成拍攝，開始標記」。")
        self.status.setText("工作階段：" + str(self.session))
        self.connect_button.setEnabled(self.capture is None)
        self.import_button.setEnabled(self.capture is None)
        self.stop_button.setEnabled(self.capture is not None)
        self.annotate_button.setEnabled(bool(self.pairs))

    def connect_pair(self):
        if self.capture is not None or self.phase != "capture" or self.job is not None:
            return
        try:
            validate_roles(*self.roles)
            self.capture_error = None
            self.last_preview_time = None
            self.capture = CaptureWorker(self.roles, self)
            self.capture.failed.connect(self.capture_failed)
            self.capture.finished.connect(self.capture_stopped)
            self.capture.start()
            self.update_progress()
            self.status.setText("正在連接雙相機；請確認 GPIO 同步線與 USB 連線。")
        except (ValueError, OSError) as exc:
            self.fail(str(exc))

    def capture_failed(self, message):
        self.capture_error = message
        self.status.setText(message)

    def update_preview(self):
        if self.phase != "capture" or self.capture is None or self.after_capture is not None:
            return
        pair = self.capture.latest
        fresh = pair is not None and time.monotonic() - pair[0] < 2
        self.shot_button.setEnabled(fresh)
        if fresh and pair[0] != self.last_preview_time:
            for role, image in zip(ROLES, pair[1:]):
                self.views[role].update_preview_image(qimage_from_bgr(image))
            self.last_preview_time = pair[0]

    def stop_capture(self, callback=None):
        if self.capture is None:
            if callback:
                callback()
            return
        self.after_capture = callback
        self.capture.requestInterruption()
        self.capture_bar.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.status.setText("正在停止並釋放雙相機…")

    def capture_stopped(self):
        if self.capture is not None:
            self.capture.deleteLater()
            self.capture = None
        self.shot_button.setEnabled(False)
        self.capture_bar.setEnabled(True)
        self.reset_button.setEnabled(True)
        callback, self.after_capture = self.after_capture, None
        if self.phase == "capture":
            self.update_progress()
        if callback:
            callback()
        if self.capture_error:
            self.status.setText(self.capture_error)

    def check_size(self, role, image):
        size = [image.shape[1], image.shape[0]]
        if size != list(self.cameras[role]["image_size"]):
            raise ValueError("{} 影像尺寸 {} 與內參 {} 不符；請確認解析度及裁切。".format(
                role.upper(), size, self.cameras[role]["image_size"]))
        return size

    def capture_pair(self):
        if self.phase != "capture" or self.job is not None or not self.capture_bar.isEnabled():
            return
        try:
            snapshot = self.capture.latest if self.capture is not None else None
            if snapshot is None or time.monotonic() - snapshot[0] > 2:
                raise ValueError("尚未收到新的雙機影像，請先連接相機。")
            if snapshot[0] == self.last_capture_time:
                return
            pair_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            pair = {"id": pair_id}
            for role, image in zip(ROLES, snapshot[1:]):
                size = self.check_size(role, image)
                pair[role] = {"points": {}, "image_size": size,
                              "path": str((self.session / role / (pair_id + ".png")).resolve())}
                if self.session_schema == "wood_frame_session_v1" and "aruco" in self.selected_target:
                    detection = detect_frame_markers(image, self.target_definition(), (role,))[role]
                    pair[role].update(points=detection["points"], aruco_detection=detection)
            written = []
            try:
                for role, image in zip(ROLES, snapshot[1:]):
                    written.append(Path(pair[role]["path"]))
                    write_image(pair[role]["path"], image)
                self.pairs.append(pair)
                try:
                    self.persist()
                except Exception:
                    self.pairs.pop()
                    raise
            except Exception:
                remove_staged_images(written)
                raise
            self.last_capture_time = snapshot[0]
            self.update_progress()
            if any("aruco_detection" in pair[r] for r in ROLES):
                self.status.setText("；".join(r.upper() + "：" + pair[r]["aruco_detection"]["note"] for r in ROLES))
        except (ValueError, OSError, cv2.error) as exc:
            self.fail(str(exc))

    def import_pairs(self, folder=None):
        if self.capture is not None or self.job is not None or self.phase != "capture":
            return
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "選擇包含 cf 與 cs 照片，或 CF_／CS_ 錄影的資料夾"
                                                      if self.session_schema == "wood_frame_session_v1" else
                                                      "選擇包含 cf 與 cs 的同名成對照片資料夾")
        if not folder:
            return
        stage = None
        if self.session_schema == "wood_frame_session_v1" and "aruco" in self.selected_target:
            try:
                if recording_videos(folder):
                    target = self.target_definition()
                    stage = lambda folder, session, cameras, read, cancelled, progress: stage_recording(
                        folder, session, cameras, target, cancelled, progress)
            except (ValueError, OSError) as exc:
                self.fail(str(exc))
                return
        self.pages.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.status.setText("正在背景從錄影找出木框停住的畫面，可取消。" if stage else
                            "正在背景匯入照片，可取消；完成後才會保存工作階段。")
        self.job = PairImportWorker(folder, self.session, self.cameras, read_image, self, stage)
        self.import_dialog = QProgressDialog("準備匯入…" if stage else "準備匯入照片…", "取消匯入", 0, 0, self)
        self.import_dialog.setWindowTitle("從錄影匯入" if stage else "匯入雙機照片")
        # The main controls are disabled. Non-modal progress avoids setValue()
        # pumping nested events while the finished handler commits the import.
        self.import_dialog.setWindowModality(Qt.NonModal)
        self.import_dialog.setAutoClose(False)
        self.import_dialog.setAutoReset(False)
        self.import_dialog.canceled.connect(self.job.cancel)
        self.job.progress.connect(self.import_progress)
        self.job.finished.connect(self.import_finished)
        self.import_dialog.show()
        self.job.start()

    def import_progress(self, completed, total, name):
        if self.import_dialog is not None:
            self.import_dialog.setRange(0, total)
            self.import_dialog.setLabelText("{} {}/{}：{}".format(
                self.import_dialog.windowTitle(), completed, total, name))
            self.import_dialog.setValue(completed)

    def import_finished(self):
        job, self.job = self.job, None
        closing, self.close_after_import = self.close_after_import, False
        if self.import_dialog is not None:
            self.import_dialog.hide()
            self.import_dialog.deleteLater()
            self.import_dialog = None
        self.pages.setEnabled(True)
        self.reset_button.setEnabled(True)
        pending = job.result or []
        indices = []
        try:
            if job.error:
                raise ValueError(job.error)
            if job.cancelled or job.isInterruptionRequested() or closing:
                remove_staged_images(p[r]["path"] for p in pending for r in ROLES)
                self.status.setText("已取消匯入，既有照片與標記已保留。")
                return
            old_pairs = self.pairs
            self.pairs = self.pairs + pending
            try:
                self.persist()
            except Exception:
                self.pairs = old_pairs
                remove_staged_images(p[r]["path"] for p in pending for r in ROLES)
                raise
            self.result = None
            self.update_progress()
            indices = list(range(len(old_pairs), len(self.pairs)))
        except (ValueError, OSError, cv2.error) as exc:
            self.fail(str(exc))
        finally:
            job.deleteLater()
            if closing:
                self.close()
        if indices:
            self.on_pairs_imported(indices)

    def on_pairs_imported(self, indices):
        """Subclass hook, called after the import is durably committed."""
        if self.session_schema == "wood_frame_session_v1" and "aruco" in self.selected_target:
            self.detect_aruco_pairs(indices)

    def detect_aruco_pairs(self, indices, overwrite=False):
        if self.job is not None or self.capture is not None or not indices:
            return
        target = self.target_definition()
        if self.session_schema != "wood_frame_session_v1" or "aruco" not in target:
            self.status.setText("此工作階段沒有 ArUco 對應設定，保留人工標記。")
            return
        pairs = copy.deepcopy(self.pairs)

        def work():
            results = {}
            for i in indices:
                results[i] = {}
                for role in ROLES:
                    if pairs[i][role]["points"] and not overwrite:
                        continue  # Never replace a user's partial manual annotation automatically.
                    try:
                        results[i][role] = detect_frame_markers(read_image(pairs[i][role]["path"]), target, (role,))[role]
                    except (ValueError, OSError, cv2.error) as exc:
                        results[i][role] = {"points": {}, "status": "error", "note": str(exc)}
            return results

        self.pages.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.status.setText("正在背景偵測 ArUco，依標記方向對應實體角點…")
        self.job = Job(work, self)

        def done():
            job, self.job = self.job, None
            self.pages.setEnabled(True)
            self.reset_button.setEnabled(True)
            try:
                if job.error:
                    raise ValueError(job.error)
                previous = copy.deepcopy(self.pairs)
                notes = []
                for i, views in job.result.items():
                    for role, detection in views.items():
                        self.pairs[i][role]["aruco_detection"] = detection
                        if detection["points"]:
                            self.pairs[i][role]["points"] = detection["points"]
                        else:
                            notes.append("{} {}：{}".format(self.pairs[i]["id"], role.upper(), detection["note"]))
                try:
                    self.persist()
                except (ValueError, OSError):
                    self.pairs = previous
                    raise
                self.result = None
                if self.phase == "annotate":
                    self.show_pair()
                else:
                    self.update_progress()
                detail = " 未完整辨識：" + "；".join(notes[:3]) if notes else ""
                if len(notes) > 3:
                    detail += "；另有 {} 個視角，請逐組核對。".format(len(notes) - 3)
                self.status.setText("ArUco 偵測完成，請檢查角點疊圖。" + detail)
            except (ValueError, OSError) as exc:
                self.fail(str(exc))
            finally:
                job.deleteLater()
        self.job.finished.connect(done)
        self.job.start()

    def begin_annotation(self):
        if self.job is not None:
            return
        if not self.pairs:
            self.fail("請先拍攝或匯入照片。")
            return
        if self.capture is not None:
            self.stop_capture(self.begin_annotation)
            return
        self.phase = "annotate"
        self.pages.setCurrentWidget(self.pair_page)
        self.capture_bar.hide()
        self.annotation_bar.show()
        self.aruco_bar.setVisible(self.session_schema == "wood_frame_session_v1" and "aruco" in self.selected_target)
        self.index = min(self.index, len(self.pairs) - 1)
        self.show_pair()

    def show_pair(self):
        pair = self.pairs[self.index]
        for view in self.views.values():
            view.clear_image()
        try:
            for role in ROLES:
                self.views[role].set_image(pair[role]["path"])
                self.views[role].set_points(pair[role]["points"])
                missing = [key for key in self.point_ids[role] if key not in pair[role]["points"]]
                self.point_combos[role].setCurrentText(missing[0] if missing else self.point_ids[role][0])
        except (ValueError, OSError) as exc:
            for view in self.views.values():
                view.clear_image()
            self.fail(str(exc))
        self.update_annotation_status()

    def update_annotation_status(self):
        selected = [pair for pair in self.pairs if not pair.get("excluded", False)]
        completed = sum(all(set(pair[r]["points"]) == set(self.point_ids[r]) for r in ROLES)
                        for pair in selected)
        self.progress.setMaximum(max(1, len(selected)))
        self.progress.setValue(completed)
        pair = self.pairs[self.index]
        self.include_pair.blockSignals(True)
        self.include_pair.setChecked(not pair.get("excluded", False))
        self.include_pair.blockSignals(False)
        self.world_reference.blockSignals(True)
        self.world_reference.setChecked(pair["id"] == self.world_pair_id)
        self.world_reference.setEnabled(not pair.get("excluded", False))
        self.world_reference.blockSignals(False)
        self.pair_label.setText("第 {}/{} 組 · {}｜正面 {}/4、側面 {}/4｜完成 {}/{} 組，略過 {} 組".format(
            self.index + 1, len(self.pairs), pair.get("original_name", pair["id"]),
            len(pair["cf"]["points"]), len(pair["cs"]["points"]), completed, len(selected),
            len(self.pairs) - len(selected)))
        self.instruction.setText(
            "核對自動角點 F1 → F4、S1 → S4；缺點可手動標記（以實體標籤為準，不依畫面左右重新排序）。\n"
            "左鍵標記；滾輪縮放、中鍵平移。最後固定在場地原點的照片，勾選「以本組木框位置設定場地原點／XYZ」。\n"
            "目前場地原點參考組：" + (self.world_pair_id or "未指定，將使用自動選出的最佳組木框位置"))
        if self.session_schema == "wood_frame_session_v1":
            names = [Path(folder).name for folder in self.skeleton_folders]
            self.skeleton_label.setText("投球骨架：" + ("未加入（可省略）" if not names else
                                                   "{} 球（{}{}）".format(len(names), "、".join(names[:2]), " 等" if names[2:] else "")))
            self.skeleton_label.setToolTip("\n".join(names))
            if completed < JOINT_FIT_PAIRS:
                self.instruction.setText(self.instruction.text() + "\n目前 {} 組：可以先計算，但夾角可能差 2–4°；{} 組以上不同傾斜角度才準。".format(
                    completed, JOINT_FIT_PAIRS))
        self.previous_button.setEnabled(self.index > 0)
        self.next_button.setEnabled(self.index < len(self.pairs) - 1)
        self.calculate_button.setEnabled(completed == len(selected) and completed >= self.minimum_pairs)

    def add_skeleton_folder(self, folder=None):
        """A pitch recorded with the cameras in this position; its skeletons test the result."""
        if self.phase != "annotate" or self.job is not None:
            return
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "選擇投球資料夾（同一相機位置，已在 3D 分頁分析過）")
        if not folder or str(folder) in self.skeleton_folders:
            return
        try:
            skeleton_matches(folder)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.fail(str(exc))
            return
        self.skeleton_folders.append(str(folder))
        try:
            self.persist()
            self.result = None
        except OSError as exc:
            self.skeleton_folders.pop()
            self.fail("投球骨架未保存：" + str(exc))
        self.update_annotation_status()

    def set_pair_included(self, included):
        if self.phase != "annotate" or self.job is not None:
            return
        pair = self.pairs[self.index]
        previous = pair.get("excluded", False)
        previous_world = self.world_pair_id
        pair["excluded"] = not included
        if not included and self.world_pair_id == pair["id"]:
            self.world_pair_id = None
        try:
            self.persist()
            self.result = None
        except OSError as exc:
            pair["excluded"] = previous
            self.world_pair_id = previous_world
            self.fail("略過設定未保存：" + str(exc))
        self.update_annotation_status()

    def set_world_reference(self, checked):
        if self.phase != "annotate" or self.job is not None:
            return
        pair = self.pairs[self.index]
        if checked and pair.get("excluded", False):
            return
        previous = self.world_pair_id
        self.world_pair_id = pair["id"] if checked else None
        try:
            self.persist()
            self.result = None
        except OSError as exc:
            self.world_pair_id = previous
            self.fail("場地原點選擇未保存：" + str(exc))
        self.update_annotation_status()

    def mark_point(self, role, x, y):
        if self.phase != "annotate" or self.job is not None:
            return False
        size = self.views[role].image_size
        if (size is None or not np.isfinite([x, y]).all()
                or not 0 <= x < size[0] or not 0 <= y < size[1]):
            return False
        points = self.pairs[self.index][role]["points"]
        key = self.point_combos[role].currentText()
        old = copy.deepcopy(points)
        points[key] = [float(x), float(y)]
        try:
            self.persist()
        except OSError as exc:
            points.clear()
            points.update(old)
            self.fail("點位未保存：" + str(exc))
            return False
        self.result = None
        self.views[role].set_points(points)
        missing = [point for point in self.point_ids[role] if point not in points]
        if missing:
            self.point_combos[role].setCurrentText(missing[0])
        self.update_annotation_status()
        return True

    def undo_point(self, role):
        if self.phase != "annotate" or self.job is not None:
            return False
        points = self.pairs[self.index][role]["points"]
        if points:
            key = next(reversed(points))
            previous = points.pop(key)
            try:
                self.persist()
            except OSError as exc:
                points[key] = previous
                self.fail("撤銷未保存：" + str(exc))
                return False
            self.point_combos[role].setCurrentText(key)
            self.views[role].set_points(points)
            self.result = None
            self.update_annotation_status()
            return True
        return False

    def move_pair(self, offset):
        self.index = max(0, min(len(self.pairs) - 1, self.index + offset))
        self.show_pair()

    def calculate(self):
        if self.job is not None:
            return
        selected = [p for p in self.pairs if not p.get("excluded", False)]
        if len(selected) < self.minimum_pairs or any(set(p[r]["points"]) != set(self.point_ids[r])
                                                     for p in selected for r in ROLES):
            self.fail("每組必須完成正面及側面各 4 點；沒拍好的組請取消「採用這組」。建議 15 組。")
            return
        cameras, pairs = copy.deepcopy(self.cameras), copy.deepcopy(selected)
        target, world_pair_id = self.target_definition(), self.world_pair_id
        threshold, folders = self.active_threshold, list(self.skeleton_folders)

        def work():
            options = {"max_rms_px": threshold, "world_pair_id": world_pair_id}
            rig, matches = fit_frame_pairs(cameras, target, pairs, **options), None
            if folders:
                # The first result tells the pitcher from other people in the picture.
                matches = join_matches([skeleton_matches(folder, rig) for folder in folders])
                if rig["fit"].get("still_poses"):
                    rig = fit_frame_pairs(cameras, target, pairs, matches=(matches["cf"], matches["cs"]), **options)
            rig["environment_check"] = check_environment(rig, matches)
            rig["environment_pitches"] = folders
            return rig

        self.pages.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.status.setText("正在解算各組 PnP，檢查平面解、雙機一致性與現場環境…")
        self.job = Job(work, self)
        self.job.finished.connect(self.calculation_finished)
        self.job.start()

    def calculation_finished(self):
        job, self.job = self.job, None
        self.pages.setEnabled(True)
        self.reset_button.setEnabled(True)
        try:
            if job.error:
                raise ValueError(job.error)
            self.result = job.result
            self.result["camera_serials"] = dict(zip(ROLES, self.roles))
            self.result["source_session"] = str(self.session.resolve())
            self.result["source_intrinsics"] = self.intrinsic_source
            self.result["manually_excluded_pairs"] = [
                p["id"] for p in self.pairs if p.get("excluded", False)]
            save_wood_frame_rig(self.session / "best_stereo.json", self.result)
            self.phase = "result"
            self.pages.setCurrentWidget(self.result_page)
            self.instruction.setText("計算完成。先看右邊「現場檢查」是否都打勾，再按「儲存外參」；主程式 3D 分頁會列出這份校正。")
            self.show_results()
            self.status.setText("工作階段結果已保存：" + str(self.session / "best_stereo.json"))
        except (ValueError, OSError) as exc:
            self.result = None
            self.fail(str(exc))
        finally:
            job.deleteLater()

    def show_results(self):
        fit = self.result["fit"]
        best = self.result["best_pair_id"]
        number = next(i + 1 for i, p in enumerate(self.pairs) if p["id"] == best)
        fits, words = verdict(self.result.get("environment_check", []))
        side = fit.get("side_board")
        self.result_summary.setText(
            "{}　{}\n共同誤差 {:.3f} px　｜　採用 {}/{} 組（最佳第 {} 組）　｜　木框兩面夾角 {:.1f}°{}".format(
                "✔" if fits else "✘", words, fit["score_px"], fit["support_pairs"],
                len(self.result["candidate_diagnostics"]), number, faces_angle(self.result["wood_frame"]),
                "（一起算出）" if side else "（設定值）"))
        self.result_summary.setStyleSheet("font-size:16px; padding:10px; color:{};".format("#14532d" if fits else "#991b1b"))
        self.environment_table.show_rows(self.result.get("environment_check", []))
        diagnostics = self.result["candidate_diagnostics"]
        self.result_table.setRowCount(len(diagnostics))
        statuses = {"best": "★ 最佳", "accepted": "通過", "rejected": "未採用"}
        for row, diagnostic in enumerate(diagnostics):
            def value(number):
                return "—" if number is None else "{:.3f}".format(number)
            pair_number = next(i + 1 for i, p in enumerate(self.pairs) if p["id"] == diagnostic["id"])
            items = [str(pair_number), statuses.get(diagnostic["status"], diagnostic["status"]),
                     value(diagnostic["cameras"].get("cf", {}).get("rms_px")),
                     value(diagnostic["cameras"].get("cs", {}).get("rms_px")),
                     value(diagnostic.get("cross_projection_rms_px")), diagnostic.get("reason", "")]
            for col, item in enumerate(items):
                self.result_table.setItem(row, col, QTableWidgetItem(item))
        world = self.result.get("world_reference_pair_id", best)
        number_of = {p["id"]: i + 1 for i, p in enumerate(self.pairs)}
        notes = ["所有採用的照片一起算出一組外參；誤差是照片之間的一致程度，不等於實際量測精度。",
                 "場地原點與 XYZ 依第 {} 組木框的實際位置與方向。".format(number_of[world])]
        scene = fit.get("scene") or {}
        if scene.get("upright") and scene.get("pair_id") in number_of:
            notes.append(("相機高度暫依第 {} 組木框推算，只供參考：看不出哪一組是直立的，請把直立放在地上的那一組設為場地原點後重算。"
                          if scene.get("undecided") else "相機高度依第 {} 組木框（場地原點）推算。"
                          if scene["pair_id"] == self.world_pair_id else "相機高度依第 {} 組木框（最直立的一組）推算。")
                         .format(number_of[scene["pair_id"]]))
        notes.append("相機之後只要被碰到或轉動，這份外參就不再適用；3D 分頁的「檢查校正與現場」會比對背景。")
        notes.extend(self.result.get("warnings", []))
        self.result_text.setPlainText("\n".join(notes))

    def show_best_pair(self):
        if self.result is not None:
            self.index = next(i for i, p in enumerate(self.pairs)
                              if p["id"] == self.result["best_pair_id"])
            self.begin_annotation()

    def export_result(self):
        if self.result is None:
            return
        fits, words = verdict(self.result.get("environment_check", []))
        if not fits and QMessageBox.question(
                self, "外參不符合現場", words + "\n這份外參算出的 3D 數值會不對，仍要儲存嗎？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        path = ask_save_path(self, "儲存木框外參", Path(self.output_folder()) / "stereo.json")
        if not path:
            return
        try:
            pair = next(p for p in self.pairs if p["id"] == self.result["world_reference_pair_id"])
            kept = save_with_pictures(path, lambda: save_wood_frame_rig(path, self.result),
                                      {role: pair[role]["path"] for role in ROLES})
            self.status.setText("已儲存：" + str(path))
            QMessageBox.information(self, "校正完成", "木框外參已儲存。\n" + str(path) + "\n" + (
                "主程式 3D 分頁的「可用校正」會列出這份校正。" if self.is_listed(path, "wood_frame") else
                "檔名或位置和預設不同，主程式不會自動列出；請在 3D 分頁的「校正設定」自己選這個檔案。") + (
                "" if kept else "\n讀不到照片，沒有保存參考畫面：3D 分頁無法比對相機之後有沒有移動。"))
        except (ValueError, OSError) as exc:
            self.fail("儲存失敗，可重試：" + str(exc))

    @staticmethod
    def is_listed(path, kind):
        """The main program looks for <venue>/<kind>/<folder>/stereo.json only."""
        path = Path(path).resolve()
        return path.name == "stereo.json" and path.parent.parent == Path(calib_store.CALIB_DIR, kind).resolve()

    def output_folder(self):
        """<venue>/wood_frame/<date>_CF<serial>_CS<serial>: the date the photos were taken, not today's."""
        dates = []
        for pair in self.pairs:
            dates += (re.findall(r"(?<!\d)(20\d{6})(?!\d)", str(pair["cf"].get("source_path") or ""))[-1:]
                      or re.findall(r"^(20\d{6})_\d{6}_", pair["id"]))        # taken live: its id is the time
        return calib_store.dated_output_dir("wood_frame", *self.roles, date=max(dates, default=None),
                                            source=self.session.resolve())

    def open_manual(self):
        from Src.calibration.calibrate_manual_coordinates import ManualCoordinatesWindow
        if not hasattr(self, "manual_window"):
            self.manual_window = ManualCoordinatesWindow()
        self.manual_window.show()
        self.manual_window.raise_()

    def reset(self):
        if self.job is not None:
            return
        if self.capture is not None:
            self.stop_capture(self.reset)
            return
        self.session, self.result = None, None
        self.world_pair_id = None
        self.skeleton_folders = []
        self.pairs = []
        self.index = 0
        self.set_setup()
        self.status.setText("既有工作階段已保留，可重新載入。")

    def closeEvent(self, event):
        if isinstance(self.job, PairImportWorker):
            self.close_after_import = True
            self.job.cancel()
            self.status.setText("正在取消匯入並清理暫存照片，完成後關閉。")
            event.ignore()
        elif self.job is not None:
            self.status.setText("計算中，完成後即可關閉。")
            event.ignore()
        elif self.capture is not None:
            event.ignore()
            self.stop_capture(self.close)
        else:
            self.preview_timer.stop()
            event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description="木框 PnP：引導拍照、標記、選取最佳外參")
    parser.parse_args(argv)
    # Resolve optional native SDK dependencies on the main thread before Qt
    # starts worker threads, as in the existing calibration entry point.
    try:
        from Src.cameras.single_camera.flir_camera_system import FlirCameraSystem
        from Src.cameras.two_cameras.dual_flir_system import DualFlirSystem
    except ImportError:
        pass  # Offline photo import remains available; capture reports the error.
    from Src.UI_Control.widgets.appearance import tool_application
    app = tool_application(sys.argv)
    window = WoodFrameWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
