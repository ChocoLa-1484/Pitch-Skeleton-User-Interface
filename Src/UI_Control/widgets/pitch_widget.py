
# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

from PyQt5.QtWidgets import *
from Src.UI_Control.widgets.toggle_button import busy, replace_checkbox
from PyQt5.QtGui import QImage, QPixmap, QColor, QPainter, QFont, QPen
from PyQt5.QtCore import Qt, QTimer, QRect, QEvent, QThread, pyqtSignal
import numpy as np
from Src.analysis.pitch_events import detect_pitch_events, PitchEventDetector, EVENT_METHOD, knee_lift_peak
from Src.UI_Control.widgets.keyframe_navigation import bind_keyframe_navigation
import pandas as pd
import sys
import os
from Src.paths import DB_DIR, RAPSODO_DATA_DIR, RECORD_DIR, OLD_RECORD_DIR
import math
from Src.UI_Control.forms.pitch_ui import Ui_pitch_ui
from Src.UI_Control.widgets.pitch_layout import align_pitch_layout
from Src.UI_Control.widgets.analysis_layout import playback_row
from Src.UI_Control.widgets.playVideo_2 import FullscreenVideoDialog
from datetime import datetime
import time
from Src.common.timer import Timer
from Src.cameras.video_control import Camera, VideoLoader, normalize_fps
from Src.UI_Control.controllers.selector import PersonSelector, KptSelector
from Src.analysis.analyze import PoseAnalyzer
from Src.UI_Control.rendering.vis_image import ImageDrawer
from Src.UI_Control.rendering.release_points import release_point, draw_release_points
from Src.UI_Control.rendering.view_image import show_in_view
from Src.pose.detect_skeleton import PoseEstimater
import pyqtgraph as pg
from Src.pose.model import Model
from Src.analysis.PitchingAnalyzer import PitchingAnalyzer
from Src.analysis.handedness import HandednessDetector
from Src.cameras.video_threads import FramesToVideoWriterThread
from Src.calibration import calib_store
from Src.cameras.pitch_profiles import save_recording_context, read_recording_context, side_cm_per_px
from Src.common.players import (next_pitch_number, pitcher_folder, VENUES, VENUE_CODES, DEFAULT_VENUE,
                                load_roster, name_to_code, is_unnamed, UNNAMED)

# 回放「選手」選單的特殊選項：全部、舊資料（UnNamed…）
REPLAY_ALL, REPLAY_OTHERS = "", "*others*"
# Db_old 的舊錄影都是成大牛棚錄的，只在這個場地列出；各場地自己的 UnNamed 則在每個場地都列
OLD_DATA_VENUE = "成大牛棚"
from Src.analysis.keyframe_labels import load_labels, save_labels
from Src.analysis.coarse_fine import coarse_step, coarse_events, dense_window
from Src.analysis.analysis_io import atomic_json, read_optional_json
from Src.analysis.pose_replay import pose_timeline, remap_pose_rows, saved_pose_offset, save_pose_timeline
from Src.rapsodo.capture_tablet_images import TabletImageCaptureThread
from Src.rapsodo.rapsodo_source import (list_video_devices, load_source, load_velocity_unit,
                                        pick_device, save_source, save_velocity_unit)
import cv2
import json
import gc
import base64
import re
import traceback

# 錄影狀態（RecordStatelabel）
WRITING_TEXT = "寫入影片中"  # followed by the percent written
SAVED_TEXT = "影片已儲存"


class SliderColorOverlay(QWidget):
    """Phase bands on the frame slider, with each phase's duration above its band."""
    LABEL_POINT_SIZE = 13  # at least 12 pt so the durations stay readable
    BAND_HALF_THICKNESS = 6

    def __init__(self, slider: QSlider, segments: list, fps: float = 30):
        """segments: (start_frame, end_frame, color[, name[, timed]]) tuples.

        timed=False draws the band with its name only: the follow-through band is a
        fixed display window after BR, not a measured phase, so it gets no duration.
        """
        super().__init__(slider.parent())
        self.slider = slider
        self.segments = segments
        self.fps = fps
        self.label_rects = []  # where the last paint put each label (for tests)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)  # 透明且不阻擋滑鼠
        self.setGeometry(self.slider.geometry())
        self.show()

    def updateSegments(self, segments):
        self.segments = segments
        self.update()

    def resizeEvent(self, event):
        """當覆蓋層本身被 resize 時，確保尺寸與 Slider 相同"""
        self.setGeometry(self.slider.geometry())
        super().resizeEvent(event)

    def label_font(self):
        font = QFont("Microsoft JhengHei", self.LABEL_POINT_SIZE)
        font.setBold(True)
        return font

    def paintEvent(self, event):
        self.setGeometry(self.slider.geometry())
        total = self.slider.maximum() - self.slider.minimum()
        # A band whose end is not after its start (e.g. a hand label against an
        # automatic event) has no duration to show.
        segments = [seg for seg in self.segments
                    if seg[0] is not None and seg[1] is not None and seg[1] > seg[0]]
        self.label_rects = []
        if not segments or total <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setFont(self.label_font())
        metrics = painter.fontMetrics()
        width = max(1, self.width() - 4)
        band_top = self.height() // 2 - self.BAND_HALF_THICKNESS
        band_height = self.BAND_HALF_THICKNESS * 2
        label_height = min(metrics.height(), band_top)
        fps = self.fps if self.fps and self.fps > 0 else 60
        next_free_x = 0
        for start, end, color, *rest in segments:
            name = rest[0] if rest else None
            timed = rest[1] if len(rest) > 1 else True
            x1 = 2 + start / total * width
            x2 = 2 + end / total * width
            painter.fillRect(QRect(int(x1), band_top, max(1, int(x2 - x1)), band_height), color)
            label = " ".join(part for part in (name, f"{(end - start) / fps:.2f}s" if timed else None)
                             if part)
            text_width = metrics.horizontalAdvance(label) + 6
            # Centre over the band, but never on top of the previous label.
            x = max(int((x1 + x2) / 2 - text_width / 2), next_free_x)
            x = min(x, self.width() - text_width)
            rect = QRect(max(0, x), 0, text_width, label_height)
            painter.setPen(QColor(color).darker(135))
            painter.drawText(rect, Qt.AlignCenter, label)
            self.label_rects.append(rect)
            next_free_x = rect.right() + 8
        painter.end()


class SpinDirectionWidget(QWidget):
    def __init__(self, parent=None, show_title=True):
        super().__init__(parent)
        self._direction = "N/A"
        # Without the 「旋轉方向」 title (shown by the caller) it is just the clock face.
        self.show_title = show_title
        self.setMinimumSize(180, 120) if show_title else self.setMinimumSize(48, 48)

    def setDirection(self, direction):
        text = str(direction).strip() if direction is not None else ""
        self._direction = text if text else "N/A"
        self.update()

    @staticmethod
    def _parse_clock_direction(direction_text):
        try:
            hour_text, minute_text = direction_text.split(":", 1)
            hour = int(hour_text)
            minute = int(minute_text)
        except Exception:
            return None

        if hour < 0 or minute < 0 or minute >= 60:
            return None

        # Clock style angle: 12 o'clock is up, increasing clockwise.
        fraction = ((hour % 12) + (minute / 60.0)) / 12.0
        return fraction * 2.0 * math.pi - (math.pi / 2.0)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self.show_title:
            text_rect = QRect(0, 0, self.width(), 28)
            painter.setPen(QColor("#1f1f1f"))
            painter.setFont(QFont("Arial", 11, QFont.Bold))
            painter.drawText(text_rect, Qt.AlignCenter, f"旋轉方向: {self._direction}")
            chart_rect = QRect(8, 32, max(1, self.width() - 16), max(1, self.height() - 40))
        else:
            chart_rect = QRect(2, 2, max(1, self.width() - 4), max(1, self.height() - 4))
        diameter = max(30, min(chart_rect.width(), chart_rect.height()) - 6)
        cx = chart_rect.center().x()
        cy = chart_rect.center().y()
        radius = diameter // 2

        circle_rect = QRect(cx - radius, cy - radius, radius * 2, radius * 2)
        painter.setPen(QPen(QColor("#6d7782"), 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(circle_rect)

        painter.setPen(QPen(QColor("#a0a7af"), 1))
        painter.drawLine(cx - radius, cy, cx + radius, cy)
        painter.drawLine(cx, cy - radius, cx, cy + radius)

        angle = self._parse_clock_direction(self._direction)
        if angle is None:
            return

        tip_x = int(round(cx + (radius - 6) * math.cos(angle)))
        tip_y = int(round(cy + (radius - 6) * math.sin(angle)))
        painter.setPen(QPen(QColor("#e53935"), 3, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(cx, cy, tip_x, tip_y)
        painter.setBrush(QColor("#e53935"))
        painter.drawEllipse(tip_x - 4, tip_y - 4, 8, 8)


class SingleVideoKeyframeWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, video_path: str, model: Model, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.model = model

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error.emit(f"無法開啟影片: {self.video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames = []
        success, image = cap.read()
        while success:
            frames.append(image)
            success, image = cap.read()
        cap.release()

        if not frames:
            self.error.emit("影片沒有可用畫面")
            return

        pose_estimater = PoseEstimater(self.model)
        pose_analyzer = PoseAnalyzer(pose_estimater, fps=int(round(fps)) if fps and fps > 0 else 60)
        image_drawer = ImageDrawer(pose_estimater, pose_analyzer)

        self.finished.emit({
            "pose_estimater": pose_estimater,
            "pose_analyzer": pose_analyzer,
            "image_drawer": image_drawer,
            "frames": frames,
            "fps": fps,
            "total_frames": total_frames if total_frames > 0 else len(frames),
        })

class RefreshingComboBox(QComboBox):
    """A combo box that asks for its items again just before its list opens."""
    aboutToShowPopup = pyqtSignal()

    def showPopup(self):
        self.aboutToShowPopup.emit()
        super().showPopup()


class TaskThread(QThread):
    """Run one callable off the UI thread; ``done`` carries its return value."""
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, task, parent=None):
        super().__init__(parent)
        self.task = task

    def run(self):
        task, self.task = self.task, None  # the thread object outlives the task's data (GBs of frames)
        try:
            self.done.emit(task())
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))


def bayer_pairs_to_bgr(frames):
    """Recorded (front, side) raw Bayer pairs as two BGR frame lists."""
    def bgr(image):
        return cv2.cvtColor(image, cv2.COLOR_BayerBG2BGR) if image.ndim == 2 else image
    return [bgr(f) for f, _ in frames], [bgr(f2) for _, f2 in frames]


class PosePitchTabControl(QWidget):
    scanProgress = pyqtSignal(str)

    def __init__(self, model:Model, parent=None):
        super().__init__(parent)
        self.ui = Ui_pitch_ui()
        self.ui.setupUi(self)
        # 「開啟相機」 is a button: 連接相機, and 中斷連接 while connected.
        self.ui.cameraCheckBox = replace_checkbox(self.ui.cameraCheckBox)
        align_pitch_layout(self.ui)
        self._applyStartupWindowGeometry()
        self.model = model
        self.setupComponents()
        self.initVar()
        self.bindUI()
        self.fullscreen_view_1 = None  # 對應 FrameView
        self.fullscreen_view_2 = None  # 對應 FrameView_2
        self.play2videos = False
        self.load_video_list(str(RECORD_DIR))
        self.video_filename = None  # 用來保存最新錄製的影片路徑
        self.video_filename_2 = None
        self.overlay = None  # 初始化 SliderColorOverlay
        self.frame_offset = 2
        self.single_video_mode = False
        self.single_video_scan_running = False
        self.single_video_keyframes = {
            "preparation_frame": None,
            "foot_contact_frame": None,
            "max_shoulder_angle_frame": None,
            "wrist_speed_frame": None,
        }
        self.ui.tabWidget.currentChanged.connect(self._sidebar_changed)
        self.apply_view_mode()
        if QApplication.platformName() != "offscreen":  # tests never open the capture card
            QTimer.singleShot(0, self._init_tablet_source)
        self.setFocusPolicy(Qt.StrongFocus)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self._global_key_handlers = {
            Qt.Key_Space: self.playBtnClicked,
            Qt.Key_A: lambda: self.ui.frameSlider.setValue(self.ui.frameSlider.value() - 1),
            Qt.Key_D: lambda: self.ui.frameSlider.setValue(self.ui.frameSlider.value() + 1),
            Qt.Key_F: lambda: self.set_keyframe_label('fc'),
            Qt.Key_M: lambda: self.set_keyframe_label('mer'),
            Qt.Key_B: lambda: self.set_keyframe_label('br'),
        }

    def _applyStartupWindowGeometry(self):
        # Relax a few strict minimum heights so the window can fit smaller working areas.
        if hasattr(self.ui, 'fcView') and self.ui.fcView is not None:
            self.ui.fcView.setMinimumHeight(180)
        if hasattr(self.ui, 'merView') and self.ui.merView is not None:
            self.ui.merView.setMinimumHeight(180)
        if hasattr(self.ui, 'brView') and self.ui.brView is not None:
            self.ui.brView.setMinimumHeight(180)

        self.setMinimumSize(1200, 760)

        app = QApplication.instance()
        if app is None:
            return
        screen = app.primaryScreen()
        if screen is None:
            return

        available = screen.availableGeometry()
        target_w = min(max(self.width(), 1200), available.width())
        target_h = min(max(self.height(), 760), available.height())
        self.resize(target_w, target_h)

    def initVar(self):
        """Initialize variables and timer."""
        self.is_video = True if self.camera is None else False
        self.view_scene = QGraphicsScene()
        self.view_scene_2 = QGraphicsScene()
        self.view_scene.clear()
        self.view_scene_2.clear()
        self.is_pitching = False
        self.output_dir = None
        self.current_player = None
        self._recording_pitcher = None
        self.mer_locked = False
        self.release_locked = False
        # 投球錄影快取（已由 Camera 負責管理）
        self.is_auto_recording = False
        self.camera_fps = 60
        self.video_writer_thread = None  # 後台寫入線程（錄影一律全幀率，存原始 Bayer，寫檔時轉色）
        self.manual_writer_thread = None
        self._writers = []  # 所有還在寫檔的執行緒（寫完前都要留著，見 _start_writer）
        self.pitchCount = 0
        self._resolution_base_text = "(0, 0) - "
        self._perf_ema_ms = {'detect': 0.0, 'analyze': 0.0, 'draw': 0.0, 'total': 0.0}
        self._perf_sample_count = 0
        self._perf_update_interval = 5
        self.tablet_capture_thread = None
        self.tablet_capture_latest_roi_frames_save = {}
        self._rapsodo_pixmap = None  # the Rapsodo crops side by side, refitted when the box resizes
        self.tablet_capture_latest_metrics = None
        self._tablet_metrics_at = None  # time.time() of the latest OCR numbers
        self._pitch_trigger_at = 0.0  # time.time() of the latest auto-recorded pitch
        self.tablet_source = None  # DirectShow index of the Rapsodo capture card (None: none)
        self.tablet_source_name = None
        self._tablet_devices = []
        self._ball_candidate = None  # (point, samples): a ball has to settle before it counts
        self.tablet_capture_roi = (772, 638, 150, 249)
        self.tablet_capture_roi_2 = (908, 281, 272, 336)
        self.tablet_capture_roi_3 = (507, 312, 270, 254)
        self.tablet_capture_every_n_frames = 5

        self.br_points = []
        self.ball_center = []
        self.ball_center_live = []
        self.show_br_points = False  # 是否顯示釋放點
        self.ROIidx = 0
        self.rapsodo_start_idx = 1
        self.rapsodo_end_idx = 0

        # 關鍵幀導出器
        self.initVideoVar()  

    def _set_resolution_text(self, base_text: str):
        self._resolution_base_text = base_text
        if hasattr(self.ui, 'ResolutionLabel') and self.ui.ResolutionLabel is not None:
            self.ui.ResolutionLabel.setText(base_text)

    def _update_perf_status(self, detect_ms: float, analyze_ms: float, draw_ms: float, total_ms: float, fps: int = 0):
        alpha = 0.2
        self._perf_ema_ms['detect'] = (1 - alpha) * self._perf_ema_ms['detect'] + alpha * detect_ms
        self._perf_ema_ms['analyze'] = (1 - alpha) * self._perf_ema_ms['analyze'] + alpha * analyze_ms
        self._perf_ema_ms['draw'] = (1 - alpha) * self._perf_ema_ms['draw'] + alpha * draw_ms
        self._perf_ema_ms['total'] = (1 - alpha) * self._perf_ema_ms['total'] + alpha * total_ms

        self._perf_sample_count += 1
        if self._perf_sample_count % self._perf_update_interval != 0:
            return

        fps_text = f" | inferFPS:{int(fps)}" if fps and fps > 0 else ""
        perf_text = (
            f" | perf(ms) d:{self._perf_ema_ms['detect']:.1f}"
            f" a:{self._perf_ema_ms['analyze']:.1f}"
            f" r:{self._perf_ema_ms['draw']:.1f}"
            f" t:{self._perf_ema_ms['total']:.1f}{fps_text}"
        )
        if hasattr(self.ui, 'ResolutionLabel') and self.ui.ResolutionLabel is not None:
            self.ui.ResolutionLabel.setText(f"{self._resolution_base_text}{perf_text}")

    def setFrameOffset(self, offset: int):
        """第二部影片的原始幀 = 回放幀 - offset（與 VideoLoader 一致）。"""
        self.frame_offset = offset
        self.video_loader.frame_offset = offset

        # 更新當前幀顯示
        current_frame = self.ui.frameSlider.value()
        print(f"✓ 幀偏移已設置為: {offset}；第二部影片幀 = 回放幀 - offset")

    def initVideoVar(self):
        self.is_play = False
        self.is_processed = False
        self.play_times = 1
        self.is_auto_recorded_video = False  # 標記是否為自動錄影產生的影片
        self._poses_prescanned = False  # 已先粗後細掃過骨架：播放時不再逐幀推論
        self._video_end_pending = False
        self._analysis_dirty = False
        self._analysis_finalized = False
        self._video_generation = 0
        # 階段檢測相關變量
        self.preparation_frame = None
        self.min_left_knee_y = np.inf
        self.prev_left_knee_y = None
        self.preparation_tracking_started = False
        self.candidate_preparation_frame = None
        self.preparation_descend_count = 0
        self.foot_contact_frame = None
        self.max_shoulder_angle_frame = None
        self.wrist_speed_frame = None
        self.release_view_rendered = False
        self.max_shoulder_angle_value = -np.inf
        self.max_elbow_angle_value = -np.inf
        self.max_wrist_speed_after_er = -np.inf
        pg.setConfigOptions(foreground=QColor(113,148,116), antialias = True)
        pg.setConfigOption('background', 'w')
        pg.setConfigOption('foreground', 'k')

    def setupComponents(self): 
        self.camera = Camera()
        self.timer = QTimer()
        self.timer.timeout.connect(self.analyzeFrame)

        self.countdown_timer = None
        self.record_timer = None
        self.pose_estimater = PoseEstimater(self.model)
        self.pose_estimater_2 = PoseEstimater(self.model)
        self.pose_analyzer = PoseAnalyzer(self.pose_estimater)
        self.pose_analyzer_2 = PoseAnalyzer(self.pose_estimater_2)
        self.image_drawer = ImageDrawer(self.pose_estimater, self.pose_analyzer)
        self.image_drawer_2 = ImageDrawer(self.pose_estimater_2, self.pose_analyzer_2)
        self.video_loader = VideoLoader(self.image_drawer,self.image_drawer_2)
        
        # 投球動作分析器
        self.pitching_analyzer = PitchingAnalyzer()
        # 自動偵測左右投：左右手各一個投球觸發器看同一個側面骨架
        self.hand_detector = HandednessDetector()

        # Click selects one pitch; Ctrl+click adds a second video (front + side).
        self.ui.videoTree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree =  self.ui.videoTree
        # Clicking a video (or a pitch folder) in the list loads and analyses it.
        self.tree.setToolTip("點資料夾內的影片（或一球的資料夾）即可載入並分析")
        tree_layout = self.ui.verticalLayout_4
        self._build_replay_pitcher_row(tree_layout)
        # Playback speed beside the replay list (it used to sit on the camera tab).
        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("回放速率"))
        self.ui.slowMotionInput.setLayoutDirection(Qt.LeftToRight)
        self.ui.slowMotionInput.setToolTip("影片回放速度：1.0 為原速，0.25 為四分之一慢動作")
        speed_row.addWidget(self.ui.slowMotionInput, 1)
        tree_layout.insertLayout(tree_layout.indexOf(self.tree), speed_row)
        # Wait after an auto-recorded replay before returning live: fixed at 5 s.
        for widget in (self.ui.label, self.ui.label_5, self.ui.label_6, self.ui.comboBox):
            widget.hide()
        self._manual_keyframes = {}
        self._auto_keyframes = {}
        self._build_label_panel()
        self._build_venue_row()

        # 建立投手選擇互斥按鈕組
        self.pitch_button_group = QButtonGroup()
        self.pitch_button_group.addButton(self.ui.pitchInput_L, 0)  # 左投
        self.pitch_button_group.addButton(self.ui.pitchInput, 1)    # 右投
        # 投球分析中看出是另一手的投手時，換成那一手的相機與設定（主程式的 auto_hand_handler）
        self.ui.autoHandCheckBox = QCheckBox("自動偵測", self.ui.displayGroupBox)
        self.ui.autoHandCheckBox.setChecked(True)
        self.ui.autoHandCheckBox.setToolTip(
            "投球分析中依側面骨架判斷投球手：另一手完成一整球（抬腿、手舉高跨步、手落下）時，"
            "自動換成那一手的相機與設定（這一球不會錄影）。名冊登記右投或左投的選手以登記為準，"
            "登記「兩手」的選手照偵測結果切換。")
        self.ui.horizontalLayout_8.addWidget(self.ui.autoHandCheckBox)
        self.autoHandStatus = QLabel(self.ui.displayGroupBox)
        self.autoHandStatus.setWordWrap(True)
        self.autoHandStatus.setStyleSheet("color: #b45309;")
        self.autoHandStatus.hide()
        self.ui.verticalLayout_10.addWidget(self.autoHandStatus)

        self.spin_direction_widget = SpinDirectionWidget(show_title=False)
        spin_layout = QVBoxLayout(self.ui.spinDirectionWidget)
        spin_layout.setContentsMargins(0, 0, 0, 0)
        spin_layout.addWidget(self.spin_direction_widget)
        self._build_rapsodo_box()

    def _build_rapsodo_box(self):
        """The Rapsodo box gives its height to the picture: one header row (title, then the
        capture card while live or the replayed pitch range), the picture, and one compact row of
        numbers beside the spin-direction clock. A gray line under the header says why nothing
        shows (hidden when all is well)."""
        box = self.ui.groupBox_2
        layout = self.ui.verticalLayout_12
        box.setTitle("")
        font = QFont()
        font.setPointSize(11)
        row = QHBoxLayout()
        title = QLabel("Rapsodo", box)
        title_font = QFont(font)
        title_font.setBold(True)
        title.setFont(title_font)
        row.addWidget(title)
        row.addSpacing(6)
        label = self.tabletSourceLabel = QLabel("來源", box)
        label.setFont(font)
        self.tabletSourceCombo = RefreshingComboBox(box)
        self.tabletSourceCombo.setFont(font)
        self.tabletSourceCombo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.tabletSourceCombo.setMinimumContentsLength(10)
        self.tabletSourceCombo.setToolTip("Rapsodo 平板的畫面從哪個擷取卡進來（選擇會記住）")
        self.tabletSourceCombo.addItem("不使用", "")
        self.tabletSourceCombo.aboutToShowPopup.connect(self._refresh_tablet_sources)
        self.tabletSourceCombo.activated.connect(self._tablet_source_chosen)
        row.addWidget(label)
        row.addWidget(self.tabletSourceCombo, 1)
        # The unit the iPad shows its velocity in: the OCR reads the screen in it (its label is
        # too small to read off the captured screen) and the numbers are shown in km/h.
        self.tabletUnitLabel = QLabel("球速單位", box)
        self.tabletUnitLabel.setFont(font)
        self.tabletUnitCombo = QComboBox(box)
        self.tabletUnitCombo.setFont(font)
        self.tabletUnitCombo.addItem("km/h", "kph")
        self.tabletUnitCombo.addItem("mph", "mph")
        self.tabletUnitCombo.setToolTip(
            "Rapsodo 平板顯示的球速單位：看平板上球速數字旁的 KPH 或 MPH（選擇會記住）。"
            "選錯會讀錯或讀不到；顯示一律換成 km/h。")
        self.tabletUnitCombo.setCurrentIndex(max(0, self.tabletUnitCombo.findData(load_velocity_unit())))
        self.tabletUnitCombo.activated.connect(self._tablet_unit_chosen)
        row.addWidget(self.tabletUnitLabel)
        row.addWidget(self.tabletUnitCombo)
        # 「第 N 球到第__球」 (replay only) moves into the header row.
        layout.removeItem(self.ui.horizontalLayout_21)
        for widget in (self.ui.label_3, self.ui.spinBox, self.ui.label_4):
            self.ui.horizontalLayout_21.removeWidget(widget)
            row.addWidget(widget)
        row.addStretch()
        self.tabletStatusLabel = QLabel(box)
        self.tabletStatusLabel.setWordWrap(True)
        self.tabletStatusLabel.setStyleSheet("color: gray;")
        self.tabletStatusLabel.hide()
        layout.insertLayout(0, row)
        layout.insertWidget(1, self.tabletStatusLabel)
        layout.setStretchFactor(self.ui.RoiLabel, 1)
        self.ui.RoiLabel.setAlignment(Qt.AlignCenter)  # refitted on resize, see eventFilter
        self.ui.spinDirectionWidget.setFixedSize(84, 84)
        self.ui.RapsodoDataLabel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

    def _apply_rapsodo_mode(self, live):
        """Live: the capture card and its status. Replay: which pitches are drawn."""
        for widget in (self.tabletSourceLabel, self.tabletSourceCombo,
                       self.tabletUnitLabel, self.tabletUnitCombo):
            widget.setVisible(live)
        self.tabletStatusLabel.setVisible(live and bool(self.tabletStatusLabel.text()))
        for widget in (self.ui.label_3, self.ui.spinBox, self.ui.label_4):
            widget.setVisible(not live)

    @staticmethod
    def _rapsodo_text(metrics):
        def number(key, form):
            value = metrics.get(key)
            return form.format(value) if isinstance(value, (int, float)) else "N/A"
        return (f"球速：{number('velocity_mph', '{:.1f}')} kph\n"
                f"轉速：{number('total_spin_rpm', '{:.0f}')} rpm\n"
                f"旋轉效率：{number('spin_efficiency_pct', '{:.1f}')}%\n"
                f"旋轉方向：{metrics.get('spin_direction') or 'N/A'}")

    def _set_rapsodo_preview(self, frames):
        """The Rapsodo crops side by side at one height, as large as the box allows."""
        frames = [frame for frame in frames if frame is not None and frame.size]
        if not frames:
            self._rapsodo_pixmap = None
            self.ui.RoiLabel.clear()
            return
        height = max(frame.shape[0] for frame in frames)
        parts = []
        for frame in frames:
            if frame.shape[0] != height:
                width = max(1, round(frame.shape[1] * height / frame.shape[0]))
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
            if parts:
                parts.append(np.full((height, 6, 3), 240, np.uint8))
            parts.append(frame)
        preview = np.ascontiguousarray(np.hstack(parts))
        h, w = preview.shape[:2]
        image = QImage(preview.data, w, h, preview.strides[0], QImage.Format_RGB888).rgbSwapped().copy()
        self._rapsodo_pixmap = QPixmap.fromImage(image)
        self._fit_rapsodo_preview()

    def _fit_rapsodo_preview(self):
        label = self.ui.RoiLabel
        if self._rapsodo_pixmap is not None and label.width() > 1 and label.height() > 1:
            label.setPixmap(self._rapsodo_pixmap.scaled(label.size(), Qt.KeepAspectRatio,
                                                        Qt.SmoothTransformation))

    def resizeEvent(self, event):
        # The replay frame is redrawn once the views have their new size (_refit_video_views).
        if self.video_loader.video_name is not None:
            if hasattr(self.ui, 'fcView') and self.ui.fcView.scene() is not None:
                self._display_keyframe_image(self.foot_contact_frame, self.ui.fcView, keyframe_type='foot_contact')
            if hasattr(self.ui, 'merView') and self.ui.merView.scene() is not None:
                self._display_keyframe_image(self.max_shoulder_angle_frame, self.ui.merView, keyframe_type='max_shoulder_er')
            if hasattr(self.ui, 'brView') and self.ui.brView.scene() is not None:
                self._display_keyframe_image(self.wrist_speed_frame, self.ui.brView, keyframe_type='release')
        super().resizeEvent(event)  
        # Child layouts receive their final sizes after this resize event.
        QTimer.singleShot(0, self._refit_video_views)

    def _refit_video_views(self):
        # The replay picture is drawn at the view's size: a paused video is redrawn at the new
        # size (live frames are redrawn anyway).
        if self.is_video and self.video_loader.video_name is not None and self.video_loader.total_frames:
            self.updateFrame(frame_num=self.ui.frameSlider.value())
        for view in (self.ui.FrameView, self.ui.FrameView_2, self.ui.fcView, self.ui.merView, self.ui.brView):
            if view.scene() is not None and view.scene().items():
                view.fitInView(view.scene().sceneRect(), Qt.KeepAspectRatio)

    def bindUI(self):
        """Bind UI element to their corresponding functions."""
        self.ui.footContact_ptn.setDisabled(True)
        self.ui.maxER_ptn.setDisabled(True)
        self.ui.release_ptn.setDisabled(True)

        bind_keyframe_navigation(self)

        self.ui.PitcherID.setText(UNNAMED)  # 未登記的選手：錄影存到 UnNamed
        self.ui.PitcherID.editingFinished.connect(self._fill_unnamed)
        self.changePitcher()  # 立即應用預設值，無需按 OK
        self.ui.pitchInput.toggled.connect(self.changePitcher)
        self.ui.addPitcherButton.clicked.connect(self.onPitcherIDConfirmed)
        self.bindVideoUI()
        self.bindCheckBox()
        self.checkBox(visible=False)  # 初始隱藏分析相關的 checkbox
        self.ui.spinBox.valueChanged.connect(self.onRapsodoSpinChanged)
    
    def bindVideoUI(self):
        self.tree.itemSelectionChanged.connect(self.play_video_from_item)
        self.ui.slowMotionInput.currentIndexChanged.connect(self.updatePlaybackRate)
        self.ui.playBtn.clicked.connect(self.playBtnClicked)
        self.ui.playBtn.setFocusPolicy(Qt.NoFocus)
        self.reanalyze_button = QPushButton("重新分析", self)
        self.reanalyze_button.setToolTip("保留已載入骨架，重新偵測關鍵幀；播放完畢自動儲存 JSON。")
        self.reanalyze_button.clicked.connect(self.restart_video_analysis)
        old = self.ui.horizontalLayout_4
        self.ui.verticalLayout_11.removeItem(old)
        self.ui.playback_layout = playback_row(self.ui, self.reanalyze_button)
        self.ui.verticalLayout_11.addLayout(self.ui.playback_layout)
        old.deleteLater()
        self.ui.backKeyBtn.clicked.connect(
            lambda: self.ui.frameSlider.setValue(self.ui.frameSlider.value() - 1)
        )
        self.ui.forwardKeyBtn.clicked.connect(
            lambda: self.ui.frameSlider.setValue(self.ui.frameSlider.value() + 1)
        )
        self.ui.frameSlider.valueChanged.connect(self.analyzeFrame)
        self.ui.frameSlider.valueChanged.connect(self.syncFullscreenSlider)
        self.scanProgress.connect(self.ui.frameNumLabel.setText)

        self.ui.FrameView.mousePressEvent = self.mousePressEvent
        self.ui.FrameView_2.mousePressEvent = self.mousePressEvent

    def bindCheckBox(self):
        """Bind UI CheckBox to their corresponding functions."""
        self.ui.cameraCheckBox.stateChanged.connect(self.toggleCamera)
        self.ui.recordCheckBox.stateChanged.connect(self.toggleRecord)
        self.ui.selectCheckBox.stateChanged.connect(self.toggleSelect)
        self.ui.showSkeletonCheckBox.stateChanged.connect(self.toggleShowSkeleton)
        self.ui.selectKptCheckBox.stateChanged.connect(self.toggleKptSelect)
        self.ui.showBboxCheckBox.stateChanged.connect(self.toggleShowBbox)
        self.ui.showLineCheckBox.stateChanged.connect(self.toggleShowGrid)  
        self.ui.startPitchCheckBox.stateChanged.connect(self.togglePitching)
        self.ui.skeletonVideoCheckBox.stateChanged.connect(self.toggleSkeletonVideo)
        self.ui.showBR_checkBox.stateChanged.connect(self.toggleShowBRPoints)

    def playBtnClicked(self):
        if self.single_video_scan_running:
            return
        if self.video_loader.video_name == "" or self.video_loader.video_name_2 == "":
            QMessageBox.warning(self, "無法播放影片", "請讀取影片!")
            return
        if self.video_loader.is_loading:
            QMessageBox.warning(self, "影片讀取中", "請稍等!")
            return
        if self.video_loader.total_frames is None or self.video_loader.total_frames <= 0:
            QMessageBox.warning(self, "無法播放影片", "影片尚未準備完成，請稍後再試!")
            return
        self.is_play = not self.is_play
        self.ui.playBtn.setText("||" if self.is_play else "▶︎")
        if self.is_play:
            # 開始播放時自動啟用骨架檢測
            if (not self.single_video_mode and not self._analysis_finalized
                    and not self._poses_prescanned):
                self.ui.skeletonVideoCheckBox.setCheckState(2)
            self.playFrame(self.ui.frameSlider.value())
        else:
            if hasattr(self, "_play_timer") and self._play_timer.isActive():
                self._play_timer.stop()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize and obj is self.ui.RoiLabel:
            self._fit_rapsodo_preview()  # the box grew or shrank (window, rows shown or hidden)
        # Application-wide filters also see typing in other tabs and dialogs.
        focus = QApplication.focusWidget()
        editing = isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox))
        if (event.type() == QEvent.KeyPress and self.isVisible()
                and QApplication.activeWindow() == self.window() and not editing):
            handler = self._global_key_handlers.get(event.key())
            if handler is not None:
                handler()
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        super().keyPressEvent(event)

    def playFrame(self, start_num:int=0):
        """Start playing frames using a timer instead of blocking calls."""
        if self.video_loader.total_frames is None or self.video_loader.total_frames <= 0:
            return
        if not hasattr(self, "_play_timer"):
            self._play_timer = QTimer()
            self._play_timer.timeout.connect(self._playNextFrame)

        self._current_play_frame = start_num
        self._play_timer.start(self._get_play_interval_ms())

    def _stop_playback(self):
        if hasattr(self, "_play_timer"):
            self._play_timer.stop()
        self.is_play = False
        self.ui.playBtn.setText("▶︎")

    def _playNextFrame(self):
        """Internal method to play the next frame."""
        total_frames = self.video_loader.total_frames if self.video_loader.total_frames is not None else 0
        if not self.is_play or total_frames <= 0 or self._current_play_frame >= total_frames:
            if hasattr(self, "_play_timer"):
                self._play_timer.stop()
            if self.is_play and not self._video_end_pending:
                if total_frames <= 0 or self.video_loader.is_loading:
                    # Another video is loading: no 「請稍等」 box, whose event loop would run
                    # the new video's setup underneath it.
                    self._stop_playback()
                else:
                    self.playBtnClicked()
            return

        if self.ui.frameSlider.value() == self._current_play_frame:
            self.analyzeFrame()  # setValue(0) emits nothing when already at 0.
        else:
            self.ui.frameSlider.setValue(self._current_play_frame)
        self._current_play_frame += 1

    def _get_play_interval_ms(self) -> int:
        """Compute playback interval based on video fps and UI playback rate."""
        if getattr(self, '_fast_analysis', False):
            return 0  # Reanalysis is independent of the slow-motion playback rate.
        base_fps = self.video_loader.video_fps if self.video_loader.video_fps else 60
        try:
            rate = float(self.ui.slowMotionInput.currentText())
        except Exception:
            rate = 1.0
        rate = max(rate, 0.01)
        interval_ms = int(1000 / (base_fps * rate))
        return max(interval_ms, 1)

    def videoSilder(self, visible:bool):
        elements = [
            self.ui.backKeyBtn,
            self.ui.playBtn,
            self.ui.forwardKeyBtn,
            self.ui.frameSlider,
            self.ui.frameNumLabel
        ]
        elements.append(self.reanalyze_button)
        
        for element in elements:
            element.setVisible(visible)

    def checkBox(self, visible:bool):
        elements = [
            # self.ui.showSkeletonCheckBox,
            # self.ui.showBboxCheckBox,

            self.ui.selectCheckBox,
            self.ui.selectKptCheckBox,
            self.ui.skeletonVideoCheckBox,
            self.ui.recordCheckBox,
        ]
        
        for element in elements:
            element.setVisible(visible)

    def groupBox(self, visible:bool):
        elements = [
            self.ui.groupBox
        ]
        
        for element in elements:
            element.setVisible(visible)

    def changePitcher(self):
        """Change the pitcher based on input value. 9: "左腕", 10: "右腕","""
        kpt_id = 10 if self.ui.pitchInput.isChecked() else 9
        hand = "right" if kpt_id == 10 else "left"
        handler = getattr(self, "pitch_hand_handler", None)
        if handler is not None and not handler(hand):
            return
        self.camera.pitch_hand = hand
        self.pose_estimater_2.setKptId(kpt_id)
        for estimator in (self.pose_estimater, self.pose_estimater_2):
            estimator.setPitchHandId(kpt_id)
        self.apply_pitch_hand(hand)
        # 重置投球計數
        self.pitchCount = 0
        self.ui.PitchCountLabel.setText(f"{self.pitchCount}")

    def apply_pitch_hand(self, hand):
        self.pitching_analyzer.set_hand(hand)
        detector = getattr(self, 'hand_detector', None)
        if detector is not None and detector.hand != hand:
            detector.set_hand(hand)
        self._clear_auto_hand_status()  # an earlier detection's message no longer applies
        side = "右" if hand == "right" else "左"
        self.ui.BR_label_2.setText(f"{side}手腕速度:\n出手點距離:")
        if getattr(self, '_analysis_hand', hand) != hand:
            self.is_play = False
            self.ui.playBtn.setText('▶')
            if getattr(self, '_play_timer', None) is not None:
                self._play_timer.stop()
            self.pose_analyzer.reset()
            self.pose_analyzer_2.reset()
            self.resetPhaseDetection()
            for drawer in (self.image_drawer, self.image_drawer_2):
                drawer.stride_distance = drawer.extension_distance = None
            if getattr(self, 'overlay', None) is not None:
                self.overlay.hide()
                self.overlay.deleteLater()
                self.overlay = None
            self._analysis_finalized = False
            self._analysis_dirty = True
            self._render_keyframe_results()
            if self.is_video and self.video_loader.total_frames:
                self.updateFrame(frame_num=self.ui.frameSlider.value())
        self._analysis_hand = hand
        if hasattr(self, 'pose_analyzer_2'):
            self._apply_side_scale()

    def _apply_side_scale(self, context=None):
        """Centimetres per side-image pixel for 2D stride, release distance and wrist speed.

        The value saved with the recording (recording_context.json) wins, so a replay
        keeps the scale of the venue it was recorded at; otherwise this venue's side
        camera distance / side fx. None when neither is known: no cm values are shown.
        """
        hand = 'right' if self.ui.pitchInput.isChecked() else 'left'
        if context is None and getattr(self.video_loader, 'folder_path', None):
            try:
                context = read_recording_context(self.video_loader.folder_path)
            except (OSError, ValueError):
                context = None
        scale = None
        if context and context.get('pitch_hand') == hand:
            try:
                saved = float(context.get('side_cm_per_px'))
                scale = saved if np.isfinite(saved) and saved > 0 else None
            except (TypeError, ValueError):
                scale = None
        if scale is None:
            scale = side_cm_per_px(hand)
        self.pose_analyzer_2.cm_per_px = self.image_drawer_2.cm_per_px = scale
        self.pose_analyzer.cm_per_px = self.image_drawer.cm_per_px = None  # front camera: no scale
        tip = "" if scale else "沒有側面相機距離或側面內參，2D 跨步距離、出手點距離與手腕速度不換算公分。"
        for label in (self.ui.FC_label, self.ui.BR_label):
            label.setToolTip(tip)
        self.side_cm_per_px = scale
        return scale

    def onPitcherIDConfirmed(self):
        """當按下 PitcherID 的 OK 按鈕時觸發（空白時錄影存到 UnNamed）"""
        self._fill_unnamed()
        self.changePitcher()

    def _fill_unnamed(self):
        """An unregistered pitcher without an English name is UnNamed, shown as such."""
        if self.current_player is None and not self.ui.PitcherID.text().strip():
            self.ui.PitcherID.setText(UNNAMED)

    FRONT_DETECT_EVERY = 3  # 投球分析中正面骨架每幾幀偵測一次
    LIVE_TITLES = ('正面 CF', '側面 CS')
    REPLAY_TITLES = ('側面 CS', '側面骨架')

    LIVE_SIDEBAR_TAB = "即時"

    def is_live(self):
        """The right sidebar chooses the layout: its 「即時」 tab shows the cameras, the other
        tabs (回放, 關鍵幀標註) the replay layout, whatever is open or loaded."""
        tabs = self.ui.tabWidget
        return tabs.tabText(tabs.currentIndex()) == self.LIVE_SIDEBAR_TAB

    def _sidebar_changed(self, _index):
        self.apply_view_mode()
        if self.is_video and self.video_loader.total_frames:
            self.updateFrame(frame_num=self.ui.frameSlider.value())
        elif not self.is_video and hasattr(self, '_last_display_frames'):
            self.updateFrame(*self._last_display_frames)
        if self.is_live():
            self._show_live_tablet()
        elif self.video_loader.video_name and not self.is_auto_recorded_video:
            self.onRapsodoSpinChanged(self.ui.spinBox.value())  # the replayed pitch's Rapsodo

    def apply_view_mode(self):
        """「即時」 tab: front CF left, side CS right, skeletons optional (on, both views, while
        the pitch analysis runs). Other tabs: side CS raw left, side skeleton right; the skeleton
        box only mirrors the analysis and cannot be clicked."""
        live = self.is_live()
        for label, text in zip(self.ui.view_titles, self.LIVE_TITLES if live else self.REPLAY_TITLES):
            label.setText(text)
        self._apply_rapsodo_mode(live)
        box = self.ui.showSkeletonCheckBox
        analysing = live and self.ui.startPitchCheckBox.isChecked()
        box.setEnabled(live and not analysing)
        box.setToolTip("投球分析中固定顯示兩邊骨架" if analysing else
                       "" if live else "回放時骨架隨「分析」顯示，不能手動切換")

    def toggleCamera(self, state:int):
        """Toggle the camera on/off based on checkbox state."""
        try:
            self._toggle_camera(state)
        finally:
            self.apply_view_mode()

    def _toggle_camera(self, state:int):
        if state == 2 and self.single_video_scan_running:
            self.ui.cameraCheckBox.blockSignals(True)
            self.ui.cameraCheckBox.setChecked(False)
            self.ui.cameraCheckBox.blockSignals(False)
            return  # A scan owns the pose estimators; wait for it to finish.
        if state == 2:
            self.reset()
            if not self.video_loader.is_loading:
                # The last clip's frames (about 7 GB after a pitch) are not shown live, and the
                # camera's 3-second buffer and the next pitch need that memory.
                self.video_loader.reset()
            self.ui.selectCheckBox.setCheckState(0)
            self.ui.showSkeletonCheckBox.setCheckState(0)
            self.ui.skeletonVideoCheckBox.setCheckState(0)
            self.ui.selectKptCheckBox.setCheckState(0)
            self.is_video = False
            self._manual_keyframes = {}  # Labels belong to a loaded video, not the live camera.
            before_open = getattr(self, "before_camera_open", None)
            if before_open is not None:
                before_open()  # e.g. let a camera scan finish first
            error = None
            with busy(self.ui.cameraCheckBox):
                try:
                    frame_width, frame_height, fps = self.camera.toggleCamera(True)
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
            if error is not None:
                self.ui.cameraCheckBox.setChecked(False)  # closes whatever opened before the failure
                QMessageBox.warning(self, "無法連接相機", error)
                return
            self.camera_fps = fps if fps else 60
            self.model.setImageSize((frame_width, frame_height))
            self._set_resolution_text(f"(0, 0) - ({frame_width} x {frame_height}), FPS: {fps}")
            timer_interval_ms = max(10, int(1000 / max(1, self.camera_fps)))
            self.timer.start(timer_interval_ms)
            self.videoSilder(visible=False)
        else:
            if self.ui.recordCheckBox.isChecked():
                # Save a manual recording first: its frames are released with the camera.
                self.ui.recordCheckBox.setCheckState(0)
            # Analysis needs the camera; a closed camera ends it (not a recording in progress).
            self.ui.startPitchCheckBox.setCheckState(0)
            if self.camera is not None:
                self.camera.toggleCamera(False)
            # A pitch clip still being collected ends with the camera; it must not keep the
            # window "recording" (that blocks switching hand and venue).
            self.is_auto_recording = False
            if self.timer is not None:
                self.timer.stop()

            self.view_scene.clear()
            self.view_scene_2.clear()
            self.ui.selectCheckBox.setCheckState(0)
            self.ui.showSkeletonCheckBox.setCheckState(0)
            self.ui.skeletonVideoCheckBox.setCheckState(0)
            self.is_video = True
            self.videoSilder(visible=True)
            
            # 清理 GPU 記憶體
            if self.model is not None:
                self.model.clear_gpu_cache()

    def togglePitching(self, state):
        if state == 2:
            if not self.ui.cameraCheckBox.isChecked():
                self.ui.startPitchCheckBox.setCheckState(0)
                QMessageBox.warning(self, "無法開始投球模式", "請先連接相機")
                return
            # The analysis shows (and needs) the skeletons on both views.
            if not self.ui.showSkeletonCheckBox.isChecked():
                self.ui.showSkeletonCheckBox.setCheckState(2)
             
            self.is_pitching = True
            self.hand_detector.reset()
            self.ui.StateLabel.setText("開始投球!")
            self.ui.StateLabel.setStyleSheet("color: white;background-color: red; font-weight: bold;")
        else:
            self.is_pitching = False
            self.ui.StateLabel.setText(" ")
            self.ui.StateLabel.setStyleSheet("color: black;")
        self.apply_view_mode()

    def toggleRecord(self, state:int):
        """Start or stop video recording."""
        if state == 2:
            self.startRecording()
        else:
            if self.camera is None:
                return
            recorder = self.camera.stop_recording()
            if recorder is None:
                return
            if recorder.phase == "failed":
                # Its failed signal shows the reason; there is nothing to write.
                self.ui.RecordStatelabel.setText("影片寫入失敗")
                self.ui.RecordStatelabel.setToolTip(recorder.error)
                return
            print(f"[Record] 停止手動錄影（{recorder.seconds():.1f} 秒），背景寫成影片")
            if recorder.phase != "saved":  # a saved one has already said so
                self.ui.RecordStatelabel.setText(f"{WRITING_TEXT} {recorder.percent}%")
                self.ui.RecordStatelabel.setToolTip(recorder.paths[0])

    def _start_writer(self, writer):
        """Start a background video writer and keep it until it has finished: a running QThread
        whose last reference goes (the next recording stopped while this one is still being
        written) ends the whole process."""
        self._writers = [w for w in self._writers if not w.isFinished()] + [writer]
        writer.start()

    def _keep_manual_recorder(self, recorder):
        """Connected before the recording starts, so even an early failure is shown; kept until
        its videos are written (see _start_writer)."""
        recorder.progress.connect(self._show_write_progress)
        recorder.saved.connect(self.onManualWriteFinished)
        recorder.failed.connect(self.onVideoWriteError)
        self._writers = [w for w in self._writers if not w.isFinished()] + [recorder]

    def _show_write_progress(self, percent):
        """Video writing progress, unless the label has moved on to something else."""
        if self.ui.RecordStatelabel.text().startswith(WRITING_TEXT):
            self.ui.RecordStatelabel.setText(f"{WRITING_TEXT} {percent}%")

    def onManualWriteFinished(self, front="", side="", frames=0, fps=0.0):
        self.ui.RecordStatelabel.setText(SAVED_TEXT)
        if front:
            self.ui.RecordStatelabel.setToolTip("\n".join((front, side, f"{frames} 幀，{fps:.1f} FPS")))
        self.load_video_list(str(RECORD_DIR))

    def saveCalibrationSnapshot(self):
        """把目前的校正值存進這筆錄影的資料夾，3D 分頁日後依此重建。"""
        thread = getattr(self.camera, 'video_thread', None)
        front_sn = getattr(thread, 'serial_front', None)
        side_sn = getattr(thread, 'serial_side', None)
        try:
            context = save_recording_context(self.output_dir, self.camera.pitch_hand, front_sn, side_sn,
                                             pitcher=getattr(self, '_recording_pitcher', None))
            ok = bool(context["calibrations"])
            msg = "；".join(context["warnings"]) or "已儲存左右投相機資訊與可用的校正快照"
        except Exception as e:
            ok, msg = False, str(e)
        print(f"[Calibration] {msg}" if ok else f"[Calibration] 未存校正快照：{msg}")

    def set_current_player(self, player):
        """Registered player from the roster, or None to use the typed PitcherID."""
        changed = (player or {}).get("code") != (self.current_player or {}).get("code")
        self.current_player = player
        self.ui.PitcherID.setReadOnly(player is not None)
        self.ui.addPitcherButton.setEnabled(player is None)
        if player is not None:
            self.ui.PitcherID.setText(player["code"])
        elif changed:
            # Back to 「未登記」: the previous player's name must not stay (the recordings would go
            # into that player's folder); an unnamed pitcher is UnNamed.
            self.ui.PitcherID.setText(UNNAMED)
        self._fill_unnamed()
        # The venue is not taken from the roster: it also selects the venue's calibration.
        if changed:
            self._clear_auto_hand_status()  # a detection's message was about the previous pitcher
            # Replay follows the chosen player; it can still be changed there by hand.
            self.select_replay_pitcher(player["code"] if player else REPLAY_ALL)
            self.pitchCount = 0
            self.ui.PitchCountLabel.setText(f"{self.pitchCount}")

    def _build_venue_row(self):
        """場地 menu under the player row; recordings go to Record/<venue code>/..."""
        self.venueCombo = QComboBox()
        for venue in VENUES:
            self.venueCombo.addItem(f"{venue}（{VENUE_CODES[venue]}）", venue)
        self.venueCombo.setToolTip("這次錄影的場地：決定存檔資料夾 Record/<場地代碼>/<日期>/<選手英文名>/，"
                                   "也切換成這個場地的相機配置與內參。")
        self.venueCombo.setCurrentIndex(self.venueCombo.findData(DEFAULT_VENUE))
        self.venue_handler = None  # set by the main window, which keeps every venue menu in step
        self.venueCombo.currentIndexChanged.connect(self._venue_menu_changed)
        row = QHBoxLayout()
        self.venueLabel = QLabel("場地")
        row.addWidget(self.venueLabel)
        row.addWidget(self.venueCombo, 1)
        self.ui.verticalLayout_10.insertLayout(0, row)  # above the player row

    def set_venue(self, venue):
        """Show the venue chosen elsewhere, without asking the main window again."""
        self.venueCombo.blockSignals(True)
        self.venueCombo.setCurrentIndex(self.venueCombo.findData(venue))
        self.venueCombo.blockSignals(False)
        changed = venue != getattr(self, "_venue", None)
        self._venue = venue
        if changed:
            self.select_replay_pitcher(REPLAY_ALL)  # the replay list follows the venue

    def _venue_menu_changed(self):
        venue = self.venueCombo.currentData()
        if self.venue_handler is not None and not self.venue_handler(venue):
            self.set_venue(getattr(self, "_venue", DEFAULT_VENUE))  # switch refused (e.g. recording)
        else:
            changed = venue != getattr(self, "_venue", None)
            self._venue = venue
            if changed:
                self.select_replay_pitcher(REPLAY_ALL)

    def current_venue(self):
        return getattr(self, "_venue", None) or (self.venueCombo.currentData() if hasattr(self, "venueCombo")
                                                 else DEFAULT_VENUE)

    def _prepare_recording_paths(self, start_time=None):
        """Create this pitch's folder and file names; P number continues today's numbering.

        Record/<venue code>/<date>/<code>/<date_time>_P<nn>/, where the time is the clip's
        first frame (start_time) or now. <code> is the player's English name without spaces;
        an unregistered pitcher uses the typed English name, or UnNamed when it is empty.
        """
        player = self.current_player
        typed = self.ui.PitcherID.text().strip()
        # The name becomes a folder name, so keep it ASCII (OpenCV cannot open Chinese paths).
        pitcher_id = player["code"] if player else (name_to_code(typed) or UNNAMED)
        venue = self.venueCombo.currentData()
        now = start_time or datetime.now()
        current_date = now.strftime("%Y%m%d")
        current_time = now.strftime("%Y%m%d_%H%M")
        folder = pitcher_folder(venue, current_date, pitcher_id, RECORD_DIR)
        pitch_no = next_pitch_number(folder)
        stem = f'{current_time}_{pitcher_id}_P{pitch_no:02d}'
        self.output_dir = str(folder / f'{current_time}_P{pitch_no:02d}')
        os.makedirs(self.output_dir, exist_ok=True)
        self._recording_pitcher = dict(player) if player else {"code": pitcher_id, "name": typed}
        self._recording_pitcher["pitch_number"] = pitch_no
        self._recording_pitcher["recording_venue"] = venue
        self.saveCalibrationSnapshot()
        self.video_filename = os.path.join(self.output_dir, f'CF_{stem}.mp4')
        self.video_filename_2 = os.path.join(self.output_dir, f'CS_{stem}.mp4')

    def startRecording(self):
        """Start recording the video."""
        if self.camera is None or self.camera.video_thread is None or self.camera.is_recording:
            self.ui.recordCheckBox.setCheckState(0)
            return
        # Asked before the pitch folder is made: a refused recording must not leave an empty
        # folder behind or use up a pitch number.
        reason = self.camera.recording_refusal(str(RECORD_DIR))
        if not reason:
            self._prepare_recording_paths()
            if not self.camera.startRecording(self.video_filename, self.video_filename_2,
                                              on_ready=self._keep_manual_recorder):
                reason = self.camera.record_error or "相機未連接。"
        if reason:
            self.ui.recordCheckBox.blockSignals(True)
            self.ui.recordCheckBox.setCheckState(0)
            self.ui.recordCheckBox.blockSignals(False)
            self.ui.RecordStatelabel.setText("無法錄影")
            self.ui.RecordStatelabel.setToolTip(reason)
            QMessageBox.warning(self, "無法錄影", reason)
            return
        self._shown_record_second = None
        self.ui.RecordStatelabel.setText("手動錄影中 00:00")
        self.ui.RecordStatelabel.setToolTip(self.output_dir)
        print("[Record] 開始手動錄影（全幀率，錄影中寫入硬碟，沒有長度上限）")

    def startTabletCapture(
        self,
        output_dir: str = None,
        prefix: str = "tablet",
        enable_ocr: bool = True,
        ocr_json_output: str = None,
        ocr_player: str = "1",
        ocr_sample_every_n_frames: int = 10,
    ):
        """啟動平板畫面擷取背景線程（來源是 tablet_source；沒有來源就不啟動）。"""
        if self._isTabletCaptureRunning() or self.tablet_source is None:
            return False

        self.tablet_capture_latest_roi_frames_save = {}

        output_dir = output_dir or str(RAPSODO_DATA_DIR)
        self.tablet_capture_thread = TabletImageCaptureThread(
            output_dir=output_dir,
            prefix=prefix,
            enable_ocr=enable_ocr,
            ocr_json_output=ocr_json_output,
            ocr_player=ocr_player,
            ocr_sample_every_n_frames=ocr_sample_every_n_frames,
            velocity_unit=self.tabletUnitCombo.currentData() or "kph",
        )
        self.tablet_capture_thread.image_saved.connect(lambda p: print(f"[TabletCapture] saved: {p}"))
        self.tablet_capture_thread.roi_frame_ready.connect(self.onTabletCaptureRoiFrame)
        self.tablet_capture_thread.ocr_data_ready.connect(self.onTabletCaptureMetrics)
        self.tablet_capture_thread.error.connect(lambda e: print(f"[TabletCapture] error: {e}"))
        self.tablet_capture_thread.status.connect(self._show_tablet_status)
        self.tablet_capture_thread.start()

        self.tablet_capture_thread.configure_source(
            source=self.tablet_source,
            roi=self._tablet_rois(),
            capture_every_n_frames=self.tablet_capture_every_n_frames,
            device_name=self.tablet_source_name,
        )
        print(f"[TabletCapture] started: {output_dir}, OCR={'ON' if enable_ocr else 'OFF'}")
        return True

    def stopTabletCapture(self):
        """停止平板畫面擷取背景線程。"""
        thread = self.tablet_capture_thread
        if thread is None:
            return
        thread.stop()
        self.tablet_capture_thread = None
        print("[TabletCapture] stopped")

    def _init_tablet_source(self):
        """At start: the card chosen last time, or else the first capture card plugged in."""
        self._tablet_devices = list_video_devices()
        remembered = load_source()
        choice = pick_device(self._tablet_devices, remembered)
        self.tablet_source, self.tablet_source_name = choice if choice else (None, remembered or None)
        self._fill_tablet_sources()
        if choice:
            self.startTabletCapture()
        elif remembered != "":
            self._show_tablet_status("沒有找到擷取卡：接上後在「來源」選擇。")

    def _refresh_tablet_sources(self):
        self._tablet_devices = list_video_devices()
        self._fill_tablet_sources()

    def _fill_tablet_sources(self):
        """「不使用」 and the video devices, the one in use selected; a remembered card that is
        not plugged in stays listed as such."""
        combo = self.tabletSourceCombo
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem("不使用", "")
            for index, name in self._tablet_devices:
                combo.addItem(f"{index}：{name}", name)
            name = self.tablet_source_name or ""
            if name and combo.findData(name) < 0:
                combo.addItem(f"{name}（未接上）", name)
            combo.setCurrentIndex(max(0, combo.findData(name)))
        finally:
            combo.blockSignals(False)

    def _tablet_source_chosen(self, position):
        name = self.tabletSourceCombo.itemData(position) or ""
        save_source(name)
        choice = next(((index, device) for index, device in self._tablet_devices if device == name), None)
        self.tablet_source, self.tablet_source_name = choice if choice else (None, name or None)
        self.tablet_capture_latest_roi_frames_save = {}
        self.tablet_capture_latest_metrics = None
        self._ball_candidate = None
        if self.is_live():
            self._set_rapsodo_preview([])
            self._show_tablet_metrics(None)
        if not self._isTabletCaptureRunning():
            self.startTabletCapture()
        else:  # switch without waiting for the thread (it may be in the middle of an OCR read)
            self.tablet_capture_thread.configure_source(
                source=self.tablet_source, roi=self._tablet_rois(),
                capture_every_n_frames=self.tablet_capture_every_n_frames,
                device_name=self.tablet_source_name)
        if self.tablet_source is None:
            self._show_tablet_status("擷取卡沒有接上。" if name else "")

    def _tablet_unit_chosen(self, position):
        unit = self.tabletUnitCombo.itemData(position) or "kph"
        save_velocity_unit(unit)
        if self._isTabletCaptureRunning():
            self.tablet_capture_thread.set_velocity_unit(unit)  # the screen is read again in it

    def _tablet_rois(self):
        rois = [self.tablet_capture_roi]
        if self.tablet_capture_roi_2 is not None and self.tablet_capture_roi_3 is not None:
            rois += [self.tablet_capture_roi_2, self.tablet_capture_roi_3]
        return rois[0] if len(rois) == 1 else rois

    def _show_tablet_status(self, text):
        self.tabletStatusLabel.setText(text)
        self.tabletStatusLabel.setVisible(bool(text) and self.is_live())

    def _add_live_ball_center(self, center):
        """Keep where Rapsodo's pitch marker settles: a point counts once it has stayed put for
        3 samples (the ball flying in is not a pitch location), and only when it moved."""
        try:
            point = (int(center[0]), int(center[1]))
        except (TypeError, ValueError, IndexError):
            return
        near = lambda a, b: abs(a[0] - b[0]) <= 4 and abs(a[1] - b[1]) <= 4
        candidate, samples = self._ball_candidate or (point, 0)
        samples = samples + 1 if near(candidate, point) else 1
        self._ball_candidate = (point, samples)
        if samples == 3 and not (self.ball_center_live and near(self.ball_center_live[-1], point)):
            self.ball_center_live.append(point)
            del self.ball_center_live[:-100]

    def onTabletCaptureRoiFrame(self, roi_frame):
        """A crop of the Rapsodo screen from the background capture: kept for the pitch JSON,
        shown while the 「即時」 tab is open (the other tabs show the replayed pitch)."""
        if roi_frame is None:
            return
        roi_index, frame = 0, roi_frame
        if isinstance(roi_frame, dict):
            roi_index = int(roi_frame.get('roi_index', 0))
            frame = roi_frame.get('frame')
            if roi_index == 0 and roi_frame.get('ball_center') is not None:
                self._add_live_ball_center(roi_frame['ball_center'])
        if frame is None:
            return
        self.tablet_capture_latest_roi_frames_save[roi_index] = frame
        # Draw once a whole set of crops has arrived.
        if self.is_live() and roi_index == max(self.tablet_capture_latest_roi_frames_save):
            self._show_live_tablet()

    def _show_live_tablet(self):
        """The latest Rapsodo crops (earlier pitch locations circled green) and numbers."""
        frames = dict(self.tablet_capture_latest_roi_frames_save)
        if not frames and self.tablet_capture_latest_metrics is None:
            return
        if 0 in frames:
            frame = frames[0] = frames[0].copy()
            for cx, cy in self.ball_center_live[:-1]:
                if 0 <= cx < frame.shape[1] and 0 <= cy < frame.shape[0]:
                    cv2.circle(frame, (cx, cy), 6, (0, 255, 0), 2)
        self._show_tablet_metrics(self.tablet_capture_latest_metrics)
        self._set_rapsodo_preview([frames[index] for index in sorted(frames)])

    def onRapsodoSpinChanged(self, selected_pitch_idx: int):
        """依 spinBox 的球次更新回放 ROI：顯示第 N 球到 current_idx。
        
        - is_auto_recorded_video=True 時：使用實時 ROI 帧（onTabletCaptureRoiFrame）
        - is_auto_recorded_video=False 時：從 JSON 加載 ROI 圖像並繪製軌跡點（display_roi_from_json）
        """
        if self.rapsodo_end_idx < self.rapsodo_start_idx:
            self.ROIidx = 0
            return

        selected_pitch_idx = max(self.rapsodo_start_idx, min(selected_pitch_idx, self.rapsodo_end_idx))
        # 轉成 ball_center 的起始索引（0-based）
        self.ROIidx = max(0, min(selected_pitch_idx - self.rapsodo_start_idx, len(self.ball_center)))

        # 實時錄制模式：使用平板實時 ROI 帧
        if self.is_auto_recorded_video:
            if self.is_live():
                self._show_live_tablet()
        else:
            # 回放模式：從 JSON 加載 ROI 圖像和軌跡點
            try:
                if not self.video_loader.video_name:
                    return
                # 構建 JSON 路徑（與 play_video_from_item 一致）
                rapsodo_json_path = os.path.join(
                    self.video_loader.folder_path, 
                    f"{os.path.splitext(os.path.basename(self.video_loader.video_name))[0]}_BRandRapsodo.json"
                )
                if os.path.exists(rapsodo_json_path):
                    # 調用 display_roi_from_json 顯示 JSON 中的 ROI 圖像和軌跡點
                    self.display_roi_from_json(
                        rapsodo_json_path, 
                        self.ui.RoiLabel, 
                        self.ui.RapsodoDataLabel, 
                        self.spin_direction_widget
                    )
                else:
                    print(f"[onRapsodoSpinChanged] JSON not found: {rapsodo_json_path}")
            except Exception as e:
                print(f"[onRapsodoSpinChanged] Error loading ROI from JSON: {e}")

    def onTabletCaptureMetrics(self, metrics: dict):
        """接收背景 OCR 數據（「即時」分頁才顯示）。"""
        self.tablet_capture_latest_metrics = metrics
        self._tablet_metrics_at = time.time()
        if self.is_live():
            self._show_tablet_metrics(metrics)

    def _show_tablet_metrics(self, metrics):
        self.ui.RapsodoDataLabel.setText(self._rapsodo_text(metrics) if metrics else "")
        self.spin_direction_widget.setDirection(metrics.get('spin_direction') if metrics else None)

    def _isTabletCaptureRunning(self) -> bool:
        return self.tablet_capture_thread is not None and self.tablet_capture_thread.isRunning()

    def toggleSelect(self, state:int):
        """Select a person based on checkbox state."""
        if state == 2:
            if not self.ui.showSkeletonCheckBox.isChecked():
                self.ui.selectCheckBox.blockSignals(True)
                self.ui.selectCheckBox.setCheckState(0)
                self.ui.selectCheckBox.blockSignals(False)
                QMessageBox.warning(self, "無法選擇人", "請選擇顯示人體骨架!")
                return
            self.person_selector = PersonSelector()
            self.person_selector_2 = PersonSelector()
            frame_num = self.ui.frameSlider.value() if self.is_video else None
            search_person_df = self.pose_estimater.getPersonDf(frame_num=frame_num) if frame_num is not None else self.pose_estimater.pre_person_df
            search_person_df_2 = self.pose_estimater_2.getPersonDf(frame_num=frame_num) if frame_num is not None else self.pose_estimater_2.pre_person_df
            self.person_selector.select(search_person_df = search_person_df)
            self.person_selector_2.select(search_person_df = search_person_df_2)
            self.pose_estimater.setPersonId(self.person_selector.selected_id)
            self.pose_estimater_2.setPersonId(self.person_selector_2.selected_id)
        else:
            self.pose_estimater.setPersonId(None)
            self.pose_estimater_2.setPersonId(None)
            self.person_selector = None
            self.person_selector_2 = None

    def toggleKptSelect(self, state:int):
        """Toggle keypoint selection and trajectory visualization."""  
        if state ==2:
            if not self.ui.selectCheckBox.isChecked():
                self.ui.selectKptCheckBox.blockSignals(True)
                self.ui.selectKptCheckBox.setCheckState(0)
                self.ui.selectKptCheckBox.blockSignals(False)
                QMessageBox.warning(self, "無法選擇關節點", "請選擇人!")
                return
            self.kpt_selector = KptSelector()
            self.pose_estimater.setKptId(10)
            self.pose_estimater_2.setKptId(10)
            self.image_drawer.setShowTraj(True)
            self.image_drawer_2.setShowTraj(True)
        else:
            self.kpt_selector = None
            self.pose_estimater.setKptId(None)
            self.pose_estimater_2.setKptId(None)
            self.pose_estimater.clearKptBuffer()
            self.pose_estimater_2.clearKptBuffer()
            self.image_drawer.setShowTraj(False)
            self.image_drawer_2.setShowTraj(False)

    def toggleShowSkeleton(self, state:int):
        """Toggle skeleton detection and FPS control."""
        if state == 2 and self.ui.recordCheckBox.isChecked():
            self.ui.showSkeletonCheckBox.blockSignals(True)
            self.ui.showSkeletonCheckBox.setCheckState(0)
            self.ui.showSkeletonCheckBox.blockSignals(False)
            QMessageBox.warning(self, "無法顯示人體骨架!", "正在錄影中!")
            return
        is_checked = state == 2
        if not is_checked:
            self.ui.selectKptCheckBox.blockSignals(True)
            self.ui.selectKptCheckBox.setCheckState(0)
            self.ui.selectKptCheckBox.blockSignals(False)
            self.ui.selectCheckBox.blockSignals(True)
            self.ui.selectCheckBox.setCheckState(0)
            self.ui.selectCheckBox.blockSignals(False)
            
        self.pose_estimater.setDetect(is_checked)
        self.pose_estimater_2.setDetect(is_checked)
        self.image_drawer.setShowSkeleton(is_checked)
        self.image_drawer_2.setShowSkeleton(is_checked)
        # if self.camera is not None and not self.is_video:
        #     self.camera.setFPSControl(30 if is_checked else 15)

    def toggleSkeletonVideo(self, state:int):
        if state==2:
            # Loading a video initializes state once. Replaying/enabling the
            # checkbox must not reload/reset MER, BR or recursively start play.
            self.pose_estimater.setDetect(True)
            self.pose_estimater_2.setDetect(True)
            self.image_drawer.setShowSkeleton(True)
            self.image_drawer_2.setShowSkeleton(True)
            self.ui.showSkeletonCheckBox.blockSignals(True)
            self.ui.showSkeletonCheckBox.setCheckState(2)
            self.ui.showSkeletonCheckBox.blockSignals(False)
            if self.single_video_mode and self.pose_estimater_2.person_df.empty:
                self.scan_single_video_keyframes()
        else:
            self.pose_estimater.setDetect(False)
            self.pose_estimater_2.setDetect(False)

    def toggleShowBbox(self, state:int):
        """Toggle bounding box visibility."""
        self.image_drawer.setShowBbox(state == 2)
        self.image_drawer_2.setShowBbox(state == 2)

    def toggleShowGrid(self, state:int):
        """Toggle gridline visibility."""
        self.image_drawer.setShowGrid(state == 2)
        self.image_drawer_2.setShowGrid(state == 2)

    def _get_frame_analysis_data(self, frame_num: int) -> dict:
        """獲取當前幀的所有分析數據
        
        Args:
            frame_num: 幀號
            
        Returns:
            包含所有速度和角度數據的字典
        """
        # 性能優化：使用緩存避免重複查詢
        if hasattr(self, '_analysis_data_cache') and frame_num in self._analysis_data_cache:
            return self._analysis_data_cache[frame_num]
        
        frame_data = {}
        
        # 從 DataFrame 直接提取該幀的數據
        if self.pose_analyzer_2.analyze_df.empty:
            return frame_data
        
        row = self.pose_analyzer_2.analyze_df[self.pose_analyzer_2.analyze_df['frame_number'] == frame_num]
        if row.empty:
            return frame_data
        
        # 提取 2D 速度（保留 NaN，避免不穩定點被誤判為 0.0）
        frame_data['ankle_speed_2d'] = float(row['ankle_speed_2d'].iloc[0]) if not pd.isna(row['ankle_speed_2d'].iloc[0]) else float('nan')
        frame_data['wrist_speed_2d'] = float(row['wrist_speed_2d'].iloc[0]) if not pd.isna(row['wrist_speed_2d'].iloc[0]) else float('nan')
        frame_data['elbow_angle_2d'] = float(row['elbow_angle_2d'].iloc[0]) if not pd.isna(row['elbow_angle_2d'].iloc[0]) else float('nan')

        # Use the throwing arm; retain the legacy JSON field name.
        angle_data = row['angle'].iloc[0]
        shoulder = "右肩外旋" if self.ui.pitchInput.isChecked() else "左肩外旋"
        if shoulder in angle_data:
            frame_data['right_shoulder_external_rotation_angle'] = angle_data[shoulder][0]
        else:
            frame_data['right_shoulder_external_rotation_angle'] = float('nan')

        landed_data = row['left_ankle_landed'].iloc[0]
        frame_data['left_ankle_landed'] = landed_data
        # 緩存結果（限制缓存大小以防止内存持续增长）
        if not hasattr(self, '_analysis_data_cache'):
            self._analysis_data_cache = {}
        
        self._analysis_data_cache[frame_num] = frame_data
        
        # 限制缓存只保留最近的50帧数据，防止无限增长
        if len(self._analysis_data_cache) > 50:
            oldest_key = min(self._analysis_data_cache.keys())
            del self._analysis_data_cache[oldest_key]
        
        return frame_data
    
    def _display_keyframe_image(self, frame_num: int, label_widget, keyframe_type: str = None):
        """擷取指定幀的圖像並顯示在指定的 QLabel/QGraphicsView 上
        
        Args:
            frame_num: 幀號
            label_widget: 顯示圖像的 widget (QLabel 或 QGraphicsView)
            keyframe_type: 關鍵幀類型
                - 'foot_contact': 腳部接觸幀
                - 'max_shoulder_er': 最大肩外旋幀
                - 'release': 釋放點幀
                - None: 不繪製分析信息
        """
        if (frame_num is None or not isinstance(frame_num, (int, np.integer))
                or not 0 <= frame_num < int(self.video_loader.total_frames or 0)):
            return False
        _ , frame_2 = self.video_loader.getVideoImage(frame_num)
        if frame_2 is None or frame_2.size == 0:
            return False
        drawed_img = frame_2.copy()
        
        # 如果指定了 keyframe_type，繪製相應的分析信息
        if keyframe_type is not None and hasattr(self.image_drawer_2, 'drawAngleInfo'):
            try:
                overlay = self.image_drawer_2.drawAngleInfo(frame_2.copy(), frame_num, keyframe_type=keyframe_type, start_frame=self.preparation_frame if self.preparation_frame is not None else 0)
                if overlay is not None and overlay.size:
                    drawed_img = overlay
            except Exception as exc:
                print(f"[Keyframe] Overlay failed at {frame_num}; showing original frame: {exc}")
        
        # 轉換為 QPixmap
        drawed_img = np.ascontiguousarray(drawed_img)
        h, w = drawed_img.shape[:2]
        bytesPerline = drawed_img.strides[0]
        qImg = QImage(drawed_img.data, w, h, bytesPerline, QImage.Format_RGB888).rgbSwapped().copy()
        pixmap = QPixmap.fromImage(qImg)
        
        # 根據 widget 類型显示
        if isinstance(label_widget, QLabel):
            # 縮放以適應 label 尺寸
            scaled_pixmap = pixmap.scaled(label_widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            label_widget.setPixmap(scaled_pixmap)
            label_widget.setScaledContents(False)
            label_widget.setAlignment(Qt.AlignCenter)
        elif isinstance(label_widget, QGraphicsView):
            # 使用 QGraphicsScene 显示
            scene = label_widget.scene()
            if scene is None:
                scene = QGraphicsScene(label_widget)
                label_widget.setScene(scene)
            else:
                scene.clear()
            scene.addPixmap(pixmap)
            scene.setSceneRect(pixmap.rect().x(), pixmap.rect().y(), pixmap.width(), pixmap.height())
            label_widget.fitInView(scene.sceneRect(), Qt.KeepAspectRatio)
        return True

    def display_roi_from_json(self, json_path, label_widget: QLabel, text_label: QLabel = None, direction_widget: SpinDirectionWidget = None):
        # 1. 讀取 JSON 檔案
        try:
            data = read_optional_json(json_path)
        except (OSError, ValueError) as exc:
            print(f"[Replay] Cannot read optional ROI JSON: {exc}")
            return False
        if not isinstance(data, dict):
            return False
        
        # 2. 取得 Base64 字串 (假設我們要看 roi_frame_1)
        base64_str = data.get("roi_frame_1")
        base64_str_2 = data.get("roi_frame_2")
        base64_str_3 = data.get("roi_frame_3")
        if not base64_str or not base64_str_2:
            print("找不到影像數據")
            return False

        # 3. 將 Base64 解碼回二進位 Bytes
        img_bytes = base64.b64decode(base64_str)
        img_bytes_2 = base64.b64decode(base64_str_2)
        img_bytes_3 = base64.b64decode(base64_str_3) if base64_str_3 else None

        # 4. 使用 QImage 直接讀取 Bytes
        # QImage.fromData 會自動偵測格式 (你在 export 時用的是 .png)
        q_img = QImage.fromData(img_bytes)
        q_img_2 = QImage.fromData(img_bytes_2)
        q_img_3 = QImage.fromData(img_bytes_3) if img_bytes_3 is not None else None

        def _normalize_points(points):
            if not points:
                return []
            if len(points) >= 2 and isinstance(points[0], (int, float)) and isinstance(points[1], (int, float)):
                return [points]
            return points

        # 5. 轉換為影像陣列後，補齊高度再用 np.hstack 串成預覽圖
        def _qimage_to_rgb_array(qimg: QImage) -> np.ndarray:
            qimg_rgb = qimg.convertToFormat(QImage.Format_BGR888)
            width = qimg_rgb.width()
            height = qimg_rgb.height()
            bytes_per_line = qimg_rgb.bytesPerLine()
            ptr = qimg_rgb.bits()
            ptr.setsize(qimg_rgb.byteCount())
            arr = np.frombuffer(ptr, np.uint8).reshape((height, bytes_per_line))[:, :width * 3]
            return arr.reshape((height, width, 3)).copy()

        frames = [
            _qimage_to_rgb_array(q_img),
            _qimage_to_rgb_array(q_img_2),
        ]
        if q_img_3 is not None and not q_img_3.isNull():
            frames.append(_qimage_to_rgb_array(q_img_3))

        ball_centers = getattr(self, 'ball_center', None) or _normalize_points(data.get('ball_center'))
        if ball_centers and frames:
            first_frame = frames[0]
            try:
                pts = list(ball_centers[self.ROIidx:-1])
            except Exception:
                pts = list(ball_centers)

            for pt in pts:
                try:
                    cx, cy = int(pt[0]), int(pt[1])
                except Exception:
                    continue
                if 0 <= cx < first_frame.shape[1] and 0 <= cy < first_frame.shape[0]:
                    cv2.circle(first_frame, (cx, cy), 6, (0, 0, 255), 2)

            try:
                lx, ly = int(ball_centers[-1][0]), int(ball_centers[-1][1])
                if 0 <= lx < first_frame.shape[1] and 0 <= ly < first_frame.shape[0]:
                    cv2.circle(first_frame, (lx, ly), 8, (255, 0, 0), 1)
            except Exception:
                pass

        self._set_rapsodo_preview(frames)  # same look as the live picture

        metrics = data.get("metrics") or {}  # null when the numbers were not read
        if text_label:
            text_label.setText(self._rapsodo_text(metrics))
            if direction_widget:
                direction_widget.setDirection(metrics.get('spin_direction', 'N/A'))

    def phaseDetection(self, frame_num: int):
        """階段檢測主方法
        
        執行順序：
        1. 獲取當前幀的分析數據
        2. 依序檢測各個投球階段
   """
        if frame_num <= getattr(self, '_last_phase_frame', -1):
            return
        self._last_phase_frame = frame_num
        if not hasattr(self, '_pitch_event_cache'):
            self._pitch_event_cache = PitchEventDetector()
        result = detect_pitch_events(self.pose_estimater_2.person_df,
            self.video_loader.video_fps, 'right' if self.ui.pitchInput.isChecked() else 'left',
            through_frame=frame_num, person_id=self.pose_estimater_2.person_id,
            cache=self._pitch_event_cache, revision=self.pose_estimater_2.pose_revision)
        previous = (self.foot_contact_frame, self.max_shoulder_angle_frame, self.wrist_speed_frame)
        self.preparation_frame, self.foot_contact_frame = result.preparation, result.fc
        self.max_shoulder_angle_frame, self.wrist_speed_frame = result.mer, result.br
        self.mer_locked, self.release_locked = result.mer_confirmed, result.br_confirmed
        self._auto_keyframes = {'fc': result.fc, 'mer': result.mer, 'br': result.br}
        self._auto_preparation = result.preparation
        self._apply_manual_keyframes()
        current = (self.foot_contact_frame, self.max_shoulder_angle_frame, self.wrist_speed_frame)
        if previous != current:
            self.max_shoulder_angle_value = -np.inf
            self.max_wrist_speed_after_er = -np.inf
            self.release_view_rendered = False
            self._render_keyframe_results()
        elif self.wrist_speed_frame is not None and frame_num == self.wrist_speed_frame + self._follow_frames():
            self._render_keyframe_results()
        self._update_phase_segments()

    # 跟隨期沒有偵測終點：BR 之後固定顯示這段時間（原本固定 7 幀，在 60 fps 約 0.12 s，
    # 180 fps 只剩 0.04 s）。它不是量測值，所以時間軸上不標秒數。
    FOLLOW_THROUGH_S = 0.12

    def _follow_frames(self):
        fps = self.video_loader.video_fps or self.camera_fps or 60
        return max(1, int(round(self.FOLLOW_THROUGH_S * fps)))

    def _update_phase_segments(self):
        # 設置顏色區段（僅加入有效區間）
        segments = []
        if self.preparation_frame is not None and self.foot_contact_frame is not None:
            segments.append((self.preparation_frame, self.foot_contact_frame, QColor("#1C7CDB"), "跨步"))
        if self.foot_contact_frame is not None and self.max_shoulder_angle_frame is not None:
            segments.append((self.foot_contact_frame, self.max_shoulder_angle_frame, QColor("#C90E0E"), "舉臂"))
        if self.max_shoulder_angle_frame is not None and self.wrist_speed_frame is not None:
            segments.append((self.max_shoulder_angle_frame, self.wrist_speed_frame, QColor("#F2A900"), "加速"))
        if self.wrist_speed_frame is not None:
            segments.append((self.wrist_speed_frame, self.wrist_speed_frame + self._follow_frames(),
                             QColor("#00AC2D"), "跟隨", False))
        
        # 更新 Slider 顏色覆蓋層
        overlay_fps = self.video_loader.video_fps if self.video_loader.video_fps else self.camera_fps
        if self.overlay is None:
            self.overlay = SliderColorOverlay(self.ui.frameSlider, segments, fps=overlay_fps)
        else:
            self.overlay.fps = overlay_fps
            self.overlay.updateSegments(segments)

    KEYFRAME_FIELDS = (('fc', 'foot_contact_frame', 'FC'),
                       ('mer', 'max_shoulder_angle_frame', 'MER'),
                       ('br', 'wrist_speed_frame', 'BR'))

    def _build_label_panel(self):
        box = QGroupBox("關鍵幀標註")
        layout = QVBoxLayout(box)
        hint = QLabel("移到正確畫面後按按鈕或 F / M / B，立即存檔並取代自動判定。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        # Follows the slider / A–D keys, so the frame being labelled is always visible.
        self.label_frame = QLabel("目前：—")
        self.label_frame.setStyleSheet('font-size: 16pt; font-weight: 700;')
        self.label_frame.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.label_frame)
        row = QHBoxLayout()
        self.label_buttons = {}
        for key, _, title in self.KEYFRAME_FIELDS:
            button = QPushButton(f"設為 {title}")
            button.clicked.connect(lambda checked=False, k=key: self.set_keyframe_label(k))
            row.addWidget(button)
            self.label_buttons[key] = button
        layout.addLayout(row)
        self.clear_labels_button = QPushButton("清除本球標註")
        self.clear_labels_button.clicked.connect(self.clear_keyframe_labels)
        layout.addWidget(self.clear_labels_button)
        self.label_status = QLabel("載入影片後即可標註。")
        self.label_status.setWordWrap(True)
        layout.addWidget(self.label_status)
        # Own sidebar tab beside 回放, so the replay list keeps its room.
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.addWidget(box)
        page_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(page)
        tabs = self.ui.tabWidget
        replay = next((i for i in range(tabs.count()) if tabs.tabText(i) == "回放"), tabs.count() - 1)
        tabs.insertTab(replay + 1, scroll, "關鍵幀標註")
        self.label_panel = box

    def _show_label_frame(self, frame_num):
        total = self.video_loader.total_frames
        if not total:
            self.label_frame.setText("目前：—")
            return
        fps = self.video_loader.video_fps or 60
        self.label_frame.setText(f"目前 第 {frame_num} 幀\n共 {total} 幀・{frame_num / fps:.2f} s")

    def _side_video(self):
        """(folder, stem, offset) of the side video; labels use its own frame indices."""
        loader = self.video_loader
        path = getattr(loader, 'video_path_2', None)
        if not path or not loader.total_frames:
            return None
        offset = 0 if self.single_video_mode else self.frame_offset
        return os.path.dirname(path), loader.video_name_2, offset

    def _load_keyframe_labels(self):
        self._manual_keyframes = {}
        self._auto_keyframes = {}
        side = self._side_video()
        if side is None:
            self.label_status.setText("載入影片後即可標註。")
            return
        folder, name, offset = side
        try:
            labels = load_labels(folder, name) or {}
        except (OSError, ValueError) as exc:
            self.label_status.setText(f"標註檔無法讀取：{exc}")
            return
        self._manual_keyframes = {key: frame + offset for key, frame in labels.items() if frame is not None}
        self._show_label_status()

    def _apply_manual_keyframes(self):
        for key, attr, _ in self.KEYFRAME_FIELDS:
            frame = self._manual_keyframes.get(key)
            if frame is not None:
                setattr(self, attr, frame)
        if 'mer' in self._manual_keyframes:
            self.mer_locked = True
        if 'br' in self._manual_keyframes:
            self.release_locked = True
        if 'fc' in self._manual_keyframes:
            self.preparation_frame = self._preparation_before(self._manual_keyframes['fc'])

    def _preparation_before(self, fc):
        """Highest knee lift within 2 s before this FC (cached per FC and pose revision)."""
        estimator = self.pose_estimater_2
        key = (fc, estimator.pose_revision, len(estimator.person_df), self.ui.pitchInput.isChecked())
        if getattr(self, '_preparation_cache', (None, None))[0] != key:
            frame = knee_lift_peak(estimator.person_df, self.video_loader.video_fps or 60,
                                   'right' if self.ui.pitchInput.isChecked() else 'left',
                                   before_frame=fc, person_id=estimator.person_id)
            self._preparation_cache = (key, frame)
        return self._preparation_cache[1]

    def _keyframe_order_problem(self, keyframes):
        """Text naming the first pair that breaks FC < MER < BR, or None."""
        known = [(title, keyframes.get(key)) for key, _, title in self.KEYFRAME_FIELDS
                 if keyframes.get(key) is not None]
        for (a, fa), (b, fb) in zip(known, known[1:]):
            if fa >= fb:
                return f"{a} 第{fa}幀不在 {b} 第{fb}幀之前（須 FC < MER < BR）"
        return None

    def _labeling_ready(self):
        if not self.is_video or self.single_video_scan_running or self._side_video() is None:
            self.label_status.setText("請先載入影片再標註。")
            return False
        return True

    def set_keyframe_label(self, key):
        """Mark the current slider frame as FC/MER/BR for this pitch and save it."""
        if not self._labeling_ready():
            return
        manual = dict(self._manual_keyframes)
        manual[key] = self.ui.frameSlider.value()
        # save_labels refuses labels out of FC < MER < BR order among themselves.
        if self._store_labels(manual) and self.is_play:
            self.playBtnClicked()

    def clear_keyframe_labels(self):
        if not self._labeling_ready() or not self._manual_keyframes:
            return
        cleared = dict(self._manual_keyframes)
        if self._store_labels({}):
            # Bring back the automatic result for the cleared events.
            for key, attr, _ in self.KEYFRAME_FIELDS:
                if key in cleared:
                    setattr(self, attr, self._auto_keyframes.get(key))
            if 'fc' in cleared:
                self.preparation_frame = getattr(self, '_auto_preparation', self.preparation_frame)
            self._render_keyframe_results()
            self._update_phase_segments()

    def _store_labels(self, manual):
        folder, name, offset = self._side_video()
        frames_2 = self.video_loader.video_frames_2
        try:
            save_labels(folder, name, {k: f - offset for k, f in manual.items()},
                        fps=self.video_loader.video_fps,
                        total_frames=len(frames_2) if frames_2 is not None else self.video_loader.total_frames,
                        pitch_hand="right" if self.ui.pitchInput.isChecked() else "left",
                        auto={k: (f - offset if f is not None else None)
                              for k, f in self._auto_keyframes.items()},
                        auto_method=EVENT_METHOD)
        except (OSError, ValueError) as exc:
            self.label_status.setText(f"未儲存：{exc}")
            return False
        self._manual_keyframes = manual
        self._apply_manual_keyframes()
        self._analysis_dirty = True
        self._analysis_finalized = False
        self.max_shoulder_angle_value = -np.inf
        self.max_wrist_speed_after_er = -np.inf
        self._render_keyframe_results()
        self._update_phase_segments()
        self._show_label_status()
        return True

    def _show_label_status(self):
        if not self._manual_keyframes:
            self.label_status.setText("本球尚未標註（顯示自動判定）。")
            return
        fps = self.video_loader.video_fps or 60
        parts = [f"{title} 第{self._manual_keyframes[key]}幀（{self._manual_keyframes[key] / fps:.2f} s）"
                 for key, _, title in self.KEYFRAME_FIELDS if key in self._manual_keyframes]
        missing = [title for key, _, title in self.KEYFRAME_FIELDS if key not in self._manual_keyframes]
        text = "已標註：" + "、".join(parts)
        if missing:
            text += "\n未標註：" + "、".join(missing) + "（使用自動判定）"
        shown = {key: getattr(self, attr) for key, attr, _ in self.KEYFRAME_FIELDS}
        problem = self._keyframe_order_problem(shown)
        if problem:
            text += f"\n注意：{problem}，時間軸不畫這一段；請一併標註其他事件。"
        self.label_status.setText(text)

    def _show_manual_marks(self):
        labels = {'fc': self.ui.footContact_label, 'mer': self.ui.maxER_label, 'br': self.ui.release_label}
        locked = {'fc': True, 'mer': self.mer_locked, 'br': self.release_locked}
        for key, attr, _ in self.KEYFRAME_FIELDS:
            frame = getattr(self, attr)
            if frame is None:
                labels[key].setText("未找到")
            elif key in self._manual_keyframes:
                labels[key].setText(f"第{frame}幀（標註）")
            else:
                labels[key].setText(f"第{frame}幀" + ("" if locked[key] else "（候選）"))

    def resetPhaseDetection(self):
        """重置階段檢測相關變量"""
        self._pitch_event_cache = PitchEventDetector()
        self._fast_analysis = False
        self._analysis_preview_at = 0.0
        self.preparation_frame = None
        self.min_left_knee_y = np.inf
        self.prev_left_knee_y = None
        self.preparation_tracking_started = False
        self.candidate_preparation_frame = None
        self.preparation_descend_count = 0
        self.foot_contact_frame = None
        self.max_shoulder_angle_frame = None
        self.wrist_speed_frame = None
        self.release_view_rendered = False
        self.max_shoulder_angle_value = -np.inf
        self.max_wrist_speed_after_er = -np.inf
        self.mer_locked = False
        self.release_locked = False
        self._last_phase_frame = -1
        # 清除分析數據緩存
        if hasattr(self, '_analysis_data_cache'):
            self._analysis_data_cache.clear()

    def analyzeFrame(self):
        """Analyze and process each frame from the camera or video"""
        if self.single_video_scan_running:
            return
        fps = 0
        detect_ms = 0.0
        analyze_ms = 0.0
        draw_ms = 0.0
        total_start = time.perf_counter()
        if self.is_video:
            frame_num = self.ui.frameSlider.value()
            preview_due = (not getattr(self, '_fast_analysis', False)
                           or time.perf_counter() >= self._analysis_preview_at
                           or frame_num == self.video_loader.total_frames - 1)
            video_fps = self.video_loader.video_fps if self.video_loader.video_fps else 60

            # Current position / whole clip; the phase durations are on the slider bands.
            self.ui.frameNumLabel.setText(self._time_text(frame_num))
            self._show_label_frame(frame_num)

            frame, frame_2 = self.video_loader.getVideoImage(frame_num)
            if self.ui.skeletonVideoCheckBox.isChecked():
                t_detect = time.perf_counter()
                # Fill missing front poses so both views can replay skeletons.
                if not self.single_video_mode and frame_num not in self.pose_estimater.processed_frames:
                    self.pose_estimater.detectKpt(frame, frame_num, is_video=True)
                _, _, fps = self.pose_estimater_2.detectKpt(frame_2, frame_num, is_video=True)
                detect_ms = (time.perf_counter() - t_detect) * 1000.0
                # 只對主視角（側面）進行分析
                person_df_L = self.pose_estimater_2.getPersonDf(frame_num=frame_num)
                if person_df_L is not None and not person_df_L.empty:
                    t_analyze = time.perf_counter()
                    if frame_num not in self.pose_analyzer_2.processed_frames:
                        self._analysis_dirty = True
                        self._analysis_finalized = False
                    self.pose_analyzer_2.addAnalyzeInfo(frame_num)
                    analyze_ms = (time.perf_counter() - t_analyze) * 1000.0
                # Also finalize when the final image has no visible pitcher.
                if preview_due:
                    self.phaseDetection(frame_num)
            t_draw = time.perf_counter()
            if preview_due:
                self.updateFrame(frame_num=frame_num)
                self._analysis_preview_at = time.perf_counter() + 0.1
            draw_ms = (time.perf_counter() - t_draw) * 1000.0

            total_ms = (time.perf_counter() - total_start) * 1000.0
            # self._update_perf_status(detect_ms, analyze_ms, draw_ms, total_ms, fps=fps)
            
            if (self.is_play and frame_num == self.video_loader.total_frames - 1
                    and not self._video_end_pending and not self._analysis_finalized and self.is_auto_recorded_video):
                self._video_end_pending = True
                if self.timer is not None and self.timer.isActive():
                    self.timer.stop()
                if hasattr(self, '_play_timer'):
                    self._play_timer.stop()
                generation = self._video_generation
                QTimer.singleShot(self._get_video_end_delay_ms(), lambda: self._finishVideoEnd(generation))
            elif frame_num == self.video_loader.total_frames - 1:
                if not self.is_auto_recorded_video and self.ui.skeletonVideoCheckBox.isChecked():
                    self._complete_video_analysis()
        else:
            lost = self.camera.lost()
            if lost:
                self._camera_lost(lost)
                return
            latest = self.camera.take_latest_frames()
            if latest is not None:
                # The capture thread makes new arrays for every pair and never touches them
                # again, and drawing works on its own copy: no copy needed here.
                frame, frame_2 = latest
                t_detect = time.perf_counter()
                if self.ui.showSkeletonCheckBox.isChecked() and self.is_live():
                    # Live skeletons are shown on both views; analysis uses the side one. On the
                    # other sidebar tabs the front view is not shown, so its detection is skipped.
                    # While pitching is analysed the front one is redrawn only every few frames,
                    # so the side view (the pitch trigger) keeps its full detection rate.
                    self._front_tick = (getattr(self, '_front_tick', 0) + 1) % self.FRONT_DETECT_EVERY
                    if not self.is_pitching or self._front_tick == 0:
                        self.pose_estimater.detectKpt(frame, is_video=False)
                _, _, fps = self.pose_estimater_2.detectKpt(frame_2, is_video=False)
                detect_ms = (time.perf_counter() - t_detect) * 1000.0
                t_analyze = time.perf_counter()
                if self.is_pitching:
                    if self.ui.startPitchCheckBox.isChecked() and not self.ui.recordCheckBox.isChecked() and self.pose_estimater_2.person_id is None:
                        self._select_pitcher()
                    self.pitherAnaylze()
                analyze_ms = (time.perf_counter() - t_analyze) * 1000.0
                t_draw = time.perf_counter()
                self.updateFrame(frame=frame, frame_2=frame_2)
                draw_ms = (time.perf_counter() - t_draw) * 1000.0

                total_ms = (time.perf_counter() - total_start) * 1000.0
                # self._update_perf_status(detect_ms, analyze_ms, draw_ms, total_ms, fps=fps)

                if self.camera.manual_recording:
                    problem = self.camera.manual_record_problem()
                    if problem:
                        # 磁碟快滿或寫不夠快：已錄到的照樣寫成影片。錄影失敗時它自己的訊號
                        # 已顯示原因，不再跳第二個視窗。
                        failed = self.camera.manual_record_failed()
                        self.ui.recordCheckBox.setCheckState(0)
                        if not failed:
                            QMessageBox.warning(self, "錄影已自動停止", problem)
                        return
                    second = int(self.camera.manual_record_seconds())
                    if second != getattr(self, "_shown_record_second", None):
                        self._shown_record_second = second
                        self.ui.RecordStatelabel.setText(
                            f"手動錄影中 {second // 60:02d}:{second % 60:02d}")
                if self.camera.auto_record_complete():
                    # 往回取的 540 幀加上觸發後 60 幀，滿 600 幀就存檔
                    total_frames = self.camera.recorded_frame_count()
                    self.stopAutoRecording()
                    print(f"自動錄影結束，已錄製 {total_frames} 幀")

    def _select_pitcher(self):
        """Pitch analysis needs a selected pitcher: turn the skeleton and the selection on, and
        pick the biggest person once the side camera sees someone. Nobody in view: nothing to do
        until someone is (this runs on every live frame, so no checkbox is toggled in between)."""
        if not self.ui.showSkeletonCheckBox.isChecked():
            self.ui.showSkeletonCheckBox.setCheckState(2)
        people = self.pose_estimater_2.pre_person_df
        if people is None or people.empty:
            return
        if self.ui.selectCheckBox.isChecked():
            self.toggleSelect(2)
        else:
            self.ui.selectCheckBox.setCheckState(2)

    def _camera_lost(self, reason):
        """The cameras stopped delivering images: show the button as disconnected (a manual
        recording keeps what it has) and say why."""
        self.ui.cameraCheckBox.setCheckState(0)
        self.ui.RecordStatelabel.setText("相機已中斷")
        self.ui.RecordStatelabel.setToolTip(reason)
        QMessageBox.warning(self, "相機已中斷", reason)

    def _finishVideoEnd(self, generation=None):
        if not self._video_end_pending or (generation is not None and generation != self._video_generation):
            return
        self._video_end_pending = False
        self.handleVideoEnd()
        self.load_video_list(str(RECORD_DIR))

    def _get_video_end_delay_ms(self) -> int:
        """根據 comboBox 的設定取得影片結束後的等待時間（毫秒）。"""
        default_delay_ms = 5000
        combo = getattr(self.ui, 'comboBox', None)
        if combo is None:
            return default_delay_ms

        try:
            delay_seconds = float(combo.currentText())
        except (TypeError, ValueError):
            return default_delay_ms

        if delay_seconds < 0:
            return 0
        return int(delay_seconds * 1000)
    
    def handleVideoEnd(self):
        """Handle the logic when video reaches its end."""
        self._complete_video_analysis()
        self.play_times -= 1

        if self.play_times > 0:
            # Replay the video
            self.playBtnClicked()
            self.ui.frameSlider.setValue(0)
            self.playBtnClicked()
        elif self.play2videos:
            if self.is_play:
                self.playBtnClicked()
            self.ui.frameSlider.setValue(self.video_loader.total_frames - 1)
            self.play_times = 1
        else:
            self.playBtnClicked()
            self.ui.cameraCheckBox.setCheckState(2)
            self.ui.showSkeletonCheckBox.setCheckState(0)
            self.ui.showSkeletonCheckBox.setCheckState(2)
            self.ui.selectCheckBox.setCheckState(2)
            self.ui.skeletonVideoCheckBox.setCheckState(0)
            self.ui.startPitchCheckBox.setCheckState(2)
            self.play_times = 1

            # print(self.play_times)

    @staticmethod
    def _metric_text(value):
        try:
            return f"{float(value):.1f}" if np.isfinite(float(value)) else "N/A"
        except (ValueError, TypeError):
            return "N/A"

    def _render_keyframe_results(self):
        """Render all known events, including a release near the end of the clip."""
        events = ((self.foot_contact_frame, self.ui.fcView, 'foot_contact', self.ui.footContact_ptn),
                  (self.max_shoulder_angle_frame, self.ui.merView, 'max_shoulder_er', self.ui.maxER_ptn),
                  (self.wrist_speed_frame, self.ui.brView, 'release', self.ui.release_ptn))
        for frame, view, kind, button in events:
            shown = self._display_keyframe_image(frame, view, kind)
            button.setEnabled(shown)
            if not shown and view.scene() is not None:
                view.scene().clear()
        mer_data = self._get_frame_analysis_data(self.max_shoulder_angle_frame) if self.max_shoulder_angle_frame is not None else {}
        br_data = self._get_frame_analysis_data(self.wrist_speed_frame) if self.wrist_speed_frame is not None else {}
        angle = mer_data.get('right_shoulder_external_rotation_angle', float('nan'))
        speed = br_data.get('wrist_speed_2d', float('nan'))
        if np.isfinite(angle):
            self.max_shoulder_angle_value = angle
        if np.isfinite(speed):
            self.max_wrist_speed_after_er = speed / 100.
        self.ui.FC_label.setText("\n" + self._metric_text(self.image_drawer_2.stride_distance))
        self.ui.FC_label_unit.setText("°\ncm")
        self.ui.MER_label.setText(self._metric_text(self.max_shoulder_angle_value) + "\n")
        self.ui.MER_label_unit.setText("°\n")
        self.ui.BR_label.setText(self._metric_text(self.max_wrist_speed_after_er) + "\n" +
                                 self._metric_text(self.image_drawer_2.extension_distance))
        self.ui.BR_label_unit.setText("m/s\ncm")
        self.release_view_rendered = self.wrist_speed_frame is not None
        self._refresh_keyframe_labels()

    def _complete_video_analysis(self):
        if self._analysis_finalized and not self._analysis_dirty:
            return True
        if getattr(self, '_fast_analysis', False):
            self._fast_analysis = False
            if hasattr(self, '_play_timer'):
                self._play_timer.setInterval(self._get_play_interval_ms())
        if self.single_video_mode:
            self._mirror_single_video_analysis()
        self._render_keyframe_results()
        try:
            export_dir = self.output_dir or self.video_loader.folder_path
            self.video_loader.saveVideo(export_dir)
            loader = self.video_loader
            for name, estimator in ((loader.video_name, self.pose_estimater), (loader.video_name_2, self.pose_estimater_2)):
                if not estimator.person_df.empty:
                    save_pose_timeline(export_dir, name, loader.video_name, loader.video_name_2, self.frame_offset)
            path = self.exportReleasePointJson()
            self._analysis_dirty = False
            self._analysis_finalized = True
            self.ui.RecordStatelabel.setText("分析 JSON 已儲存")
            self.ui.RecordStatelabel.setToolTip(path)
            return True
        except Exception as exc:
            # Keep dirty state so retrying playback/export can recover after a
            # full disk or temporary permission failure.
            self.ui.RecordStatelabel.setText("JSON 儲存失敗")
            self.ui.RecordStatelabel.setToolTip(str(exc))
            print(f"[Analysis export] {exc}")
            return False

    def save_current_analysis(self):
        if self.single_video_scan_running:
            return False
        if not self.is_video or not self.video_loader.total_frames:
            self.ui.RecordStatelabel.setText("請先載入並分析影片")
            return False
        self._analysis_finalized = False
        return self._complete_video_analysis()

    def restart_video_analysis(self):
        if self.single_video_scan_running or not self.is_video or not self.video_loader.total_frames:
            return
        if hasattr(self, '_play_timer'):
            self._play_timer.stop()
        self.is_play = False
        self._video_end_pending = False
        self._video_generation += 1
        self.resetPhaseDetection()
        for analyzer in (self.pose_analyzer, self.pose_analyzer_2):
            analyzer.reset()
        for drawer in (self.image_drawer, self.image_drawer_2):
            drawer.reset()
        self._analysis_dirty = True
        self._analysis_finalized = False
        self.ui.skeletonVideoCheckBox.blockSignals(True)
        self.ui.skeletonVideoCheckBox.setChecked(True)
        self.ui.skeletonVideoCheckBox.blockSignals(False)
        self.toggleSkeletonVideo(2)
        self._render_keyframe_results()
        self.ui.frameSlider.blockSignals(True)
        self.ui.frameSlider.setValue(0)
        self.ui.frameSlider.blockSignals(False)
        self.ui.RecordStatelabel.setText("重新分析中…")
        self._fast_analysis = True
        self.playBtnClicked()

    def exportReleasePointJson(self):
        """匯出球釋放點、ROI 影像與 OCR metrics 到 JSON。"""
        export_dir = self.output_dir or self.video_loader.folder_path
        if not export_dir or not self.video_loader.video_name:
            raise ValueError("尚未載入影片，不能匯出分析 JSON。")
        os.makedirs(export_dir, exist_ok=True)

        def encode_image_to_base64(image):
            if image is None:
                return None
            success, buffer = cv2.imencode('.png', image)
            if not success:
                return None
            return base64.b64encode(buffer.tobytes()).decode('ascii')

        latest_point = release_point(self.pose_estimater, self.wrist_speed_frame)
        if latest_point is not None and len(latest_point) >= 2:
            latest_point = [float(latest_point[0]), float(latest_point[1])]
        # The Rapsodo screen belongs to the pitch just recorded, never to a video loaded later;
        # its numbers only if read after that pitch (otherwise they are the previous pitch's).
        live_pitch = self.is_auto_recorded_video
        ball_center = self.ball_center_live[-1] if live_pitch and self.ball_center_live else None
        if ball_center is not None and len(ball_center) >= 2:
            ball_center = [float(ball_center[0]), float(ball_center[1])]
        metrics_read = self._tablet_metrics_at is not None and self._tablet_metrics_at >= self._pitch_trigger_at
        metrics = self.tablet_capture_latest_metrics if live_pitch and metrics_read else None

        roi_frame_1 = None
        roi_frame_2 = None
        roi_frame_3 = None
        if live_pitch and isinstance(self.tablet_capture_latest_roi_frames_save, dict):
            if 0 in self.tablet_capture_latest_roi_frames_save:
                roi_frame_1 = encode_image_to_base64(self.tablet_capture_latest_roi_frames_save.get(0))
            if 1 in self.tablet_capture_latest_roi_frames_save:
                roi_frame_2 = encode_image_to_base64(self.tablet_capture_latest_roi_frames_save.get(1))
            if 2 in self.tablet_capture_latest_roi_frames_save:
                roi_frame_3 = encode_image_to_base64(self.tablet_capture_latest_roi_frames_save.get(2))

        payload = {
            "video_name": self.video_loader.video_name,
            "video_name_2": self.video_loader.video_name_2,
            "wrist_point": latest_point,
            "roi_frame_1": roi_frame_1,
            "roi_frame_2": roi_frame_2,
            "roi_frame_3": roi_frame_3,
            "ball_center": ball_center,
            "metrics": metrics,
            "Analysis": {
                "schema": "pitch_2d_analysis_v1",
                "event_detection": EVENT_METHOD,
                "manual_events": sorted(self._manual_keyframes),
                "pitch_hand": "right" if self.ui.pitchInput.isChecked() else "left",
                "pose_frame_number_space": "playback_timeline",
                "frame_offset": self.video_loader.frame_offset,
                "frame_mapping": "video1 = frame_number; video2 = clip(frame_number - frame_offset)",
                "video_fps": self.video_loader.video_fps,
                "video_total_frames": self.video_loader.total_frames,
                "analyzed_frame_count": len(self.pose_analyzer_2.processed_frames),
                "distance_method": "legacy_pixel_scale_0.224_cm_per_px_not_chessboard_calibrated",
            },
            "Keyframes": {
                "preparation_frame": self.preparation_frame,
                "FC": {
                    "frame": self.foot_contact_frame,
                    "stride_distance": self.image_drawer_2.stride_distance if hasattr(self.image_drawer_2, 'stride_distance') else None
                },
                "MER": {
                    "frame": self.max_shoulder_angle_frame,
                    "confirmed": self.mer_locked,
                    "shoulder_angle": self.max_shoulder_angle_value if self.max_shoulder_angle_value != -np.inf else None
                },
                "BR": {
                    "frame": self.wrist_speed_frame,
                    "confirmed": self.release_locked,
                    "wrist_speed": self.max_wrist_speed_after_er if self.max_wrist_speed_after_er != -np.inf else None,
                    "extension_distance": self.image_drawer_2.extension_distance if hasattr(self.image_drawer_2, 'extension_distance') else None
                }
            }
        }

        json_path = os.path.join(export_dir, f"{self.video_loader.video_name}_BRandRapsodo.json")
        previous = read_optional_json(json_path, {})
        if not isinstance(previous, dict):
            raise ValueError(f"Existing event JSON is not an object: {json_path}")
        # Offline analysis has no new tablet capture. Preserve saved ROI/OCR and
        # other metadata instead of replacing them with null.
        for field in ('wrist_point', 'roi_frame_1', 'roi_frame_2', 'roi_frame_3', 'ball_center', 'metrics'):
            if payload[field] is None:
                payload[field] = previous.get(field)
        atomic_json(json_path, {**previous, **payload})
        print(f"[ReleasePoint] JSON saved: {json_path}")
        return json_path

    def pitherAnaylze(self):
        """使用 PitchingAnalyzer 分析投球動作"""
        # 確認已選擇人物
        if self.pose_estimater_2.person_id is None:
            return
        
        # 取得當前骨架關鍵點
        # 從當前檢測結果中取出選中人物的 keypoints（即時模式）
        keypoints = self.pose_estimater_2.getPersonDf(is_select=True, is_kpt=True)
        if keypoints is None or len(keypoints) == 0:
            return
        
        # 使用 PitchingAnalyzer 處理
        signal = self.pitching_analyzer.process(keypoints)
        # print(f"Detected state: {self.pitching_analyzer.state}, Signal: {signal}")
        
        # 處理信號
        if signal == "PITCHED":
            # 手落下＝這球投完：往回取整個投球動作，再錄一小段就存檔（見 startAutoRecording）
            self.startAutoRecording()

        if not (self.ui.autoHandCheckBox.isChecked() and not self.ui.recordCheckBox.isChecked()
                and not getattr(self, 'is_auto_recording', False)):
            self._hand_detector_paused = True
        else:
            if getattr(self, '_hand_detector_paused', False):
                # Its triggers missed the frames in between: a half-seen movement must not finish.
                self.hand_detector.reset()
                self._hand_detector_paused = False
            detected = self.hand_detector.process(keypoints)
            if detected is not None:
                # Switching closes and reopens the cameras: not from inside this frame's handler.
                QTimer.singleShot(0, lambda hand=detected: self._switch_to_detected_hand(hand))

    def _switch_to_detected_hand(self, hand):
        """自動偵測到另一手的投手：換成那一手（主程式會一併換相機與設定）。"""
        if self.is_video or not self.is_pitching:
            return
        name = "左投" if hand == "left" else "右投"
        switch = getattr(self, 'auto_hand_handler', None)
        if switch is not None:
            message = switch(hand)
        else:  # this tab alone: only the hand
            (self.ui.pitchInput if hand == 'right' else self.ui.pitchInput_L).setChecked(True)
            message = f"偵測到{name}，已切換為{name}。"
        if message:
            print(f"[AutoHand] {message}")
        self.autoHandStatus.setText(message)
        self.autoHandStatus.setVisible(bool(message))

    def _clear_auto_hand_status(self):
        status = getattr(self, 'autoHandStatus', None)
        if status is not None:
            status.clear()
            status.hide()
    
    def initRecorderTimer(self, duration:int):
        if self.record_timer is not None and self.record_timer.is_running():
            return
        if self.record_timer is None:
            self.ui.showBboxCheckBox.setCheckState(0)
            self.ui.selectKptCheckBox.setCheckState(0)
            self.ui.selectCheckBox.setCheckState(0)
            self.ui.showSkeletonCheckBox.setCheckState(0)
            self.ui.recordCheckBox.setCheckState(2)
            self.record_timer = Timer(duration)
            self.record_timer.start()

    def updateFrame(self, frame: np.ndarray = None, frame_2: np.ndarray = None, frame_num:int = None):
        """Update the displayed frame with additional analysis."""
        # 更新當前的frame和frame_num
        if self.is_video and frame_num is not None:
            frame, frame_2 = self.video_loader.getVideoImage(frame_num)
            # print(f"frame_num: {frame_num}")
        if frame is None or frame_2 is None:
            return
        self._last_display_frames = (frame, frame_2)
        countdown_time = self.updateTimers() 
        live_view = self.is_live()
        # 「即時」 layout: CF on the left, drawn only with the skeleton or the grid on. Otherwise
        # the left is the raw side view, and drawing CF (a full-size copy) would be thrown away.
        left_drawn = live_view and (self.ui.showSkeletonCheckBox.isChecked()
                                    or self.ui.showLineCheckBox.isChecked())
        drawed_img = (self.image_drawer.drawInfo(frame, frame_num, self.pose_estimater.kpt_buffer, countdown_time)
                      if left_drawn else None)
        drawed_img_2 = self.image_drawer_2.drawInfo(frame_2, frame_num, self.pose_estimater_2.kpt_buffer, countdown_time)
        # In a single-video replay both frames are the side video.
        left_is_frame = live_view or self.single_video_mode

        # Release points come from the first estimator: the front camera when live, the side
        # video in single-video replay; they are drawn only where that view is on the left.
        br_on_left = (self.show_br_points and left_is_frame
                      and (not self.is_video or self.single_video_mode))
        if br_on_left:
            frame = self._draw_br_points(frame)
            if drawed_img is not None:
                drawed_img = self._draw_br_points(drawed_img)

        left = frame if left_is_frame else frame_2
        self.showImage(drawed_img if left_drawn else left, self.view_scene, self.ui.FrameView)
        self.showImage(drawed_img_2, self.view_scene_2, self.ui.FrameView_2)

        if self.fullscreen_view_1:
            frame = left
            qimg = QImage(frame, frame.shape[1], frame.shape[0], QImage.Format_RGB888).rgbSwapped()
            # self.fullscreen_view_1.resize(800, 600)
            self.fullscreen_view_1.set_frame(qimg)
            del qimg  # 显式删除
        if self.fullscreen_view_2:
            qimg2 = QImage(drawed_img_2, drawed_img_2.shape[1], drawed_img_2.shape[0], QImage.Format_RGB888).rgbSwapped()
            # self.fullscreen_view_2.resize(800, 600)
            self.fullscreen_view_2.set_frame(qimg2)
            del qimg2  # 显式删除
        
        # 显式删除临时数组以及时释放内存
        del drawed_img_2
    
    def updateTimers(self):
        countdown_time = None
        if self.record_timer is not None:
            countdown_time = self.record_timer.get_remaining_time()
            if countdown_time == 0:
                self.resetRecordTimer()
        return countdown_time

    def resetRecordTimer(self):
        import gc
        
        self.record_timer = None
        video_path = self.camera.video_path
        video_path_2 = self.camera.video_path_2
        
        self.ui.recordCheckBox.setCheckState(0)
        self.ui.startPitchCheckBox.setCheckState(0)
        self.ui.cameraCheckBox.setCheckState(0)
        
        # 徹底清理舊視頻數據後再加載新視頻
        self._stop_playback()
        if hasattr(self, 'video_loader') and self.video_loader is not None:
            self.video_loader.reset()
        
        # 清理舊影片的追踪狀態、濾波器、GPU 內存
        if hasattr(self, 'pose_estimater') and self.pose_estimater is not None:
            self.pose_estimater.reset()
        if hasattr(self, 'pose_estimater_2') and self.pose_estimater_2 is not None:
            self.pose_estimater_2.reset()
        
        gc.collect()  # 強制垃圾回收
        
        self.video_loader.loadVideo(video_path, video_path_2)
        self.checkVideoLoad()
        # self.init3DViewer()

    def checkVideoLoad(self):
        """檢查影片是否讀取完成，並更新 UI 元素。"""
        # 檢查是否有影片名稱，若無則不執行後續操作
        if not self.video_loader.video_name and not self.video_loader.video_name_2:
            return
        if self.is_auto_recorded_video:
            self.startTabletCapture()  # normally running since start-up; this restarts it if not
        # 若影片正在讀取中，定時檢查讀取狀況
        if self.video_loader.is_loading:
            # self.ui.videoNameLabel.setText("讀取影片中")
            QTimer.singleShot(100, self.checkVideoLoad)  # 每100ms 檢查一次
            return
        # 若載入失敗或無有效幀，提示並返回
        if not self.video_loader.video_frames or not self.video_loader.video_frames_2:
            QMessageBox.warning(self, "無法播放影片", "影片載入失敗或沒有有效畫面，請重新選擇影片")
            return
        # 影片讀取完成後更新 UI 元素
        self.updateVideoInfo()
        # self.initAnalyzeFrame()

    def load_video_list(self, root_folder):
        """List every folder under root_folder that holds videos, at any depth.

        Recordings from before the Db reorganisation follow as one 舊資料 folder.
        """
        self.tree.clear()
        self._old_record_item = None
        if os.path.isdir(root_folder):
            self._add_video_folder(self.tree.invisibleRootItem(), root_folder)
        old = str(self.old_record_dir)
        if os.path.isdir(old) and os.path.normcase(os.path.abspath(old)) != os.path.normcase(os.path.abspath(root_folder)):
            item = QTreeWidgetItem()
            item.setText(0, "舊資料（Db_old）")
            item.setToolTip(0, old)
            if self._add_video_folder(item, old):
                self.tree.addTopLevelItem(item)
                self._old_record_item = item
        self._replay_root = root_folder
        if hasattr(self, "replayPitcherCombo"):
            self._refresh_replay_pitchers()
            self._apply_replay_filter()

    # ---------- 回放「選手」選單 ----------
    def _build_replay_pitcher_row(self, layout):
        """選手 menu above the replay list: show one pitcher's Record/<venue>/<date>/<code> folders."""
        self.replayPitcherCombo = QComboBox()
        self.replayPitcherCombo.setToolTip("只列出目前場地、這位選手的錄影；在「即時」選名冊選手時會自動切換。")
        row = QHBoxLayout()
        row.addWidget(QLabel("選手"))
        row.addWidget(self.replayPitcherCombo, 1)
        layout.insertLayout(layout.indexOf(self.tree), row)
        self.replayPitcherCombo.currentIndexChanged.connect(self._apply_replay_filter)
        self._refresh_replay_pitchers()
        self._apply_replay_filter()

    def _recorded_pitcher_codes(self):
        """Codes of every Record/<current venue>/<date>/<code> folder."""
        root, codes = getattr(self, "_replay_root", str(RECORD_DIR)), set()
        venue_dir = os.path.join(root, VENUE_CODES.get(self.current_venue(), ""))
        try:
            for venue in [e for e in os.scandir(root) if os.path.normcase(e.path) == os.path.normcase(venue_dir)]:
                for day in (os.scandir(venue.path) if venue.is_dir() else ()):
                    for pitcher in (os.scandir(day.path) if day.is_dir() else ()):
                        if pitcher.is_dir():
                            codes.add(pitcher.name)
        except OSError:
            pass
        return codes

    def _refresh_replay_pitchers(self, select=None):
        """Rebuild the menu: roster players, other recorded codes, then old data. Keeps the choice."""
        combo = self.replayPitcherCombo
        wanted = combo.currentData() if select is None else select
        try:
            roster = load_roster()
        except (ValueError, OSError):
            roster = []
        codes = self._recorded_pitcher_codes()
        venue = self.current_venue()
        items = [("全部選手", REPLAY_ALL)]
        known = set()
        here = [p for p in roster if p.get("venue") == venue]  # only this venue's players
        for player in sorted(here, key=lambda p: (p.get("english_name") or "", p["name"])):
            items.append((f"{player['name']}（{player['code']}）", player["code"]))
            known.add(player["code"].lower())
        for code in sorted(codes, key=str.lower):
            if code.lower() not in known and not is_unnamed(code):
                items.append((code, code))
                known.add(code.lower())
        has_db_old = venue == OLD_DATA_VENUE and getattr(self, "_old_record_item", None) is not None
        if has_db_old:
            items.append((f"舊資料（{UNNAMED}、Db_old）", REPLAY_OTHERS))
        elif any(is_unnamed(code) for code in codes):
            items.append((f"舊資料（{UNNAMED}）", REPLAY_OTHERS))
        if wanted not in (data for _, data in items):  # e.g. a new player without recordings yet
            wanted = wanted if wanted else REPLAY_ALL
            if wanted != REPLAY_ALL:
                items.insert(1, (f"{wanted}（尚無錄影）", wanted))
        combo.blockSignals(True)
        combo.clear()
        for text, data in items:
            combo.addItem(text, data)
        combo.setCurrentIndex(max(combo.findData(wanted), 0))
        combo.blockSignals(False)

    def select_replay_pitcher(self, code):
        """Show this pitcher's recordings (REPLAY_ALL for everyone)."""
        if hasattr(self, "replayPitcherCombo"):
            self._refresh_replay_pitchers(select=code or REPLAY_ALL)
            self._apply_replay_filter()

    @staticmethod
    def _replay_code_matches(code, wanted):
        if wanted == REPLAY_OTHERS:
            return is_unnamed(code)
        return code.lower() == wanted.lower()

    def _apply_replay_filter(self):
        """Hide every pitcher folder that is not the chosen pitcher (and folders left empty).

        Pitcher folders are the third level of the list: <venue>/<date>/<code>.
        """
        wanted = self.replayPitcherCombo.currentData() or REPLAY_ALL
        old_item = getattr(self, "_old_record_item", None)
        venue = self.current_venue()
        other_venues = {code for name, code in VENUE_CODES.items() if name != venue}

        def visit(item, decided, depth=0):
            if decided is None:
                if item is old_item:
                    decided = wanted == REPLAY_OTHERS
                elif depth == 2:
                    decided = self._replay_code_matches(item.text(0), wanted)
            if item.childCount() == 0:
                visible = bool(decided)
            else:
                visible = False
                for i in range(item.childCount()):
                    visible = visit(item.child(i), decided, depth + 1) or visible
                if visible and decided is None:
                    item.setExpanded(True)  # open the path down to the chosen pitcher's folders
            item.setHidden(not visible)
            return visible

        root = self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            item = root.child(i)
            if item.text(0) in other_venues or (item is old_item and venue != OLD_DATA_VENUE):
                item.setHidden(True)  # other venues' recordings; old data belongs to 成大牛棚
            elif wanted == REPLAY_ALL:
                self._unhide(item)
            else:
                visit(item, None)

    def _unhide(self, item):
        item.setHidden(False)
        for i in range(item.childCount()):
            self._unhide(item.child(i))

    old_record_dir = OLD_RECORD_DIR

    def _add_video_folder(self, parent, folder):
        """Add folder's subfolders and videos under parent; False if it has none."""
        video_exts = (".mp4", ".avi", ".mov", ".mkv", ".wmv")
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name.lower())
        except OSError:
            return False
        found = False
        for entry in entries:
            if entry.is_dir():
                item = QTreeWidgetItem()
                item.setText(0, entry.name)
                if self._add_video_folder(item, entry.path):
                    parent.addChild(item)
                    found = True
        # 過濾掉畫好骨架的影片（檔名含 "Sk26"）
        videos = [e for e in entries if e.is_file() and e.name.lower().endswith(video_exts)
                  and "Sk26" not in e.name]
        if videos and parent is not self.tree.invisibleRootItem():
            parent.setData(0, Qt.UserRole, folder)  # 儲存播放資料夾路徑
        for entry in videos:
            video_item = QTreeWidgetItem(parent)
            video_item.setText(0, entry.name)
            video_item.setData(0, 1, entry.path)  # 儲存影片路徑
        return found or bool(videos)

    @staticmethod
    def _find_side_video(folder):
        """回傳資料夾內的側面原始影片（CS_*.mp4，排除畫好骨架的 _Sk26），沒有則回傳 None"""
        try:
            names = sorted(n for n in os.listdir(folder)
                           if n.upper().startswith("CS_") and n.lower().endswith(".mp4")
                           and "_SK26" not in n.upper())
        except OSError:
            return None
        return os.path.abspath(os.path.join(folder, names[0])) if names else None

    def play_video_from_item(self):
        """從 Tree 中選擇一個影片資料夾（或兩部影片）並播放"""
        import gc
        if self.single_video_scan_running:
            return

        selected_tree_items = self.tree.selectedItems()
        if not selected_tree_items:
            return

        target_item = selected_tree_items[0]
        # 如果點的是影片(有父節點且沒子節點)，就抓父節點；否則抓自己
        folder_item = target_item if target_item.childCount() > 0 else target_item.parent()
        
        if folder_item:
            play_folder_path = folder_item.data(0, Qt.UserRole)
            if play_folder_path:
                # 執行讀取並顯示 P01 到 P_Current 的 JSON 數據
                self.load_cumulative_json_data(play_folder_path)

        selected_items = [item for item in selected_tree_items if item.data(0, 1) is not None]  # 影片節點

        # 支援：只選 1 個「播放資料夾」節點時，自動抓該資料夾內影片
        if len(selected_items) == 0 and len(selected_tree_items) == 1:
            folder_item = selected_tree_items[0]
            folder_videos = []
            for i in range(folder_item.childCount()):
                child = folder_item.child(i)
                if child.data(0, 1) is not None:
                    folder_videos.append(child)
            if len(folder_videos) >= 1:
                selected_items = folder_videos

        # 多於 2 個影片則只保留前兩個
        if len(selected_items) > 2:
            video_paths = [os.path.abspath(item.data(0, 1)) for item in selected_items]
            cf_paths = sorted([p for p in video_paths if os.path.basename(p).upper().startswith("CF_")])
            cs_paths = sorted([p for p in video_paths if os.path.basename(p).upper().startswith("CS_")])
            if cf_paths and cs_paths:
                video_paths = [cf_paths[0], cs_paths[0]]
            else:
                video_paths = sorted(video_paths)[:2]
        elif len(selected_items) == 2:
            video_paths = [os.path.abspath(item.data(0, 1)) for item in selected_items]
        elif len(selected_items) == 1:
            video_paths = [os.path.abspath(selected_items[0].data(0, 1))]
        else:
            # A folder that only holds other folders: open or close it instead.
            if len(selected_tree_items) == 1:
                folder = selected_tree_items[0]
                folder.setExpanded(not folder.isExpanded())
            return

        # 只點一個項目（一支影片或一球的資料夾）時，一律改用該球的側面（CS）影片做單影片分析：
        # 2D 生物力學只用側面計算，只選到正面（CF）會分析錯視角（TODO P1-001）。
        # 刻意按住 Ctrl 同時選 CF + CS 時維持雙影片模式。
        if len(selected_tree_items) == 1 and video_paths:
            side_path = self._find_side_video(os.path.dirname(video_paths[0]))
            if side_path:
                if [side_path] != video_paths:
                    print(f"[2D] 自動改用側面影片：{os.path.basename(side_path)}")
                video_paths = [side_path]
            elif os.path.basename(video_paths[0]).upper().startswith("CF_"):
                print("[2D] 這一球沒有側面（CS_）影片，只能用正面分析，結果可能不正確")

        # Analysis uses the second camera as the side view, independently of
        # the order in which two tree items were selected.
        if len(video_paths) == 2:
            by_prefix = {os.path.basename(p)[:3].upper(): p for p in video_paths}
            if set(by_prefix) == {"CF_", "CS_"}:
                video_paths = [by_prefix["CF_"], by_prefix["CS_"]]
        self._open_replay_videos(video_paths)

    def _open_replay_videos(self, video_paths):
        """Load [front, side] (or one side video) for replay and analysis."""
        # 清除 checkbox 狀態
        self.ui.startPitchCheckBox.setCheckState(0)
        self.ui.showSkeletonCheckBox.setCheckState(0)
        self.ui.skeletonVideoCheckBox.setCheckState(0)
        self.ui.cameraCheckBox.setCheckState(0)

        self.single_video_mode = len(video_paths) == 1
        if self.single_video_mode:
            self.frame_offset = 0
            video_paths = [video_paths[0], video_paths[0]]
        else:
            self.frame_offset = 2

        # 確認剛好取得 2 部影片
        if len(video_paths) == 2:
            self.is_video = True
            video_path1, video_path2 = video_paths
            self.output_dir = os.path.dirname(video_path1) 
            self.play2videos = not self.single_video_mode
            self.is_auto_recorded_video = False  # the live Rapsodo state stays for the 「即時」 tab

            # 清理舊數據（先停止播放：播放計時器不能讀到正在換掉的影片）
            self._stop_playback()
            self.video_loader.reset()
            # 清理舊影片的追踪狀態、濾波器、GPU 內存
            if hasattr(self, 'pose_estimater') and self.pose_estimater is not None:
                self.pose_estimater.reset()
            if hasattr(self, 'pose_estimater_2') and self.pose_estimater_2 is not None:
                self.pose_estimater_2.reset()
            gc.collect()  # 強制垃圾回收
            
            self.video_loader.loadVideo(video_path1, video_path2)
            self.checkVideoLoad()
            # self.init3DViewer()
            rapsodo_json_path = os.path.join(os.path.dirname(video_path1), f"{os.path.splitext(os.path.basename(video_path1))[0]}_BRandRapsodo.json")
            self.display_roi_from_json(rapsodo_json_path, self.ui.RoiLabel, self.ui.RapsodoDataLabel, self.spin_direction_widget)

            # 清除選取狀態
            for item in self.tree.selectedItems():
                item.setSelected(False)

    def load_cumulative_json_data(self, current_path):
        """解析 PXX 格式並讀取從 P01 到當前球次的所有球心數據"""
        folder_name = os.path.basename(current_path)
        # 只關心球次編號，時間前綴可不同
        match = re.search(r"_P(\d+)$", folder_name)
        
        if not match:
            print(f"資料夾格式不符，無法解析累加數據: {folder_name}")
            return

        current_idx = int(match.group(1)) # 球次數字 (例如 3)
        parent_dir = os.path.dirname(current_path) # 取得投手目錄

        # 找出目前投手資料夾中，實際存在且不大於 current_idx 的最小球次
        available_indices = []
        for folder in os.listdir(parent_dir):
            folder_path = os.path.join(parent_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            idx_match = re.search(r"_P(\d+)$", folder)
            if not idx_match:
                continue
            idx = int(idx_match.group(1))
            if idx <= current_idx:
                available_indices.append(idx)

        start_idx = min(available_indices) if available_indices else 1
        print(f"[Cumulative] pitch range: P{start_idx:02d} -> P{current_idx:02d}")
        self.rapsodo_start_idx = start_idx
        self.rapsodo_end_idx = current_idx
        self.ui.label_4.setText(f"球到第{current_idx}球")
        self.ui.spinBox.setMinimum(start_idx)
        self.ui.spinBox.setMaximum(current_idx)
        self.ui.spinBox.setValue(start_idx)
        
        cumulative_centers = []
        release_points = []

        # 從實際最小球次迴圈到當前球次，忽略時間前綴差異
        for i in range(start_idx, current_idx + 1):
            target_suffix = f"_P{i:02d}"
            candidate_folders = [
                folder for folder in os.listdir(parent_dir)
                if os.path.isdir(os.path.join(parent_dir, folder)) and folder.endswith(target_suffix)
            ]
            candidate_folders.sort()
            
            if not candidate_folders:
                continue

            json_path = None
            for folder_name_candidate in candidate_folders:
                folder_path = os.path.join(parent_dir, folder_name_candidate)
                try:
                    files_in_folder = os.listdir(folder_path)
                except Exception:
                    files_in_folder = []

                # 優先使用 CF_..._BRandRapsodo(.json)，其次 CS_..._BRandRapsodo(.json)
                cf_candidates = sorted([
                    f for f in files_in_folder
                    if f.startswith("CF_") and "_BRandRapsodo" in f and f.lower().endswith(".json")
                ])
                cs_candidates = sorted([
                    f for f in files_in_folder
                    if f.startswith("CS_") and "_BRandRapsodo" in f and f.lower().endswith(".json")
                ])

                if cf_candidates:
                    json_path = os.path.join(folder_path, cf_candidates[0])
                    break
                if cs_candidates:
                    json_path = os.path.join(folder_path, cs_candidates[0])
                    break

            if json_path is None:
                continue

            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 假設球心儲存在 "ball_center" 欄位
                    release_point = data.get("wrist_point")
                    center = data.get("ball_center") 
                    if release_point:
                        try:
                            release_points.append((int(release_point[0]), int(release_point[1])))
                        except (TypeError, ValueError, IndexError):
                            pass
                    if center:
                        try:
                            cumulative_centers.append((int(center[0]), int(center[1])))
                        except (TypeError, ValueError, IndexError):
                            pass
            except Exception as e:
                print(f"讀取 JSON 失敗 {json_path}: {e}")

        self.ball_center = cumulative_centers
        self.br_points = release_points
        self.onRapsodoSpinChanged(self.ui.spinBox.value())

    def updateVideoInfo(self):
        """更新與影片相關的資訊顯示在 UI 上。"""
        context = read_recording_context(self.video_loader.folder_path)
        if context:
            hand = context['pitch_hand']
            handler = getattr(self, 'pitch_hand_handler', None)
            if handler is not None and not handler(hand):
                return
            for button, checked in ((self.ui.pitchInput, hand == 'right'),
                                    (self.ui.pitchInput_L, hand == 'left')):
                button.blockSignals(True)
                button.setChecked(checked)
                button.blockSignals(False)
            self.changePitcher()
        # 重置分析器和UI显示（video_loader已在play_video_from_item中清理过）
        self.reset()
        self._poses_prescanned = False
        video_fps = self.video_loader.video_fps if self.video_loader.video_fps else 60
        self.pose_analyzer = PoseAnalyzer(self.pose_estimater, video_fps)
        self.pose_analyzer_2 = PoseAnalyzer(self.pose_estimater_2, video_fps)
        self.pose_analyzer.reset()
        self.pose_analyzer_2.reset()
        self.image_drawer.pose_analyzer = self.pose_analyzer
        self.image_drawer_2.pose_analyzer = self.pose_analyzer_2
        # Smoothing runs in seconds, so it needs the video's real frame rate.
        for estimator in (self.pose_estimater, self.pose_estimater_2):
            estimator.frame_rate = video_fps
        self._apply_side_scale(context)

        self.initFrameSlider()
        self.model.setImageSize(self.video_loader.video_size)
        video_size = self.video_loader.video_size
        self._set_resolution_text(f"(0,0) - {video_size[0]} x {video_size[1]}, 影片FPS: {video_fps}")
        self.ui.fileNameLabel.setText(f"檔名:{self.video_loader.video_name_2}")
        self.ui.StateLabel.setText("回放模式")
        self.ui.StateLabel.setStyleSheet("color: white; background-color: blue; font-weight: bold;")
        # 以確定性流程啟動播放：先停止舊播放，再啟動新播放
        self.setFrameOffset(self.frame_offset)
        self._load_keyframe_labels()
        restored = self._load_saved_analysis()
        # Restoring pose rows does not restore the drawer's visibility flag.
        # Display saved skeletons without enabling inference during replay.
        self.ui.showSkeletonCheckBox.blockSignals(True)
        self.ui.showSkeletonCheckBox.setChecked(True)
        self.ui.showSkeletonCheckBox.blockSignals(False)
        self.toggleShowSkeleton(2)
        if restored:
            self.ui.skeletonVideoCheckBox.blockSignals(True)
            self.ui.skeletonVideoCheckBox.setChecked(False)
            self.ui.skeletonVideoCheckBox.blockSignals(False)
            self._render_keyframe_results()
        self.updateFrame(frame_num=0)
        self._refresh_keyframe_labels()
        if self.single_video_mode and not restored:
            self.ui.StateLabel.setText("單影片分析模式")
            self.ui.StateLabel.setStyleSheet("color: white; background-color: #2c7be5; font-weight: bold;")
            QTimer.singleShot(0, self.scan_single_video_keyframes)
            return
        if self.is_auto_recorded_video and not restored and coarse_step(video_fps) > 1:
            # 剛錄完的高幀率投球：先粗後細掃側面骨架，再播放（播放時不推論）
            QTimer.singleShot(0, self.scan_recorded_pitch)
            return
        if self.is_play:
            self.playBtnClicked()
        self.playBtnClicked()

    def _load_saved_analysis(self):
        """Restore keyframes even when tablet ROI/OCR images are absent."""
        folder = self.video_loader.folder_path
        event_path = os.path.join(folder, f"{self.video_loader.video_name}_BRandRapsodo.json")
        if not os.path.isfile(event_path):
            event_path = os.path.join(folder, f"{self.video_loader.video_name_2}_BRandRapsodo.json")
        try:
            data = read_optional_json(event_path, {})
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError) as exc:
            print(f"[Replay] Ignoring invalid event JSON: {exc}")
            data = {}
        analysis = data.get('Analysis', {})
        offset = analysis.get('frame_offset') if isinstance(analysis, dict) else None
        if isinstance(offset, int) and not isinstance(offset, bool) and not self.single_video_mode:
            self.setFrameOffset(offset)
        names = (self.video_loader.video_name, self.video_loader.video_name_2)
        for index, (name, estimator, analyzer) in enumerate((
                (self.video_loader.video_name, self.pose_estimater, self.pose_analyzer),
                (self.video_loader.video_name_2, self.pose_estimater_2, self.pose_analyzer_2))):
            try:
                rows = read_optional_json(os.path.join(folder, name + '.json'), [])
                if not isinstance(rows, list) or not rows:
                    continue
                df = remap_pose_rows(rows, pose_timeline(folder, [name, *names]), name,
                    self.frame_offset if index else 0,
                    len(self.video_loader.video_frames_2 if index else self.video_loader.video_frames),
                    self.video_loader.total_frames)
                estimator.setProcessedData(df)
                for frame in sorted(estimator.processed_frames):
                    analyzer.addAnalyzeInfo(int(frame))
            except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                print(f"[Replay] Cannot restore {name} skeleton: {exc}")
        hand = "right" if self.ui.pitchInput.isChecked() else "left"
        if analysis.get('pitch_hand', 'right') != hand:
            return False  # Reuse poses, but re-detect events for the selected hand.
        if analysis.get('event_detection') != EVENT_METHOD:
            return False  # Reuse poses, but re-detect events with the current rules.
        events = data.get('Keyframes')
        if not isinstance(events, dict):
            return False

        def valid_frame(value):
            if type(value) is int and self.single_video_mode:
                value -= saved_pose_offset({**analysis, 'video_name': data.get('video_name'),
                                           'video_name_2': data.get('video_name_2')}, names[0])
            return value if (isinstance(value, int) and not isinstance(value, bool)
                             and 0 <= value < self.video_loader.total_frames) else None

        def finite_value(value):
            try:
                return float(value) if value is not None and np.isfinite(float(value)) else -np.inf
            except (ValueError, TypeError):
                return -np.inf

        fc, mer, br = (events.get(k) if isinstance(events.get(k), dict) else {} for k in ('FC', 'MER', 'BR'))
        self.preparation_frame = valid_frame(events.get('preparation_frame'))
        self.foot_contact_frame = valid_frame(fc.get('frame'))
        self.max_shoulder_angle_frame = valid_frame(mer.get('frame'))
        self.wrist_speed_frame = valid_frame(br.get('frame'))
        self.max_shoulder_angle_value = finite_value(mer.get('shoulder_angle'))
        self.max_wrist_speed_after_er = finite_value(br.get('wrist_speed'))
        self.mer_locked = self.max_shoulder_angle_frame is not None and mer.get('confirmed', True)
        self.release_locked = self.wrist_speed_frame is not None and br.get('confirmed', True)
        self.image_drawer_2.stride_distance = fc.get('stride_distance')
        self.image_drawer_2.extension_distance = br.get('extension_distance')
        self._auto_keyframes = {'fc': self.foot_contact_frame, 'mer': self.max_shoulder_angle_frame,
                                'br': self.wrist_speed_frame}
        self._auto_preparation = self.preparation_frame
        self._apply_manual_keyframes()
        restored = any(f is not None for f in (self.foot_contact_frame, self.max_shoulder_angle_frame, self.wrist_speed_frame))
        if restored:
            self._render_keyframe_results()
            self._update_phase_segments()
            self._last_phase_frame = self.video_loader.total_frames - 1
            self._analysis_finalized = True
        return restored

    def _refresh_keyframe_labels(self):
        if getattr(self, '_manual_keyframes', None):
            self._show_manual_marks()
            return
        if hasattr(self.ui, 'footContact_label'):
            self.ui.footContact_label.setText(f"第{self.foot_contact_frame}幀" if self.foot_contact_frame is not None else "未找到")
        if hasattr(self.ui, 'maxER_label'):
            self.ui.maxER_label.setText((f"第{self.max_shoulder_angle_frame}幀" + ("（候選）" if not self.mer_locked else "")) if self.max_shoulder_angle_frame is not None else "未找到")
        if hasattr(self.ui, 'release_label'):
            self.ui.release_label.setText((f"第{self.wrist_speed_frame}幀" + ("（候選）" if not self.release_locked else "")) if self.wrist_speed_frame is not None else "未找到")

    def _mirror_single_video_analysis(self):
        self.pose_estimater.person_df = self.pose_estimater_2.person_df.copy()
        self.pose_estimater.pre_person_df = self.pose_estimater_2.pre_person_df.copy()
        self.pose_estimater.person_data = list(self.pose_estimater_2.person_data)
        self.pose_estimater.processed_frames = set(self.pose_estimater_2.processed_frames)
        self.pose_estimater.person_df_by_frame = {
            int(frame_num): frame_df.copy()
            for frame_num, frame_df in self.pose_estimater_2.person_df_by_frame.items()
        }
        self.pose_analyzer.analyze_info = list(self.pose_analyzer_2.analyze_info)
        self.pose_analyzer.analyze_df = self.pose_analyzer_2.analyze_df.copy()
        self.pose_analyzer.processed_frames = set(self.pose_analyzer_2.processed_frames)

    def _infer_side_frames(self, frames, stage, total_frames):
        """Infer poses for frames in order; False if the scan was cancelled."""
        next_progress_at = 0.0
        frames = list(frames)
        for index, frame_num in enumerate(frames):
            if not self.single_video_scan_running:
                return False
            # Same mapping as playback: side image = playback frame - offset.
            _, side_image = self.video_loader.getVideoImage(frame_num)
            self.pose_estimater_2.detectKpt(side_image, frame_num, is_video=True)
            if time.perf_counter() >= next_progress_at or index == len(frames) - 1:
                self._report_scan_progress(f"{stage} {self._time_text(frame_num, total_frames)}")
                next_progress_at = time.perf_counter() + 0.1
        return True

    def _report_scan_progress(self, text):
        if QThread.currentThread() is self.thread():
            self.ui.frameNumLabel.setText(text)
            QApplication.processEvents()
        else:
            self.scanProgress.emit(text)  # queued to the UI thread

    def _scan_side_poses(self, total_frames, hand=None):
        """Infer side-view poses; high-fps clips use a coarse-to-fine schedule.

        Returns the last frame number, -1 for an empty video, None if cancelled.
        """
        fps = self.video_loader.video_fps or 60
        step = coarse_step(fps)
        estimator = self.pose_estimater_2
        already = len(estimator.processed_frames)
        if step > 1 and already < .9 * total_frames:
            # Coarse pass at about 60 fps, then every frame from FC to BR.
            if not self._infer_side_frames(range(0, total_frames, step), "粗掃", total_frames):
                return None
            hand = hand or ('right' if self.ui.pitchInput.isChecked() else 'left')
            events = coarse_events(estimator.person_df, fps, step, hand, estimator.person_id)
            window = dense_window(events, fps, total_frames)
            dense = range(window[0], window[1] + 1) if window else range(total_frames)
            # Re-infer coarse frames inside the stretch so smoothing runs in order.
            estimator.forget_frames(f for f in dense if f % step == 0)
            if not self._infer_side_frames(dense, "細補", total_frames):
                return None
            gap = step - 1 if window else 0
            print(f"[2D] 先粗後細：每 {step} 幀粗掃，細補第 {dense.start}–{dense.stop - 1} 幀，"
                  f"共推論 {len(estimator.processed_frames)}/{total_frames} 幀")
        else:
            if not self._infer_side_frames(range(total_frames), "分析", total_frames):
                return None
            gap = 0
        for drawer in (self.image_drawer, self.image_drawer_2):
            drawer.pose_gap_fill = gap
        # Measurements use the previous frame, so add them in frame order.
        for frame_num in sorted(estimator.processed_frames):
            if estimator.getPersonDf(frame_num=frame_num) is not None:
                self._analysis_dirty = True
                self.pose_analyzer_2.addAnalyzeInfo(int(frame_num))
        return total_frames - 1 if total_frames else -1

    def scan_recorded_pitch(self):
        """Coarse-to-fine scan of a just-recorded pitch in a worker thread, then play it."""
        if not self._begin_scan(recorded=True):
            return
        total_frames = int(self.video_loader.total_frames or 0)
        hand = 'right' if self.ui.pitchInput.isChecked() else 'left'  # read widgets on the UI thread
        self._scan_thread = TaskThread(lambda: self._scan_side_poses(total_frames, hand), self)
        self._scan_thread.done.connect(self._on_recorded_scan_done)
        self._scan_thread.failed.connect(self._on_recorded_scan_failed)
        self._scan_thread.start()

    def _on_recorded_scan_failed(self, message):
        self._on_recorded_scan_done(None, message)

    def _on_recorded_scan_done(self, last_frame, error=None):
        finished = False
        try:
            if error is not None:
                QMessageBox.warning(self, "錄影分析失敗", error)
            elif last_frame is not None:
                finished = self._finish_scan(last_frame, recorded=True)
        except Exception as e:
            QMessageBox.warning(self, "錄影分析失敗", str(e))
            print(f"[recorded scan] {e}")
        finally:
            self._end_scan()
        if finished:
            self._play_prescanned()

    def _play_prescanned(self):
        """Play with the scanned skeletons; playback itself infers nothing."""
        self._poses_prescanned = True
        self.ui.skeletonVideoCheckBox.blockSignals(True)
        self.ui.skeletonVideoCheckBox.setChecked(False)
        self.ui.skeletonVideoCheckBox.blockSignals(False)
        self.ui.StateLabel.setText("回放模式")
        self.ui.StateLabel.setStyleSheet("color: white; background-color: blue; font-weight: bold;")
        self.ui.frameSlider.setValue(0)
        if self.is_play:
            self.playBtnClicked()
        self.playBtnClicked()

    def scan_single_video_keyframes(self):
        self._scan_keyframes(recorded=False)

    def _scan_keyframes(self, recorded):
        """Infer side poses and detect keyframes on the UI thread; True when finished."""
        if not self._begin_scan(recorded):
            return False
        try:
            last_frame = self._scan_side_poses(int(self.video_loader.total_frames or 0))
            if last_frame is None:
                return False
            return self._finish_scan(last_frame, recorded)
        except Exception as e:
            QMessageBox.warning(self, "錄影分析失敗" if recorded else "單影片分析失敗", str(e))
            print(f"[single video scan] {e}")
            return False
        finally:
            self._end_scan()

    def _begin_scan(self, recorded):
        """Lock the controls and reset analysis state; False if a scan cannot start."""
        if self.single_video_scan_running:
            return False
        if self.video_loader.video_frames_2 is None or self.video_loader.total_frames is None:
            return False

        self.single_video_scan_running = True
        self.tree.setEnabled(False)
        self.ui.frameSlider.setEnabled(False)
        self.ui.playBtn.setEnabled(False)
        self.ui.StateLabel.setText("錄影分析中..." if recorded else "單影片分析中...")
        self.ui.StateLabel.setStyleSheet("color: white; background-color: #5a5a5a; font-weight: bold;")
        try:
            self.resetPhaseDetection()
            # The loader already resets poses when the source changes. Preserve
            # loaded skeletons here so a repeat scan only infers missing frames.
            self.pose_analyzer.reset()
            self.pose_analyzer_2.reset()
            self.image_drawer.reset()
            self.image_drawer_2.reset()

            self.pose_estimater.setDetect(True)
            self.pose_estimater_2.setDetect(True)
            self.image_drawer.setShowSkeleton(True)
            self.image_drawer_2.setShowSkeleton(True)

            if hasattr(self.ui, 'showSkeletonCheckBox'):
                self.ui.showSkeletonCheckBox.blockSignals(True)
                self.ui.showSkeletonCheckBox.setCheckState(2)
                self.ui.showSkeletonCheckBox.blockSignals(False)
            if hasattr(self.ui, 'skeletonVideoCheckBox'):
                self.ui.skeletonVideoCheckBox.blockSignals(True)
                self.ui.skeletonVideoCheckBox.setCheckState(2)
                self.ui.skeletonVideoCheckBox.blockSignals(False)
        except Exception:
            self._end_scan()
            raise
        return True

    def _end_scan(self):
        self.single_video_scan_running = False
        self.tree.setEnabled(True)
        self.ui.frameSlider.setEnabled(True)
        self.ui.playBtn.setEnabled(True)

    def _finish_scan(self, last_frame, recorded):
        """Detect keyframes from the scanned poses (UI thread)."""
        if last_frame >= 0:
            self.phaseDetection(last_frame)
        if recorded:
            # Saved when playback ends, as before.
            self._render_keyframe_results()
            return True
        self._mirror_single_video_analysis()
        self.single_video_keyframes = {
            "preparation_frame": self.preparation_frame,
            "foot_contact_frame": self.foot_contact_frame,
            "max_shoulder_angle_frame": self.max_shoulder_angle_frame,
            "wrist_speed_frame": self.wrist_speed_frame,
        }
        self._refresh_keyframe_labels()
        self._complete_video_analysis()
        self.ui.StateLabel.setText("單影片分析完成")
        self.ui.StateLabel.setStyleSheet("color: white; background-color: #1f9d55; font-weight: bold;")
        self.updateFrame(frame_num=self.ui.frameSlider.value())
        return True

    def initAnalyzeFrame(self):
        self.ui.showSkeletonCheckBox.setCheckState(2)
        frame,frame_2 = self.video_loader.getVideoImage(0)
        _, _, _= self.pose_estimater.detectKpt(frame, 0, is_video=True)
        _, _, _= self.pose_estimater_2.detectKpt(frame_2, 0, is_video=True)
        self.ui.selectCheckBox.setCheckState(2)
        self.ui.selectKptCheckBox.setCheckState(0)
        if not self.is_play:
            self.playBtnClicked()

    def _time_text(self, frame_num, total_frames=None):
        """Slider position as seconds: 'current / total s'."""
        if total_frames is None:
            total_frames = self.video_loader.total_frames
        fps = self.video_loader.video_fps or 60
        last = max(int(total_frames or 1) - 1, 0)
        return f'{frame_num / fps:.2f} / {last / fps:.2f} s'

    def initFrameSlider(self):
        """初始化影片滑桿和相關的標籤。"""
        total_frames = self.video_loader.total_frames
        self.ui.frameSlider.blockSignals(True)
        self.ui.frameSlider.setMinimum(0)
        self.ui.frameSlider.setMaximum(total_frames - 1)
        self.ui.frameSlider.setValue(0)
        self.ui.frameSlider.blockSignals(False)
        self.ui.frameNumLabel.setText(self._time_text(0, total_frames))
        self._show_label_frame(0)

    def resetFrameSlider(self):
        self.ui.frameSlider.blockSignals(True)
        self.ui.frameSlider.setValue(0)
        self.ui.frameSlider.setRange(0, 0)
        self.ui.frameSlider.blockSignals(False)
        self.ui.frameNumLabel.setText(self._time_text(0, 1))
        self.label_frame.setText("目前：—")
        self.ui.RecordStatelabel.setText(" ")
        if hasattr(self.ui, 'FC_label'):
            self.ui.FC_label.setText(" ")
        if hasattr(self.ui, 'MER_label'):
            self.ui.MER_label.setText(" ")
        if hasattr(self.ui, 'BR_label'):
            self.ui.BR_label.setText(" ")

    def reset(self):
        import gc        
        if hasattr(self, '_play_timer'):
            self._play_timer.stop()
        self.is_play = False
        self.ui.playBtn.setText("▶︎")
        # 清理分析数据缓存
        if hasattr(self, '_analysis_data_cache'):
            self._analysis_data_cache.clear()
        self._video_end_pending = False
        self._video_generation = getattr(self, '_video_generation', 0) + 1
        self._analysis_dirty = False
        self._analysis_finalized = False

        self._perf_ema_ms = {'detect': 0.0, 'analyze': 0.0, 'draw': 0.0, 'total': 0.0}
        self._perf_sample_count = 0
        
        # 重置所有分析器和绘制器
        self.pose_estimater.reset()
        self.pose_estimater_2.reset()
        self.pose_analyzer.reset()
        self.pose_analyzer_2.reset()
        self.image_drawer.reset()
        self.image_drawer_2.reset()
        
        # 清理UI显示
        self.resetFrameSlider()
        if self.view_scene is not None:
            self.view_scene.clear()
        if self.view_scene_2 is not None:
            self.view_scene_2.clear()
        
        # 清空關鍵幀視圖
        if hasattr(self.ui, 'fcView') and self.ui.fcView.scene() is not None:
            self.ui.fcView.scene().clear()
        if hasattr(self.ui, 'merView') and self.ui.merView.scene() is not None:
            self.ui.merView.scene().clear()
        if hasattr(self.ui, 'brView') and self.ui.brView.scene() is not None:
            self.ui.brView.scene().clear()
        
        # 重置投球分析器
        self.pitching_analyzer.reset()
        
        # 重置階段檢測
        self.resetPhaseDetection()

        if self.overlay is not None:
            self.overlay.setParent(None)
            self.overlay = None
        
        # 清理摄像头 frame_buffer（預錄幀由擷取執行緒管理）
        if self.camera.frame_buffer is not None:
            while not self.camera.frame_buffer.empty():
                try:
                    self.camera.frame_buffer.get_nowait()
                except:
                    break
        if self.camera.frame_buffer_2 is not None:
            while not self.camera.frame_buffer_2.empty():
                try:
                    self.camera.frame_buffer_2.get_nowait()
                except:
                    break
        self.is_auto_recording = False
        self.ui.StateLabel.setText(" ")
        self.ui.StateLabel.setStyleSheet("color: black;")
        
        # 强制垃圾回收和GPU缓存清理
        gc.collect()
        if hasattr(self.model, 'clear_gpu_cache'):
            self.model.clear_gpu_cache()

    def showImage(self, image: np.ndarray, scene: QGraphicsScene, GraphicsView: QGraphicsView):
        """Display an image in the QGraphicsView."""
        if scene is None:
            scene = QGraphicsScene()
            if GraphicsView == self.ui.FrameView:
                self.view_scene = scene
            else:
                self.view_scene_2 = scene

        if image is None:
            # Avoid killing the whole app when frame extraction fails near video end.
            scene.clear()
            print(f"[showImage] image is None, skip rendering. total_frames={self.video_loader.total_frames}")
            return

        show_in_view(image, scene, GraphicsView)
        GraphicsView.setScene(scene)
        GraphicsView.setAlignment(Qt.AlignLeft)
        GraphicsView.fitInView(scene.sceneRect(), Qt.KeepAspectRatio)

    def mousePressEvent(self, event):
        """Handle mouse events for person, keypoint selection, and fullscreen view."""
        global_pose = event.globalPos()
        pos = self.ui.FrameView.mapFromGlobal(global_pose)
        clicked_view = None
        if self.ui.FrameView.rect().contains(pos):
            clicked_view = 1
            scene_pos = self.ui.FrameView.mapToScene(self.ui.FrameView.mapFromParent(pos))
        else:
            clicked_view = 2
            scene_pos = self.ui.FrameView_2.mapToScene(self.ui.FrameView_2.mapFromParent(pos))

        x, y = scene_pos.x(), scene_pos.y()
        frame_num = self.ui.frameSlider.value()
        search_person_df = self.pose_estimater.getPersonDf(frame_num) if self.is_video else self.pose_estimater.pre_person_df

    def show_fullscreen(self, view_index):
        if view_index == 1:
            self.fullscreen_view_1 = FullscreenVideoDialog("放大畫面 左", self)
            self.fullscreen_view_1.control_signal.connect(self.handleFullscreenControl)
            self.fullscreen_view_1.set_slider_range(0, self.video_loader.total_frames - 1)
            self.fullscreen_view_1.set_slider_value(self.ui.frameSlider.value())
            self.fullscreen_view_1.slider_signal.connect(self.onFullscreenSliderChanged)
            self.fullscreen_view_1.show()
        elif view_index == 2:
            self.fullscreen_view_2 = FullscreenVideoDialog("放大畫面 右", self)
            self.fullscreen_view_2.control_signal.connect(self.handleFullscreenControl)
            self.fullscreen_view_2.set_slider_range(0, self.video_loader.total_frames - 1)
            self.fullscreen_view_2.set_slider_value(self.ui.frameSlider.value())
            self.fullscreen_view_2.slider_signal.connect(self.onFullscreenSliderChanged)
            self.fullscreen_view_2.show()

    def handleFullscreenControl(self, command):
        """處理全螢幕窗口的控制信號"""
        if command == "prev":
            self.ui.frameSlider.setValue(self.ui.frameSlider.value() - 1)
        elif command == "next":
            self.ui.frameSlider.setValue(self.ui.frameSlider.value() + 1)
        elif command == "pause":
            self.is_play = False
        elif command == "play":
            self.is_play = True

    def onFullscreenSliderChanged(self, value):
        """全螢幕slider移動時，同步主視窗frameSlider"""
        self.ui.frameSlider.setValue(value)

    def syncFullscreenSlider(self, value):
        if self.fullscreen_view_1:
            self.fullscreen_view_1.set_slider_value(value)
        if self.fullscreen_view_2:
            self.fullscreen_view_2.set_slider_value(value)

    def updatePlaybackRate(self):
        """更新播放速率時的處理"""
        if self.is_play and hasattr(self, "_play_timer"):
            self._play_timer.start(self._get_play_interval_ms())
    
    def onVideoWriteFinished(self):
        """影片寫檔完成；分析已同時用記憶體中的幀進行，不必再讀回影片"""
        elapsed = time.perf_counter() - getattr(self, '_record_stop_at', time.perf_counter())
        print(f"[AutoRecord] 影片寫檔完成（{elapsed:.1f} 秒）")
        if not self.single_video_scan_running and self.ui.RecordStatelabel.text().startswith(WRITING_TEXT):
            self.ui.RecordStatelabel.setText(SAVED_TEXT)

    def _begin_recorded_analysis(self, frames, write_fps):
        """Leave live mode and analyse the recorded frames while they are written."""
        self._record_stop_at = time.perf_counter()
        self.ui.recordCheckBox.setCheckState(0)
        self.ui.startPitchCheckBox.setCheckState(0)
        self.ui.cameraCheckBox.setCheckState(0)
        self.video_loader.reset()
        self.is_auto_recorded_video = True  # 標記為自動錄影產生的影片
        self.play2videos = False  # 自動錄影的影片不啟用雙視窗播放
        self.single_video_mode = False
        self.ui.StateLabel.setText("錄影分析中...")
        self.ui.StateLabel.setStyleSheet("color: white; background-color: #5a5a5a; font-weight: bold;")
        self._recorded_write_fps = write_fps
        # Slots are the tab's own methods, so Qt queues them onto the UI thread.
        self._convert_thread = TaskThread(lambda: bayer_pairs_to_bgr(frames), self)
        self._convert_thread.done.connect(self._on_recorded_frames)
        self._convert_thread.failed.connect(self._on_recorded_task_failed)
        self._convert_thread.start()

    def _on_recorded_task_failed(self, message):
        QMessageBox.warning(self, "錄影分析失敗", message)

    def _on_recorded_frames(self, result):
        """Hand the in-memory frames to the replay path, as if loaded from the files."""
        loader = self.video_loader
        if (self.sender() is not self._convert_thread or self.ui.cameraCheckBox.isChecked()
                or loader.video_name or loader.is_loading):
            return  # The user moved on (camera reopened or another video loaded).
        write_fps = self._recorded_write_fps
        front, side = result
        loader.video_path, loader.video_path_2 = self.video_filename, self.video_filename_2
        loader.video_name = os.path.splitext(os.path.basename(self.video_filename))[0]
        loader.video_name_2 = os.path.splitext(os.path.basename(self.video_filename_2))[0]
        loader.folder_path = os.path.dirname(self.video_filename)
        loader.video_frames, loader.video_frames_2 = front, side
        loader.total_frames = min(len(front), len(side))
        loader.video_fps_raw = write_fps
        loader.video_fps = round(normalize_fps(write_fps), 3)
        loader.video_size = (front[0].shape[1], front[0].shape[0])
        print(f"[AutoRecord] 轉色完成（{time.perf_counter() - self._record_stop_at:.1f} 秒），開始分析")
        self.checkVideoLoad()
    
    def onVideoWriteError(self, error_msg):
        """影片寫入失敗"""
        print(f"[Record] Error: {error_msg}")
        if self.ui.RecordStatelabel.text().startswith(WRITING_TEXT) or "錄影中" in self.ui.RecordStatelabel.text():
            self.ui.RecordStatelabel.setText("影片寫入失敗")
            self.ui.RecordStatelabel.setToolTip(error_msg)
        QMessageBox.warning(self, "錄影錯誤", f"影片寫入失敗：{error_msg}")

    def startAutoRecording(self):
        """偵測到投完一球：往回取 540 幀（約 3 秒）、再錄 60 幀，共 600 幀後由 analyzeFrame 存檔。

        資料夾與檔名的時間是影片第一幀的時間，不是觸發的時間。
        """
        if self.is_auto_recording or self.camera.manual_recording or self.camera.video_thread is None:
            return
        first_frame_time = self.camera.start_auto_recording()
        self._prepare_recording_paths(datetime.fromtimestamp(first_frame_time))
        self.is_auto_recording = True
        self._pitch_trigger_at = time.time()  # Rapsodo numbers read from now on are this pitch's
        self.ui.RecordStatelabel.setText("投球完成，錄影中...")
        actual_fps = self.camera.video_thread.camera2.get_fps() if self.camera.video_thread else None
        print(f"[AutoRecord] PITCHED, 往回取 {self.camera.recorded_frame_count()} 幀, 相機FPS: {actual_fps}")

    def stopAutoRecording(self):
        """收到 STOP 信號後在後台寫檔並自動回放。"""
        # 停止自動停止計時器
        # if hasattr(self, '_auto_stop_timer') and self._auto_stop_timer.isActive():
        #     self._auto_stop_timer.stop()
        
        if not self.is_auto_recording:
            return
        self.is_auto_recording = False
        
        # 停止 Camera 的自動錄影，取得所有錄製的幀
        frames_copy, actual_fps = self.camera.stop_auto_recording()
        
        # 若沒有任何幀，直接返回
        if not frames_copy:
            print("[AutoRecord] 無可寫入的幀，略過存檔")
            return
        
        write_fps = round(actual_fps)
        print(f"[AutoRecord] Actual recorded FPS: {actual_fps}, writing at {write_fps} FPS")
        self.ui.startPitchCheckBox.setCheckState(0)
        self.ui.RecordStatelabel.setText(f"{WRITING_TEXT} 0%")
        self.ui.RecordStatelabel.setToolTip(self.video_filename)

        # 寫檔和分析同時在背景執行：寫檔執行緒存 mp4，分析直接用記憶體中的幀
        self.video_writer_thread = FramesToVideoWriterThread(
            frames_copy, 
            self.video_filename, 
            self.video_filename_2, 
            fps=write_fps
        )
        self.video_writer_thread.finished.connect(self.onVideoWriteFinished)
        self.video_writer_thread.error.connect(self.onVideoWriteError)
        self.video_writer_thread.progress.connect(self._show_write_progress)
        self._start_writer(self.video_writer_thread)
        print(f"[AutoRecord] STOP, writing {len(frames_copy)} frames in background...")
        self.pitchCount += 1
        self.ui.PitchCountLabel.setText(f"{self.pitchCount}")
        # Called from the live-frame handler: leave live mode after it returns.
        QTimer.singleShot(0, lambda: self._begin_recorded_analysis(frames_copy, write_fps))

    def _draw_br_points(self, image):
        point = release_point(self.pose_estimater, self.wrist_speed_frame)
        return draw_release_points(image, [*self.br_points, point])

    def toggleShowBRPoints(self, state: int):
        self.show_br_points = (state == 2)
        if self.is_video and self.video_loader.total_frames:
            self.updateFrame(frame_num=self.ui.frameSlider.value())
        elif not self.is_video and hasattr(self, '_last_display_frames'):
            self.updateFrame(*self._last_display_frames)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PosePitchTabControl()
    window.show()
    sys.exit(app.exec_())
