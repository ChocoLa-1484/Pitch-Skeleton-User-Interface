
# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import sys
import os

# ``CONDA_PREFIX`` is not guaranteed to be set when this file is launched
# directly from VS Code or with an explicit Python executable.  ``sys.prefix``
# still points at the active conda environment in those cases.
conda_prefix = os.environ.get("CONDA_PREFIX", sys.prefix)
os.environ.setdefault("CONDA_PREFIX", conda_prefix)
qt_plugin_path = os.path.join(conda_prefix, "Library", "plugins", "platforms")
if os.path.isdir(qt_plugin_path):
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = qt_plugin_path
from PyQt5.QtWidgets import (QApplication, QMainWindow, QComboBox, QGroupBox,
    QFormLayout, QPushButton, QMessageBox, QLabel)

# vispy 必須在 PySpin 等第三方 DLL 被載入前鎖定 Qt 後端，
# 否則 PySpin 附帶的 DLL 會與 Qt 的 QtOpenGL 衝突，導致載入失敗。
import vispy
vispy.use('pyqt5')

# Load torch/model DLLs before the camera SDK as well (Windows DLL search order).
from Src.pose.model import Model
from Src.UI_Control.widgets.camera_widget import PoseCameraTabControl
from Src.UI_Control.widgets.video_widget_2 import PoseVideoTabControl
from Src.UI_Control.widgets.pitch_widget import PosePitchTabControl
from Src.UI_Control.widgets.video_widget_compare import PoseVideoCompareTabControl
from Src.UI_Control.forms.main_window import Ui_MainWindow
from Src.cameras.pitch_profiles import profile_serials, get_profile
from Src.calibration import calib_store
from Src.common.players import VENUES, VENUE_CODES, DEFAULT_VENUE
from Src.UI_Control.widgets.pitch_camera_settings import (PitchCameraSettingsDialog,
                                                         PitchCameraAssignmentsPanel)
from Src.UI_Control.widgets.appearance import configure_high_dpi, style_main_window
from Src.UI_Control.widgets.player_roster import PlayerSelector

class Main(QMainWindow):
    def __init__(self):
        super(Main, self).__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.model = Model()
        # Calibration (camera serials, intrinsics, extrinsics) is per venue; pick it
        # before any tab reads calibration files.
        self.venue = self._initial_venue()
        calib_store.set_venue(VENUE_CODES[self.venue])
        self.init_tabs()
        self.camera_tab.configure_settings(self.pitch_tab, self.camera_sources)
        self.configure_pitch_hand()
        self.configure_venue()
        self.configure_player()
        style_main_window(self)
        # Sizes depend on the stylesheet's fonts and padding, so align after styling.
        self._align_pitch_camera_rows(self._pitch_hand_form)

    def configure_player(self):
        """Player roster selector on the 2D tab, beside the typed English name."""
        ui = self.pitch_tab.ui
        self.player_selector = PlayerSelector(self._can_change_player)
        self.player_selector.set_venue(self.venue)  # only this venue's players
        ui.label_2.setText("選手:")
        ui.horizontalLayout_12.insertWidget(0, self.player_selector, 1)
        ui.PitcherID.setMaximumWidth(110)
        ui.PitcherID.setPlaceholderText("UnNamed")
        ui.PitcherID.setToolTip("未登記的選手可在此輸入英文名字（成為錄影資料夾名稱），空白則存到 UnNamed；"
                                "選擇名冊選手時自動帶入。")
        ui.addPitcherButton.setText("確定")
        self.player_selector.playerChanged.connect(self._player_changed)
        self._player_changed(self.player_selector.current_player())

    def _can_change_player(self):
        if self._capture_busy():
            QMessageBox.warning(self, "暫時無法切換", "錄影中請先停止錄影，再切換選手。")
            return False
        return True

    def _player_changed(self, player):
        if player is not None:
            self.set_pitch_hand(player["hand"])
        self.pitch_tab.set_current_player(player)

    def configure_pitch_hand(self):
        self.pitch_hand = "right" if self.pitch_tab.ui.pitchInput.isChecked() else "left"
        self._changing_pitch_hand = False
        group = QGroupBox("場地與左右投相機")
        form = QFormLayout(group)
        self.pitch_hand_combo = QComboBox()
        self.pitch_hand_combo.addItem("右投", "right")
        self.pitch_hand_combo.addItem("左投", "left")
        self.pitch_hand_combo.setCurrentIndex(self.pitch_hand_combo.findData(self.pitch_hand))
        form.addRow("投球手別", self.pitch_hand_combo)
        self.pitch_camera_assignments = PitchCameraAssignmentsPanel(self.can_edit_pitch_profiles)
        self.pitch_camera_assignments.saved.connect(self._pitch_profiles_saved)
        form.addRow(self.pitch_camera_assignments)
        self._pitch_hand_form = form
        edit = QPushButton("左右投相機設定（含外參）")
        form.addRow(edit)
        self.camera_tab.ui.verticalLayout_7.insertWidget(1, group)
        self.pitch_tab.pitch_hand_handler = self.set_pitch_hand
        self.video_tab.pitch_hand_handler = self.set_pitch_hand
        self.pitch_hand_combo.currentIndexChanged.connect(
            lambda: self.set_pitch_hand(self.pitch_hand_combo.currentData()))
        edit.clicked.connect(self.edit_pitch_profiles)
        self._sync_pitch_hand_controls()

    @staticmethod
    def _initial_venue():
        """The venue chosen last time (Db/Calibration/active_venue.json), else DEFAULT_VENUE."""
        names = {code: name for name, code in VENUE_CODES.items()}
        return names.get(calib_store.load_active_venue(), DEFAULT_VENUE)

    def configure_venue(self):
        """場地 menu at the top of the camera group: switches calibration and the save folder."""
        self.venue_combo = QComboBox()
        for venue in VENUES:
            self.venue_combo.addItem(f"{venue}（{VENUE_CODES[venue]}）", venue)
        self.venue_combo.setToolTip("切換場地會換成該場地的相機序號、內參與外參；"
                                    "錄影存到 Db/Record/<場地代碼>/。")
        self.venue_status = QLabel()
        self.venue_status.setWordWrap(True)
        form = self._pitch_hand_form
        form.insertRow(0, "場地", self.venue_combo)
        form.insertRow(1, self.venue_status)
        self.venue_combo.currentIndexChanged.connect(
            lambda: self.set_venue(self.venue_combo.currentData()))
        self.pitch_tab.venue_handler = self.set_venue
        self._sync_venue_controls()

    def _sync_venue_controls(self):
        self.venue_combo.blockSignals(True)
        self.venue_combo.setCurrentIndex(self.venue_combo.findData(self.venue))
        self.venue_combo.blockSignals(False)
        self.pitch_tab.set_venue(self.venue)
        if hasattr(self, "player_selector"):
            self.player_selector.set_venue(self.venue)
        self._update_venue_status()

    def _update_venue_status(self):
        """Say where this venue's calibration is read from, so a missing one is visible."""
        if not hasattr(self, "venue_status"):
            return
        hand = self.pitch_hand
        lines = [f"校正資料：Db/Calibration/{calib_store.VENUE}"]
        try:
            profile = get_profile(hand)
        except (ValueError, OSError) as exc:
            profile = None
            lines.append(f"相機配置讀取失敗：{exc}")
        if profile:
            for view, serial in (("CF", profile["front"]), ("CS", profile["side"])):
                try:
                    found = calib_store.intrinsic_source(serial, hand, view)
                except (ValueError, OSError) as exc:  # a damaged file must not stop the window opening
                    lines.append(f"{view} {serial}：內參讀取失敗（{exc}）")
                    continue
                state = ("本場地內參" if found and found[0] == "venue"
                         else "沿用未分場地的舊內參" if found else "尚無內參")
                lines.append(f"{view} {serial}：{state}")
        elif len(lines) == 1:
            lines.append("此場地尚未設定這個手別的相機序號。")
        self.venue_status.setText(chr(10).join(lines))

    def set_venue(self, venue):
        """Switch every venue menu, the calibration folder and (if open) the cameras."""
        if getattr(self, "_closing", False):
            return False
        if venue == self.venue or venue not in VENUE_CODES:
            return True
        if self._capture_busy():
            self._sync_venue_controls()
            QMessageBox.warning(self, "暫時無法切換", "錄影中請先停止錄影，再切換場地。")
            return False
        previous = calib_store.VENUE
        calib_store.set_venue(VENUE_CODES[venue])
        opened = [tab for tab in (self.camera_tab, self.pitch_tab) if tab.camera.is_opened]
        try:
            if opened:
                profile_serials(self.pitch_hand)
        except (ValueError, OSError) as exc:
            calib_store.set_venue(previous)
            self._sync_venue_controls()
            QMessageBox.warning(self, "無法切換場地", f"{venue}：{exc}")
            return False
        for tab in opened:
            tab.ui.cameraCheckBox.setChecked(False)
        self.venue = venue
        try:
            calib_store.save_active_venue(VENUE_CODES[venue])
        except OSError as exc:
            print(f"[Venue] 無法記住場地：{exc}")
        self.pitch_camera_assignments.reload()
        self._sync_venue_controls()
        self._pitch_profiles_saved()
        for tab in opened:
            tab.ui.cameraCheckBox.setChecked(True)
        return True

    def _align_pitch_camera_rows(self, form):
        """Give 場地, 投球手別 and the nested CF/CS rows one label column and one box height."""
        panel = self.pitch_camera_assignments
        rows = [(form, self.venue_combo), (form, self.pitch_hand_combo)] + [
            (panel.form, panel.stacks[role]) for role in ("front", "side")]
        labels = [layout.labelForField(field) for layout, field in rows]
        combos = (self.venue_combo, self.pitch_hand_combo)
        for widget in [*labels, *combos, *panel.fields.values()]:
            widget.ensurePolished()
        width = max(label.sizeHint().width() for label in labels)
        height = max(*(combo.sizeHint().height() for combo in combos),
                     *(edit.sizeHint().height() for edit in panel.fields.values()))
        for layout in (form, panel.form):
            layout.setHorizontalSpacing(8)
        for label in labels:
            label.setFixedWidth(width)
        for combo in combos:
            combo.setFixedHeight(height)
        for edit in panel.fields.values():
            edit.setFixedHeight(height)
        for stack in panel.stacks.values():
            stack.setFixedHeight(height)

    def _sync_pitch_hand_controls(self):
        hand = self.pitch_hand
        self.pitch_camera_assignments.set_hand(hand)
        self.pitch_hand_combo.blockSignals(True)
        self.pitch_hand_combo.setCurrentIndex(self.pitch_hand_combo.findData(hand))
        self.pitch_hand_combo.blockSignals(False)
        for button, selected in ((self.pitch_tab.ui.pitchInput, hand == "right"),
                                 (self.pitch_tab.ui.pitchInput_L, hand == "left")):
            button.blockSignals(True)
            button.setChecked(selected)
            button.blockSignals(False)
        for _, camera in self.camera_sources():
            camera.pitch_hand = hand
        for estimator in (self.pitch_tab.pose_estimater, self.pitch_tab.pose_estimater_2):
            estimator.setPitchHandId(10 if hand == "right" else 9)
        self.pitch_tab.pose_estimater_2.setKptId(10 if hand == "right" else 9)
        self.pitch_tab.apply_pitch_hand(hand)
        self.video_tab.set_pitch_hand(hand)
        self._update_venue_status()

    def _capture_busy(self):
        return (getattr(self.pitch_tab, "is_auto_recording", False)
                or any(camera.is_auto_recording or getattr(camera, "manual_recording", False)
                       for _, camera in self.camera_sources()))

    def set_pitch_hand(self, hand):
        if self._changing_pitch_hand or hand == self.pitch_hand:
            return True
        if self._capture_busy():
            self._sync_pitch_hand_controls()
            QMessageBox.warning(self, "暫時無法切換", "錄影中請先停止錄影，再切換左右投相機。")
            return False
        tabs = (self.camera_tab, self.pitch_tab)
        opened = [tab for tab in tabs if tab.camera.is_opened]
        try:
            # Offline playback still supports either hand before hardware is set.
            if opened:
                profile_serials(hand)
        except (ValueError, OSError) as exc:
            self._sync_pitch_hand_controls()
            QMessageBox.warning(self, "無法切換相機", str(exc))
            return False
        self._changing_pitch_hand = True
        try:
            for tab in opened:
                tab.ui.cameraCheckBox.setChecked(False)
            self.pitch_hand = hand
            self._sync_pitch_hand_controls()
            for tab in opened:
                tab.ui.cameraCheckBox.setChecked(True)
        finally:
            self._changing_pitch_hand = False
        return True

    def can_edit_pitch_profiles(self):
        if self._capture_busy() or any(camera.is_opened for _, camera in self.camera_sources()):
            QMessageBox.information(self, "請先關閉相機", "修改實體相機序號或外參檔前，請先關閉相機。")
            return False
        return True

    def _pitch_profiles_saved(self):
        self.video_tab.set_pitch_hand(self.pitch_hand, force=True)
        self._update_venue_status()

    def edit_pitch_profiles(self):
        if not self.can_edit_pitch_profiles():
            return
        if PitchCameraSettingsDialog(self).exec_():
            self.pitch_camera_assignments.reload()
            self._pitch_profiles_saved()

    def camera_sources(self):
        return [("2D 相機", self.camera_tab.camera), ("2D", self.pitch_tab.camera)]

    def closeEvent(self, event):
        # Destroying a combo box removes its items, which moves the current item and emits
        # currentIndexChanged; that must not switch (and remember) another venue.
        self._closing = True
        self.pitch_tab.venue_handler = None
        self.venue_combo.blockSignals(True)
        self.pitch_tab.single_video_scan_running = False
        self.camera_tab.settings_panel.timer.stop()
        self.camera_tab.preview_timer.stop()
        self.camera_tab.timer.stop()
        self.pitch_tab.timer.stop()
        self.video_tab._set_analysis_running(False)
        for tab in (self.pitch_tab, self.video_tab, self.video_compare_tab):
            tab.is_play = False
            if getattr(tab, '_play_timer', None) is not None:
                tab._play_timer.stop()
        for _, camera in self.camera_sources():
            if camera is not None:
                camera.close_camera()
        super().closeEvent(event)

    def init_tabs(self):
        self.camera_tab = PoseCameraTabControl()
        self.ui.Two_d_Tab.addTab(self.camera_tab, "2D 相機")
        self.pitch_tab = PosePitchTabControl(self.model, self)
        self.ui.Two_d_Tab.addTab(self.pitch_tab, "2D")
        self.video_tab = PoseVideoTabControl(self.model)
        self.ui.Two_d_Tab.addTab(self.video_tab, "3D")    
        self.video_compare_tab = PoseVideoCompareTabControl(self.model)
        self.ui.Two_d_Tab.addTab(self.video_compare_tab, "回放比較")    

if __name__ == '__main__':
    # Model configs, fonts and recordings use paths relative to this directory.
    # Support launching `python Src/UI_Control/main.py` from the project root.
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    configure_high_dpi()
    app = QApplication(sys.argv)
    main_window = Main()
    main_window.show()
    sys.exit(app.exec_())

