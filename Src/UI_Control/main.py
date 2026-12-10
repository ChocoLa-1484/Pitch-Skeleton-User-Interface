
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
from PyQt5.QtCore import QDate, QEvent, Qt, QTimer
from PyQt5.QtWidgets import (QApplication, QMainWindow, QComboBox, QDateEdit, QGroupBox,
    QFormLayout, QMessageBox, QLabel, QProgressDialog)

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
from Src.common.error_hook import install_error_hook
from Src.UI_Control.widgets.pitch_camera_settings import PitchCameraAssignmentsPanel
from Src.UI_Control.widgets.appearance import configure_high_dpi, style_main_window
from Src.UI_Control.widgets.player_roster import PlayerSelector
from Src.UI_Control.widgets.camera_tuning import CameraTuningPage
from Src.cameras.video_threads import detect_connected_serials
from Src.cameras.manual_recording import remove_leftover_spools
from Src.paths import MANUAL_RECORD_DIR, RECORD_DIR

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
        self.camera_tab.configure_settings(self.pitch_tab)
        self.configure_camera_tuning()
        self.configure_pitch_hand()
        self.configure_venue()
        self.configure_player()
        style_main_window(self)
        # Sizes depend on the stylesheet's fonts and padding, so align after styling.
        self._align_pitch_camera_rows(self._pitch_hand_form)
        self._shown_tab = self.ui.Two_d_Tab.currentIndex()
        self.ui.Two_d_Tab.currentChanged.connect(self._tab_changed)

    def _tab_page(self, index):
        widget = self.ui.Two_d_Tab.widget(index)
        return getattr(widget, "page", widget)

    def _tab_changed(self, index):
        """Leaving a tab closes the cameras it opened, so only the tab in view holds them.
        A recording is never cut short: the switch is undone with a warning instead."""
        if getattr(self, "_closing", False):
            return
        page = self._tab_page(index)
        leaving = [tab for tab in (self.camera_tab, self.pitch_tab)
                   if tab is not page and tab.camera.is_opened]
        if leaving and self._capture_busy():
            tabs = self.ui.Two_d_Tab
            tabs.blockSignals(True)
            tabs.setCurrentIndex(self._shown_tab)
            tabs.blockSignals(False)
            QMessageBox.warning(self, "錄影中", "錄影中請先停止錄影，再切換分頁。")
            return
        for tab in leaving:
            tab.ui.cameraCheckBox.setChecked(False)
        self._shown_tab = index

    def configure_player(self):
        """Player roster selector on the 2D tab, beside the typed English name."""
        ui = self.pitch_tab.ui
        self.player_selector = PlayerSelector(self._can_change_player)
        self.player_selector.set_venue(self.venue)  # only this venue's players
        ui.label_2.setText("選手")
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
        if player is not None and player["hand"] in ("right", "left"):
            self.set_pitch_hand(player["hand"])  # 「兩手」的選手：保留目前手別，交給自動偵測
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
        self.pitch_camera_assignments = PitchCameraAssignmentsPanel(
            self.can_edit_pitch_profiles, detect=detect_connected_serials, can_scan=self._scan_blocked)
        self.pitch_camera_assignments.saved.connect(self._pitch_profiles_saved)
        form.addRow(self.pitch_camera_assignments)
        self._pitch_hand_form = form
        self.camera_tab.ui.verticalLayout_7.insertWidget(1, group)
        self.pitch_tab.pitch_hand_handler = self.set_pitch_hand
        self.pitch_tab.auto_hand_handler = self.auto_switch_pitch_hand
        self.video_tab.pitch_hand_handler = self.set_pitch_hand
        self.pitch_hand_combo.currentIndexChanged.connect(
            lambda: self.set_pitch_hand(self.pitch_hand_combo.currentData()))
        # Opening cameras while the startup scan still lists them could disturb either side.
        for tab in (self.camera_tab, self.pitch_tab):
            tab.before_camera_open = self.pitch_camera_assignments.wait_for_scan
        self._sync_pitch_hand_controls()
        # The hand shown now, not the one a previous session left in calibration_session.json.
        self._remember_pitch_hand()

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
        # The calibration date: 校正中心 saves intrinsics and extrinsics under it.
        self.calib_date = QDateEdit()
        self.calib_date.setCalendarPopup(True)
        self.calib_date.setDisplayFormat("yyyy/MM/dd")
        self.calib_date.setDate(QDate.fromString(calib_store.load_main_session()["date"], "yyyyMMdd"))
        self.calib_date.setToolTip("校正日期：校正中心的內參、外參存到這一天的資料夾。")
        self.calib_date.dateChanged.connect(self._calib_date_changed)
        form.insertRow(2, "日期", self.calib_date)
        self.venue_combo.currentIndexChanged.connect(
            lambda: self.set_venue(self.venue_combo.currentData()))
        self.pitch_tab.venue_handler = self.set_venue
        self._sync_venue_controls()

    def _calib_date_changed(self, date):
        try:
            calib_store.save_main_session(date=date.toString("yyyyMMdd"))
        except (OSError, ValueError) as exc:
            print(f"[Calibration] 無法記住日期：{exc}")

    def changeEvent(self, event):
        # Back from the calibration center: it shares the venue and date with this window.
        if event.type() == QEvent.ActivationChange and self.isActiveWindow():
            self.sync_shared_calibration_settings()
        super().changeEvent(event)

    def sync_shared_calibration_settings(self):
        """Follow a venue or date chosen in the calibration center. While recording the venue
        stays as it is (the next time this window comes to the front it is tried again)."""
        if getattr(self, "_closing", False) or not hasattr(self, "calib_date"):
            return
        try:
            code = calib_store.load_active_venue()
            session = calib_store.load_main_session()
        except (OSError, ValueError) as exc:
            print(f"[Calibration] 無法讀取校正中心的設定：{exc}")
            return
        date = session["date"]
        hand = session["hand"]
        names = {c: n for n, c in VENUE_CODES.items()}
        venue = names.get(code)
        cameras_open = any(camera.is_opened for _, camera in self.camera_sources())
        if venue == self.venue or not cameras_open:
            # Only open cameras make set_venue refuse; with none open it is tried again.
            self._refused_venue_code = None
        if hand == self.pitch_hand or not cameras_open:
            self._refused_hand = None
        # Try a refused venue or hand once: closing the refusal's warning brings this window
        # back to the front, which would otherwise try (and warn) again forever.
        want_venue = bool(venue) and venue != self.venue and code != getattr(self, "_refused_venue_code", None)
        want_hand = (hand in ("right", "left") and hand != self.pitch_hand
                     and hand != getattr(self, "_refused_hand", None))
        if (want_venue or want_hand) and not self._capture_busy():
            if want_venue and want_hand and cameras_open:
                self._follow_shared_venue_and_hand(venue, code, hand)
            else:
                # The venue first: the hand's cameras are those of the venue it is used at.
                if want_venue:
                    self._refused_venue_code = code
                    if self.set_venue(venue):
                        self._refused_venue_code = None
                if want_hand:
                    self._follow_shared_hand(hand)
        shown = QDate.fromString(date, "yyyyMMdd")
        if shown.isValid() and shown != self.calib_date.date():
            self.calib_date.blockSignals(True)
            self.calib_date.setDate(shown)
            self.calib_date.blockSignals(False)

    def _follow_shared_hand(self, hand):
        """A pitching hand chosen in the calibration center (tried once if refused)."""
        self._refused_hand = hand
        if self.set_pitch_hand(hand):
            self._refused_hand = None
        else:
            self._remember_pitch_hand()  # the file shows the hand actually in use again

    def _follow_shared_venue_and_hand(self, venue, code, hand):
        """Both chosen in the calibration center while cameras are open: the new hand's cameras
        are checked at the new venue, and the cameras are closed and reopened once."""
        self._refused_venue_code, self._refused_hand = code, hand
        previous = calib_store.VENUE
        calib_store.set_venue(code)
        try:
            profile_serials(hand)
            error = None
        except (ValueError, OSError) as exc:
            error = exc
        finally:
            calib_store.set_venue(previous)
        if error is not None:
            name = "左投" if hand == "left" else "右投"
            self._remember_pitch_hand()  # the file shows the hand actually in use again
            QMessageBox.warning(self, "無法切換場地與手別", f"{venue}／{name}：{error}")
            return
        opened = [tab for tab in (self.camera_tab, self.pitch_tab) if tab.camera.is_opened]
        restore = self._close_for_switch(opened)
        # With the cameras closed neither switch checks or reopens them.
        if self.set_venue(venue):
            self._refused_venue_code = None
        if self.set_pitch_hand(hand):
            self._refused_hand = None
        self._reopen_after_switch(opened, restore)

    def _remember_pitch_hand(self):
        """校正中心用主程式目前的手別決定 CF／CS 序號。"""
        try:
            calib_store.save_main_session(hand=self.pitch_hand)
        except (OSError, ValueError) as exc:
            print(f"[Calibration] 無法記住投球手別：{exc}")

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
        restore = self._close_for_switch(opened)
        self.venue = venue
        try:
            calib_store.save_active_venue(VENUE_CODES[venue])
        except OSError as exc:
            print(f"[Venue] 無法記住場地：{exc}")
        self.pitch_camera_assignments.reload()
        self._sync_venue_controls()
        self._pitch_profiles_saved()
        self._reopen_after_switch(opened, restore)
        return True

    @staticmethod
    def _close_for_switch(tabs):
        """Close these tabs' cameras for a hand or venue switch. Closing a camera ends its pitch
        analysis and turns its live skeleton off, so what was on is returned to restore it."""
        def checked(tab, name):
            box = getattr(tab.ui, name, None)
            return box is not None and box.isChecked()
        analysing = [tab for tab in tabs if checked(tab, "startPitchCheckBox")]
        skeletons = [tab for tab in tabs if tab not in analysing and checked(tab, "showSkeletonCheckBox")]
        for tab in tabs:
            tab.ui.cameraCheckBox.setChecked(False)
        return analysing, skeletons

    @staticmethod
    def _reopen_after_switch(tabs, restore):
        analysing, skeletons = restore
        for tab in tabs:
            tab.ui.cameraCheckBox.setChecked(True)
        for tab in analysing:
            if tab.camera.is_opened:
                tab.ui.startPitchCheckBox.setCheckState(2)
        for tab in skeletons:
            if tab.camera.is_opened:
                tab.ui.showSkeletonCheckBox.setCheckState(2)

    def _align_pitch_camera_rows(self, form):
        """Give 場地, 日期, 投球手別 and the nested rows one label column and one box height."""
        panel = self.pitch_camera_assignments
        rows = [(form, self.venue_combo), (form, self.calib_date), (form, self.pitch_hand_combo),
                (panel.form, panel.hand_status)] + [
            (panel.form, panel.stacks[role]) for role in ("front", "side")]
        labels = [layout.labelForField(field) for layout, field in rows]
        combos = (self.venue_combo, self.calib_date, self.pitch_hand_combo)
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
            restore = self._close_for_switch(opened)
            self.pitch_hand = hand
            self._sync_pitch_hand_controls()
            self._remember_pitch_hand()
            self._reopen_after_switch(opened, restore)
        finally:
            self._changing_pitch_hand = False
        return True

    def auto_switch_pitch_hand(self, hand):
        """2D 投球分析自動偵測到另一手的投手：換成那一手的相機與設定。
        不跳對話框（分析正在進行），回傳要顯示在分頁上的訊息。"""
        name = "左投" if hand == "left" else "右投"
        if hand == self.pitch_hand:
            return ""
        player = self.player_selector.current_player() if hasattr(self, "player_selector") else None
        if player is not None and player.get("hand") in ("right", "left") and player.get("hand") != hand:
            registered = "左投" if player.get("hand") == "left" else "右投"
            return f"偵測到{name}，但名冊登記 {player.get('code', '')} 為{registered}，未切換。"
        if self._capture_busy():
            return f"偵測到{name}，錄影中暫不切換。"
        opened = [tab for tab in (self.camera_tab, self.pitch_tab) if tab.camera.is_opened]
        try:
            if opened:
                profile_serials(hand)
        except (ValueError, OSError) as exc:
            return f"偵測到{name}，但無法切換：{exc}"
        if not self.set_pitch_hand(hand):
            return f"偵測到{name}，但無法切換。"
        if any(not tab.camera.is_opened for tab in opened):
            # The switch closed the cameras, but the other hand's pair did not open.
            return f"偵測到{name}，已換成{name}的設定，但{name}的相機無法開啟，投球分析已停止。"
        return f"偵測到{name}，已換成{name}的相機與設定（這一球沒有錄影）。"

    def _scan_blocked(self):
        """Listing cameras while they stream could disturb capture; their serials are known anyway."""
        if any(camera.is_opened for _, camera in self.camera_sources()):
            return "相機開啟中，關閉相機後再按「偵測相機」。"
        return ""

    def can_edit_pitch_profiles(self):
        if self._capture_busy() or any(camera.is_opened for _, camera in self.camera_sources()):
            QMessageBox.information(self, "請先關閉相機", "修改實體相機序號或外參檔前，請先關閉相機。")
            return False
        return True

    def _pitch_profiles_saved(self):
        self.video_tab.set_pitch_hand(self.pitch_hand, force=True)
        self._update_venue_status()

    def camera_sources(self):
        return [("2D 相機", self.camera_tab.camera), ("2D", self.pitch_tab.camera)]

    def configure_camera_tuning(self):
        """Camera parameters inside 「相機設定」, the same page as calibrate.py's 「相機參數」 tab:
        front image left, side image right, settings below each, applied while they change.
        Leaving a tab closes its cameras, so the page only ever follows this tab's own."""
        self.tuning_tab = CameraTuningPage(
            self._tuning_cameras, self._tuning_frames, self._tuning_lock, fps=self._tuning_fps,
            idle_text="")
        self.camera_tab.attach_tuning(self.tuning_tab)

    def _live_camera(self):
        camera = self.camera_tab.camera
        thread = getattr(camera, "video_thread", None)
        if camera.is_opened and thread is not None and getattr(thread, "running", False):
            return camera
        return None

    def _tuning_cameras(self):
        camera = self._live_camera()
        if camera is None:
            return None, None
        return (getattr(camera.video_thread, "camera1", None), getattr(camera.video_thread, "camera2", None))

    def _tuning_frames(self):
        if self._live_camera() is None:
            return None
        frames = (self.camera_tab.last_frame_cf, self.camera_tab.last_frame_cs)
        return frames if all(frame is not None for frame in frames) else None

    def _tuning_fps(self):
        camera = self._live_camera()
        rate = getattr(camera.video_thread, "rate", None) if camera is not None else None
        return rate.value if rate is not None else None

    def _tuning_lock(self):
        return "錄影中暫停調整，停止錄影後即可使用。" if self._capture_busy() else ""

    def _pending_writers(self):
        """Background threads still writing a recording's videos."""
        writers = [*getattr(self.camera_tab, "manual_writers", ()), *getattr(self.pitch_tab, "_writers", ())]
        return [writer for writer in writers if not writer.isFinished()]

    def _close_after_writing(self):
        """Keep the window (and the process) until the videos are written, then close it. The
        window stays responsive meanwhile; a dialog says why it has not closed yet."""
        if getattr(self, "_write_wait", None) is not None:
            return
        print("[Record] 影片寫入中，寫完後自動關閉程式")
        dialog = QProgressDialog("影片寫入中，寫完後會自動關閉程式…", None, 0, 0, self)
        dialog.setWindowTitle("請稍候")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setWindowFlag(Qt.WindowCloseButtonHint, False)
        dialog.setMinimumDuration(0)
        timer = QTimer(self)
        timer.timeout.connect(self._check_writes_before_close)
        self._write_wait = (dialog, timer)
        timer.start(200)
        dialog.show()

    def _check_writes_before_close(self):
        dialog, timer = self._write_wait
        if self._pending_writers():
            if not dialog.isVisible():
                dialog.show()  # Esc hides it, but the window is still waiting to close
            return
        timer.stop()
        dialog.hide()
        dialog.deleteLater()
        self._write_wait = None
        self.close()

    def closeEvent(self, event):
        # Closing the cameras first saves a manual recording in progress (written in the
        # background); the process must not end before every video is written.
        for tab in (self.camera_tab, self.pitch_tab):
            tab.ui.cameraCheckBox.setChecked(False)
        if self._pending_writers():
            event.ignore()
            self._close_after_writing()
            return
        # Destroying a combo box removes its items, which moves the current item and emits
        # currentIndexChanged; that must not switch (and remember) another venue.
        self._closing = True
        self.pitch_tab.venue_handler = None
        self.venue_combo.blockSignals(True)
        self.pitch_tab.single_video_scan_running = False
        self.tuning_tab.stop()
        self.pitch_camera_assignments.stop_scan()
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
        self.pitch_tab.stopTabletCapture()  # releases the capture card (waits for an OCR read)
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
    install_error_hook()
    # Raw frames of recordings a crash or power cut ended (tens of GB, and no use without
    # their recording) would take the room later recordings need.
    remove_leftover_spools((RECORD_DIR, MANUAL_RECORD_DIR))
    app = QApplication(sys.argv)
    main_window = Main()
    main_window.show()
    sys.exit(app.exec_())

