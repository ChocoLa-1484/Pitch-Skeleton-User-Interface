
# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

from PyQt5.QtWidgets import *
from Src.UI_Control.widgets.toggle_button import busy, replace_checkbox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
import numpy as np
import sys
import cv2
import os
from pathlib import Path
from Src.paths import MANUAL_RECORD_DIR
from Src.calibration import calib_store
from Src.UI_Control.forms.camera_ui import Ui_camera_ui
from datetime import datetime
from Src.cameras.video_control import Camera
from Src.cameras.pitch_profiles import save_recording_context


def save_image(path, image):
    """cv2.imwrite cannot open a path with Chinese characters on Windows; encode, then write."""
    ok, data = cv2.imencode(os.path.splitext(path)[1] or ".jpg", image)
    if not ok:
        return False
    data.tofile(path)
    return True


def clock_text(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"

class PoseCameraTabControl(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_camera_ui()
        self.ui.setupUi(self)
        # 「開啟相機」 is a button: 連接相機, and 中斷連接 while connected.
        self.ui.cameraCheckBox = replace_checkbox(self.ui.cameraCheckBox)
        # self.model = model
        # self.init_pose_estimater()
        self.initVar()
        self.bindUI()

    def configure_settings(self, pitch_tab):
        """Keep the live camera controls in one place."""
        self.pitch_tab = pitch_tab
        self.ui.settingGroupBox.setTitle("相機與 2D 設定")
        self.ui.settingGroupBox.setMinimumSize(440, 0)
        self.ui.settingGroupBox.setMaximumWidth(480)
        self.ui.displayGroupbox.hide()  # This preview tab has no pose estimator.
        # The form's "(0, 0) - " placeholder never showed anything useful.
        self.ui.ResolutionLabel.clear()
        self.ui.ResolutionLabel.hide()
        self.ui.CameraSettingGroupBox.setTitle("相機開關／拍照／錄影")
        self._arrange_camera_controls()

        # The controls remain usable on laptops without forcing a tall window.
        self.ui.horizontalLayout_4.removeWidget(self.ui.settingGroupBox)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(465)
        scroll.setMaximumWidth(505)
        # A scroll bar that came and went (with the status lines) would shift every field sideways.
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        scroll.setWidget(self.ui.settingGroupBox)
        self.ui.horizontalLayout_4.addWidget(scroll)

    def _arrange_camera_controls(self):
        """連接相機 and 輔助線 on top, 拍照 and 錄影 below as two equal buttons. The camera is chosen
        by the serials of the venue and pitching hand, so there is no camera ID; the measured
        FPS is shown in the preview titles."""
        ui = self.ui
        for widget in (ui.CameraIdLabel, ui.CameraIdInput, ui.FPSLabel, ui.FPSInfoLabel):
            widget.hide()
        grid = ui.gridLayout
        for widget in (ui.cameraCheckBox, ui.recordCheckBox, ui.pictureButton):
            grid.removeWidget(widget)
        # The check box stays the recording state (its handler starts and stops the recording);
        # the button shows and changes it.
        ui.recordCheckBox.hide()
        self.recordButton = QPushButton("開始錄影", ui.CameraSettingGroupBox)
        self.recordButton.setObjectName("recordButton")
        self.recordButton.setCheckable(True)
        self.recordButton.toggled.connect(ui.recordCheckBox.setChecked)
        ui.recordCheckBox.toggled.connect(self._show_record_state)
        for button in (ui.pictureButton, self.recordButton):
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.guidesCheckBox = QCheckBox("輔助線", ui.CameraSettingGroupBox)
        self.guidesCheckBox.setToolTip("在正面、側面畫面上顯示三等分線與中心十字")
        grid.addWidget(ui.cameraCheckBox, 0, 0)
        grid.addWidget(self.guidesCheckBox, 0, 1)
        grid.addWidget(ui.pictureButton, 1, 0)
        grid.addWidget(self.recordButton, 1, 1)
        # Recording time, video writing progress, saved photos and videos, camera problems.
        self.statusLabel = QLabel(ui.CameraSettingGroupBox)
        self.statusLabel.setObjectName("cameraStatusLabel")
        self.statusLabel.setWordWrap(True)
        self.statusLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
        grid.addWidget(self.statusLabel, 2, 0, 1, 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

    def show_status(self, text, tip="", error=False):
        label = getattr(self, "statusLabel", None)
        if label is None:
            if error:
                print(f"[Camera] {text}")
            return
        label.setText(text)
        label.setToolTip(tip)
        label.setStyleSheet("color: #b42318;" if error else "color: #1f2937;")

    def _show_record_state(self, *_):
        # The check box's state, not the signal's: a refused start unchecks the box inside its
        # own stateChanged, and the toggled(True) Qt sends after that is out of date.
        recording = self.ui.recordCheckBox.isChecked()
        self.recordButton.blockSignals(True)
        self.recordButton.setChecked(recording)
        self.recordButton.blockSignals(False)
        self.recordButton.setText("停止錄影" if recording else "開始錄影")

    def attach_tuning(self, page):
        """The shared camera-parameter page (front and side images with their settings below)
        takes the place of this tab's own two previews."""
        for view in (self.ui.FrameView, self.ui.FrameView_2):
            view.hide()
        self.ui.verticalLayout.addWidget(page, 1)
        self.tuning_page = page
        self.guidesCheckBox.toggled.connect(page.set_guides)

    def initVar(self):
        """Initialize variables and timer."""
        self.camera = Camera()
        self.timer = QTimer()
        self.timer.timeout.connect(self.analyzeFrame)
        self.camera_scene = QGraphicsScene()
        self.camera_scene_2 = QGraphicsScene()
        self.last_frame_cf = None
        self.last_frame_cs = None
        self.photo_dir = None  # 每次開相機的照片放同一個資料夾（同一個機位）
        self.manual_writers = []  # 手動錄影（ManualRecorder），寫完影片前都要留著
        self._shown_record_second = None

    def bindUI(self):
        """Bind UI elements to their corresponding functions."""
        self.ui.cameraCheckBox.stateChanged.connect(self.toggleCamera)
        self.ui.recordCheckBox.stateChanged.connect(self.toggleRecord)
        self.ui.pictureButton.clicked.connect(self.savePicture)

    def toggleCamera(self, state:int):
        """Toggle the camera on/off based on checkbox state."""
        if state == 2:
            # Leaving a tab closes its cameras, so this only guards against a missed switch.
            pitch_tab = getattr(self, "pitch_tab", None)
            if pitch_tab is not None and pitch_tab.camera.is_opened:
                self.ui.cameraCheckBox.blockSignals(True)
                self.ui.cameraCheckBox.setChecked(False)
                self.ui.cameraCheckBox.blockSignals(False)
                QMessageBox.warning(self, "無法開啟相機", "「2D 投球分析」分頁正在使用相機，請先關閉。")
                return
            before_open = getattr(self, "before_camera_open", None)
            if before_open is not None:
                before_open()  # e.g. let a camera scan finish first
            error = None
            with busy(self.ui.cameraCheckBox):
                try:
                    self.camera.toggleCamera(True)
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
                    self.camera.close_camera()  # whatever opened before the failure
                    self.ui.cameraCheckBox.blockSignals(True)
                    self.ui.cameraCheckBox.setChecked(False)
                    self.ui.cameraCheckBox.blockSignals(False)
            if error is not None:
                self.show_status(f"無法連接相機：{error}", error=True)
                QMessageBox.warning(self, "無法連接相機", error)
                return
            self.photo_dir = None  # 重新開相機視為新的機位，照片放新資料夾
            self.show_status("相機已連接。")
            self.timer.start(10)
        else:
            if self.ui.recordCheckBox.isChecked():
                # Stop the recording first: it is written from what was recorded so far.
                self.ui.recordCheckBox.setChecked(False)
            self.camera.toggleCamera(False)
            self.timer.stop()
            # A closed camera has no current image: 「拍照」 must not save the last one again.
            self.last_frame_cf = self.last_frame_cs = None
            if not any(not w.isFinished() for w in self.manual_writers):
                self.show_status("")

    def toggleRecord(self, state:int):
        """Start or stop video recording."""
        if state == 2:
            if not self.startRecording():
                self.ui.recordCheckBox.blockSignals(True)
                self.ui.recordCheckBox.setChecked(False)
                self.ui.recordCheckBox.blockSignals(False)
                self._show_record_state()
                return
            self.ui.showSkeletonCheckBox.setChecked(False)
        else:
            recorder = self.camera.stop_recording()
            if recorder is None:
                return
            seconds = recorder.seconds()
            if recorder.phase == "failed":
                # Its failed signal shows the reason; there is nothing to write.
                self.show_status(f"錄影儲存失敗：{recorder.error}", error=True)
                return
            print(f"[Record] 停止手動錄影（{seconds:.1f} 秒），背景寫成影片")
            if recorder.phase != "saved":  # a saved one has already said so
                self.show_status(f"影片寫入中 {recorder.percent}%（錄了 {clock_text(seconds)}）",
                                 recorder.paths[0])

    def _keep_recorder(self, recorder):
        """Keep every recording until its videos are written: a running QThread whose last
        reference goes ends the whole process, and the main window waits for these to close."""
        recorder.progress.connect(self._record_progress)
        recorder.saved.connect(self._record_saved)
        recorder.failed.connect(self._record_failed)
        self.manual_writers = [w for w in self.manual_writers if not w.isFinished()] + [recorder]

    def _record_progress(self, percent):
        recorder = self.sender()
        if recorder is not None and recorder.phase == "writing":
            name = os.path.basename(recorder.paths[0])
            self.show_status(f"影片寫入中 {percent}%：{name}", recorder.paths[0])

    def _record_saved(self, front, side, frames, fps):
        folder = os.path.dirname(front)
        self.show_status(f"影片已儲存（{frames} 幀，{fps:.1f} FPS）：{folder}", f"{front}\n{side}")

    def _record_failed(self, message):
        self.show_status(f"錄影儲存失敗：{message}", error=True)
        QMessageBox.warning(self, "錄影儲存失敗", message)

    def startRecording(self):
        """Start recording the video; False (and the reason shown) when it cannot."""
        # 到秒：同一分鐘再錄一段（前一段可能還在寫檔）不能寫進同一個資料夾與檔名
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 手動錄影不是投球資料，放在 Record 之外；實際幀率以影片本身為準
        output_dir = f'{MANUAL_RECORD_DIR.as_posix()}/{current_time}'
        refusal = self.camera.recording_refusal(output_dir)
        if refusal:  # before the folder is made: a refused recording leaves nothing behind
            self.show_status(f"無法錄影：{refusal}", error=True)
            QMessageBox.warning(self, "無法錄影", refusal)
            return False
        os.makedirs(output_dir, exist_ok=True)
        thread = self.camera.video_thread
        if thread is not None:
            try:
                save_recording_context(output_dir, self.camera.pitch_hand, thread.serial_front, thread.serial_side)
            except (ValueError, OSError) as exc:
                # Only the cameras' hand and calibration note beside the videos; record anyway.
                print(f"[Record] 未存相機資訊：{exc}")
        video_filename = os.path.join(output_dir, f'CF_{current_time}.mp4')
        video_filename_2 = os.path.join(output_dir, f'CS_{current_time}.mp4')
        self.ui.showSkeletonCheckBox.setChecked(False)
        if not self.camera.startRecording(video_filename, video_filename_2, on_ready=self._keep_recorder):
            reason = self.camera.record_error or "相機未連接。"
            self.show_status(f"無法錄影：{reason}", error=True)
            QMessageBox.warning(self, "無法錄影", reason)
            return False
        self._shown_record_second = None
        self.show_status("錄影中 00:00（全幀率，停止後寫成影片）", output_dir)
        return True

    def analyzeFrame(self):
        """Analyze and process each frame from the camera."""
        latest = self.camera.take_latest_frames()
        if latest is not None:
            # The parameter page draws these; this tab keeps them for 「拍照」. Each take is a
            # new array that the capture thread never writes again, so no copy is needed.
            self.last_frame_cf, self.last_frame_cs = latest[0], latest[1]
            if getattr(self, "tuning_page", None) is None:
                self.update_frame(self.last_frame_cf, self.last_frame_cs)
        lost = self.camera.lost()
        if lost:
            self._camera_lost(lost)
            return
        if self.camera.manual_recording:
            problem = self.camera.manual_record_problem()
            if problem:
                # Disk full or too slow: the recorder kept what it had; write that. A failed
                # recording's own signal shows its reason, so no second warning.
                failed = self.camera.manual_record_failed()
                self.ui.recordCheckBox.setChecked(False)
                if not failed:
                    QMessageBox.warning(self, "錄影已自動停止", problem)
                return
            second = int(self.camera.manual_record_seconds())
            if second != self._shown_record_second:
                self._shown_record_second = second
                self.show_status(f"錄影中 {clock_text(second)}（全幀率，停止後寫成影片）",
                                 os.path.dirname(self.camera.video_path or ""))

    def _camera_lost(self, reason):
        """The cameras stopped delivering images: show the button as disconnected, keep what a
        recording has, and say why."""
        self.ui.cameraCheckBox.setChecked(False)
        self.show_status(reason, error=True)
        QMessageBox.warning(self, "相機已中斷", reason)

    def savePicture(self):
        """Save current CF/CS snapshots from latest buffered frames."""
        if self.last_frame_cf is None or self.last_frame_cs is None:
            QMessageBox.warning(self, "無法儲存照片", "目前沒有可儲存的影像，請先連接相機。")
            return

        if self.photo_dir is None:
            # Photos belong to the current venue's calibration: Calibration/<場地>/photos/<日期_時分>/
            self.photo_dir = Path(calib_store.CALIB_DIR) / "photos" / datetime.now().strftime("%Y%m%d_%H%M")
        output_dir = str(self.photo_dir)
        # Each camera is identified by its serial: cf_<序號>/、cs_<序號>/.
        thread = self.camera.video_thread
        serials = (getattr(thread, "serial_front", None), getattr(thread, "serial_side", None))
        cf_dir, cs_dir = (os.path.join(output_dir, f"{view}_{serial}" if serial else view)
                          for view, serial in zip(("cf", "cs"), serials))
        os.makedirs(cf_dir, exist_ok=True)
        os.makedirs(cs_dir, exist_ok=True)

        # Use shared running index so cf/cs are always paired (01, 02, ...).
        max_idx = 0
        for d in (cf_dir, cs_dir):
            for name in os.listdir(d):
                stem, ext = os.path.splitext(name)
                if ext.lower() not in ('.jpg', '.jpeg', '.png'):
                    continue
                if stem.isdigit():
                    max_idx = max(max_idx, int(stem))

        next_idx = max_idx + 1
        filename = f"{next_idx:02d}.jpg"
        cf_path = os.path.join(cf_dir, filename)
        cs_path = os.path.join(cs_dir, filename)

        # QImage 顯示用 rgbSwapped，這裡直接用原始 BGR frame 儲存即可。
        try:
            ok = save_image(cf_path, self.last_frame_cf) and save_image(cs_path, self.last_frame_cs)
            error = "" if ok else "影像編碼失敗"
        except OSError as exc:
            ok, error = False, str(exc)
        if ok:
            self.show_status(f"照片已儲存（第 {next_idx:02d} 組）：{output_dir}", f"{cf_path}\n{cs_path}")
        else:
            self.show_status(f"照片儲存失敗：{error}", error=True)
            QMessageBox.warning(self, "儲存失敗", f"照片儲存失敗，請確認資料夾權限或磁碟空間。\n{error}")

    def update_frame(self, frame: np.ndarray, frame_2: np.ndarray):
        """Update the displayed frame with additional analysis."""
        # drawed_img = self.image_drawer.drawInfo(img = frame, kpt_buffer = self.pose_estimater.kpt_buffer)
        self.showImage(frame, self.camera_scene, self.ui.FrameView)
        self.showImage(frame_2, self.camera_scene_2, self.ui.FrameView_2)

    def showImage(self, image: np.ndarray, scene: QGraphicsScene, GraphicsView: QGraphicsView):
        """Display an image in the QGraphicsView."""
        scene.clear()
        h, w = image.shape[:2]
        qImg = QImage(image, w, h, 3 * w, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(qImg)
        scene.addPixmap(pixmap)
        GraphicsView.setScene(scene)
        GraphicsView.setAlignment(Qt.AlignLeft)
        GraphicsView.fitInView(scene.sceneRect(), Qt.KeepAspectRatio)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PoseCameraTabControl()
    window.show()
    sys.exit(app.exec_())
