
# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

from PyQt5.QtWidgets import *
from Src.UI_Control.widgets.toggle_button import replace_checkbox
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
from Src.cameras.video_threads import FramesToVideoWriterThread
from Src.cameras.pitch_profiles import save_recording_context

# Manual recording keeps every raw frame in memory (about 0.7 GB per second), as on the 2D tab.
MANUAL_RECORD_MAX_S = 15

class PoseCameraTabControl(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_camera_ui()
        self.ui.setupUi(self)
        # 「開啟相機」 is a button: 連接相機, and 中斷相機 while connected.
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
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

    def _show_record_state(self, recording):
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
        self.manual_writers = []  # 手動錄影的背景寫檔執行緒（寫完前都要留著）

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
            try:
                self.camera.toggleCamera(True)
            except Exception as exc:
                self.ui.cameraCheckBox.setChecked(False)
                QMessageBox.warning(self, "無法開啟相機", str(exc))
                return
            # self.ui.ResolutionLabel.setText(f"(0, 0) - ({frame_width} x {frame_height}), FPS: {fps}")
            self.photo_dir = None  # 重新開相機視為新的機位，照片放新資料夾
            self.timer.start(10)
        else:
            if self.ui.recordCheckBox.isChecked():
                # Save the recording first: its frames are released with the camera.
                self.ui.recordCheckBox.setChecked(False)
            self.camera.toggleCamera(False)
            self.timer.stop()
            # A closed camera has no current image: 「拍照」 must not save the last one again.
            self.last_frame_cf = self.last_frame_cs = None

    def toggleRecord(self, state:int):
        """Start or stop video recording."""
        if state == 2:
            self.startRecording()
            self.ui.showSkeletonCheckBox.setChecked(False)
        else:
            frames, fps = self.camera.stop_recording()
            if not frames:
                return
            # The full-rate frames are only in memory until written; write them in the background.
            print(f"[Record] 停止手動錄影：{len(frames)} 幀，實測 {fps:.1f} FPS，背景寫檔中")
            writer = FramesToVideoWriterThread(
                frames, self.camera.video_path, self.camera.video_path_2, fps=round(fps))
            writer.error.connect(lambda message: QMessageBox.warning(self, "錄影儲存失敗", message))
            # Keep every writer until it has finished: a running QThread whose last reference
            # goes (a second recording stopped while the first is still being written) ends the
            # whole process.
            self.manual_writers = [w for w in self.manual_writers if not w.isFinished()] + [writer]
            writer.start()

    def startRecording(self):
        """Start recording the video."""
        # 到秒：同一分鐘再錄一段（前一段可能還在寫檔）不能寫進同一個資料夾與檔名
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 手動錄影不是投球資料，放在 Record 之外；實際幀率以影片本身為準
        output_dir = f'{MANUAL_RECORD_DIR.as_posix()}/{current_time}'
        os.makedirs(output_dir, exist_ok=True)
        thread = self.camera.video_thread
        if thread is not None:
            save_recording_context(output_dir, self.camera.pitch_hand, thread.serial_front, thread.serial_side)
        video_filename = os.path.join(output_dir, f'CF_{current_time}.mp4')
        video_filename_2 = os.path.join(output_dir, f'CS_{current_time}.mp4')
        self.ui.showSkeletonCheckBox.setChecked(False)
        self.camera.startRecording(video_filename, video_filename_2)

    def analyzeFrame(self):
        """Analyze and process each frame from the camera."""
        latest = self.camera.take_latest_frames()
        if latest is not None:
            # The parameter page draws these; this tab keeps them for 「拍照」. Each take is a
            # new array that the capture thread never writes again, so no copy is needed.
            self.last_frame_cf, self.last_frame_cs = latest[0], latest[1]
            if getattr(self, "tuning_page", None) is None:
                self.update_frame(self.last_frame_cf, self.last_frame_cs)
        if self.camera.manual_record_seconds() >= MANUAL_RECORD_MAX_S:
            self.ui.recordCheckBox.setChecked(False)  # stop and save before memory runs out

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
        ok_cf = cv2.imwrite(cf_path, self.last_frame_cf)
        ok_cs = cv2.imwrite(cs_path, self.last_frame_cs)

        if ok_cf and ok_cs:
            # QMessageBox.information(self, "照片已儲存", f"CF: {cf_path}\nCS: {cs_path}")
            pass
        else:
            QMessageBox.warning(self, "儲存失敗", "照片儲存失敗，請確認資料夾權限或磁碟空間。")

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
