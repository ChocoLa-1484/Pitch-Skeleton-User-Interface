
# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import os
from pathlib import Path

os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(os.environ["CONDA_PREFIX"], "Library", "plugins", "platforms")
import vispy
vispy.use('pyqt5')
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QColor, QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
import numpy as np
from Src.analysis.pitch_events import detect_pitch_events, knee_lift_peak, PitchEventDetector, EVENT_METHOD
from Src.UI_Control.widgets.keyframe_navigation import PageKeys, bind_keyframe_navigation
import sys
import cv2
from Src.UI_Control.forms.video_ui_2 import Ui_video_widget
# from video_ui_graph import Ui_video_widget
from Src.UI_Control.rendering.vis_image_3d import ImageDrawer
from Src.UI_Control.controllers.selector import PersonSelector, KptSelector
from Src.cameras.video_control import VideoLoader
from Src.pose.detect_skeleton import PoseEstimater
from Src.UI_Control.rendering.vis_graph_3d import GraphPlotter
from Src.analysis.analyze_3d import PoseAnalyzer
from Src.pose.model import Model
import pyqtgraph as pg
from Src.UI_Control.viewers.triangulate_3d_viewer import Triangulate3DViewer, VIEWS
import time
from Src.analysis.keyframe_export import SimpleKeyframeLogger
from Src.analysis.keyframe_labels import load_labels
from Src.calibration import calib_store
from Src.cameras.pitch_profiles import (calibration_path, load_profile_legacy,
    read_recording_context, recording_calibration, get_profile)
from Src.analysis.analysis_io import atomic_json, read_optional_json
from Src.analysis.camera_sync import SideOffset, joint_tracks, measured_offset, side_offset_of_pitch
from Src.analysis.pose_replay import pose_timeline, pose_input_signature, remap_pose_rows
from Src.analysis.saved_pitch import VALUE_RULES, camera_names, event_files, rapsodo_data, recorded_hand, results_3d
from Src.calibration.chessboard_cross.chessboard_metric import DEFAULT_CALIBRATION
from Src.analysis.metric_session import load_rig
from Src.UI_Control.viewers.metric_3d_viewer import MetricTriangulate3DViewer
from Src.UI_Control.widgets.analysis_layout import event_text
from Src.UI_Control.widgets.calibration_choice import AUTOMATIC, OWN, CalibrationChoice
from Src.UI_Control.widgets.phase_timeline import SliderColorOverlay, phase_segments
from Src.UI_Control.widgets.rapsodo_box import RapsodoPicture, SpinDirectionWidget, show_saved_rapsodo
from Src.UI_Control.widgets.video_layout import align_video_layout
from Src.UI_Control.rendering.release_points import release_point, draw_release_points
from Src.paths import DB_DIR

# The three keyframes in the order they must have: attribute, key in the saved result, key of a 2D label.
KEYFRAMES = (('foot_contact_frame', 'foot_contact', 'fc'), ('max_shoulder_angle_frame', 'max_shoulder_er', 'mer'),
             ('wrist_speed_frame', 'release', 'br'))


class PoseVideoTabControl(CalibrationChoice, QWidget):
    def __init__(self, model:Model, parent = None):
        super(PoseVideoTabControl, self).__init__(parent)
        self.ui = Ui_video_widget()
        self.ui.setupUi(self)
        self.model = model
        self.initVar()
        self.setupComponents()
        self.bindUI()
        self.setupCalibrationControls()

    def setupCalibrationControls(self):
        self.pitch_hand = 'right'
        self.calibration_combo = QComboBox()
        for label, method in [('PnP 雙機校正', 'pnp'), ('8Points 雙機尺度', '8point'), ('舊版比例（無公制校正）', 'legacy')]:
            self.calibration_combo.addItem(label, method)
        self.calibration_path = QLineEdit(str(DEFAULT_CALIBRATION / 'pnp' / 'stereo.json'))
        self.calibration_path.setMinimumWidth(0)
        self._context = None            # recording_context.json of the loaded pitch
        self._recording_hand = None     # the hand that threw it; None when no file says so
        self._manual_events = {}        # keyframes corrected in this tab: attribute -> frame
        self._label_frames = {}         # keyframes labelled in the 2D tab, on this tab's timeline
        self._sources = {}
        self._setup_calibration_choice()
        # 預設用學姊原本的方法：讀該球的 calibration.json（沒有才用內建 F）。stereo.json 只對
        # 校正當時的相機位置有效，所以只在比對過這一球的背景、或使用者自己指定時才套用。
        self.calibration_combo.setCurrentIndex(self.calibration_combo.findData('legacy'))
        self.calibration_path.setEnabled(False)
        browse = QPushButton('選擇校正檔')
        apply = QPushButton('套用設定')
        self.offset_spin = QSpinBox()
        self.offset_spin.setRange(-1000, 1000)
        self.offset_spin.setToolTip('側面原始幀 = 正面播放幀 − 偏移；變更後套用設定以重新分析。')
        self.offset_auto = QCheckBox('自動')
        self.offset_auto.setToolTip('由兩台相機拍到的同一個動作算出時間差；取消勾選可自己設定。')
        self.offset_note = QLabel()
        self.offset_note.setWordWrap(True)
        self.reference_spin = QSpinBox()
        self.reference_spin.setRange(0, 1000000)
        self.heel_combo = QComboBox()
        self.heel_combo.addItem('右腳跟（右投）', 25)
        self.heel_combo.addItem('左腳跟（左投）', 24)
        settings = QGroupBox('3D 分析設定')
        form = QFormLayout(settings)
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        form.addRow('可用校正', self.calibration_list)
        form.addRow('校正方式', self.calibration_combo)
        form.addRow('雙機校正檔', self.calibration_path)
        buttons = QHBoxLayout()
        buttons.addWidget(browse)
        buttons.addWidget(apply)
        form.addRow(buttons)
        form.addRow(self.environment_button)
        offset = QHBoxLayout()
        offset.addWidget(self.offset_spin, 1)
        offset.addWidget(self.offset_auto)
        form.addRow('側面幀偏移', offset)
        form.addRow(self.offset_note)
        form.addRow('位移參考幀', self.reference_spin)
        form.addRow('參考腳跟', self.heel_combo)
        self.calibration_status = QLabel('載入同一次投球的正面 CF 與側面 CS；有結果直接回放，無結果自動分析並儲存。')
        self.calibration_status.setWordWrap(True)
        self.calibration_combo.currentIndexChanged.connect(self._calibration_method_changed)
        browse.clicked.connect(self._browse_calibration)
        apply.clicked.connect(self.apply_calibration)
        self.offset_spin.valueChanged.connect(self._offset_entered)
        self.offset_auto.clicked.connect(self._offset_mode_changed)
        self.reference_spin.valueChanged.connect(self._invalidate_calibration)
        self.heel_combo.currentIndexChanged.connect(self._pitch_hand_changed)
        self.calibration_path.textEdited.connect(self._calibration_file_entered)
        events = QGroupBox('手動修正關鍵幀')
        event_layout = QVBoxLayout(events)
        hint = QLabel('移到正確畫面後，將目前幀設為：')
        hint.setWordWrap(True)
        event_layout.addWidget(hint)
        row = QHBoxLayout()
        self.event_buttons = []
        for title, attr in [('FC', 'foot_contact_frame'), ('MER', 'max_shoulder_angle_frame'), ('BR', 'wrist_speed_frame')]:
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, name=attr: self._set_manual_event(name))
            row.addWidget(button)
            self.event_buttons.append(button)
        event_layout.addLayout(row)
        align_video_layout(self.ui, settings, events, self.calibration_status, VIEWS)
        for name, button in self.ui.view_buttons.items():
            button.clicked.connect(lambda checked=False, view=name: self._show_view(view))
        self.ui.view_buttons['oblique'].setChecked(True)
        self._analysis_dirty = False
        self._calibration_ready = False
        self._measured_offset = None    # of the loaded pitch, also while another one is set by hand
        self._show_offset(SideOffset(0, 'usual'))
        self.offset_note.clear()        # no pitch yet
        self.frame_offset = 0
        self._analysis_running = False
        self._analysis_complete = False
        self._analysis_frames = set()
        self._analysis_timer = QTimer(self)
        self._analysis_timer.timeout.connect(self._analyze_next_frame)
        self._set_analysis_running(False)

    def _show_view(self, name):
        if self.viewer3d is not None:
            self.viewer3d.set_view(name)

    def _show_offset(self, offset):
        """How many frames this pitch's side video is off, and how that is known."""
        self._offset = offset
        if offset.source == 'measured':
            self._measured_offset = offset
        by_hand = offset.source == 'hand'
        self.offset_spin.blockSignals(True)
        self.offset_spin.setValue(offset.frames)
        self.offset_spin.blockSignals(False)
        self.offset_spin.setEnabled(by_hand)
        self.offset_auto.setChecked(not by_hand)
        self.offset_note.setText(offset.text(self.video_loader.video_fps))

    def _find_offset(self, by_hand=True):
        loader = self.video_loader
        self._show_offset(side_offset_of_pitch(loader.folder_path, loader.video_name, loader.video_name_2,
                                               loader.video_fps, self._context, by_hand))

    def _offset_entered(self, frames):
        self._show_offset(SideOffset(frames, 'hand'))
        self._invalidate_calibration()

    def _offset_mode_changed(self, automatic):
        before = self._offset
        if not automatic:
            self._show_offset(before._replace(source='hand', exact=None))
        elif self.video_loader.total_frames:
            if self._measured_offset is not None:
                self._show_offset(self._measured_offset)
            else:
                self._find_offset(by_hand=False)
            if self._offset.frames != before.frames:
                self._invalidate_calibration()

    def _offset_from_scan(self):
        """The offset measured on the skeletons just found, None when it is known or cannot be measured."""
        if self._offset.source in ('hand', 'measured'):
            return None
        tracks = [joint_tracks(estimator.person_df.to_dict('records'), shift)
                  for estimator, shift in ((self.pose_estimater, 0), (self.pose_estimater_2, self.frame_offset))]
        return measured_offset(*tracks, self.video_loader.video_fps, self._offset)

    def _calibration_method_changed(self):
        self._set_choice(OWN)
        self._forget_comparison()
        self._fill_calibration_path()
        self._invalidate_calibration()

    def _usual_calibration(self):
        """File of the chosen method: the recording's own, else its cameras' newest, else this hand's."""
        method, folder = self.calibration_combo.currentData(), self.video_loader.folder_path
        try:
            saved = recording_calibration(folder, method) if folder else None
        except ValueError:
            saved = None        # its copy in the pitch's folder was deleted
        listed = next((item['path'] for item in self._calibrations if item['own'] and item['method'] == method), None)
        return str(saved or listed or calibration_path(self.pitch_hand, method))

    def _fill_calibration_path(self):
        real_size = self.calibration_combo.currentData() != 'legacy'
        if real_size:
            self.calibration_path.setText(self._usual_calibration())
        self.calibration_path.setEnabled(real_size)

    def _calibration_file_entered(self):
        self._set_choice(OWN)
        self._forget_comparison()
        self._invalidate_calibration()

    def _pitch_hand_changed(self):
        hand = 'right' if self.heel_combo.currentData() == 25 else 'left'
        if self._switch_hand(hand) and self._recording_hand is not None:
            self._recording_hand = hand     # chosen for this pitch, whatever its files say

    def _switch_hand(self, hand):
        """Set the whole program to this hand; False while a recording blocks that."""
        handler = getattr(self, 'pitch_hand_handler', None)
        if handler is not None and not handler(hand):
            return False
        self.set_pitch_hand(hand)
        return True

    def set_pitch_hand(self, hand, force=False):
        self.heel_combo.blockSignals(True)
        self.heel_combo.setCurrentIndex(self.heel_combo.findData(25 if hand == 'right' else 24))
        self.heel_combo.blockSignals(False)
        if hand == self.pitch_hand and not force:
            return
        # The usual file can be another one for the other hand's cameras. One that was picked, or
        # found for this recording, stays: another tab may have changed the hand.
        usual = (self.calibration_list.currentData() == OWN and self.calibration_combo.currentData() != 'legacy'
                 and self.calibration_path.text() == self._usual_calibration())
        self.pitch_hand = hand
        for estimator in (self.pose_estimater, self.pose_estimater_2):
            estimator.setPitchHandId(10 if hand == 'right' else 9)
        if usual:
            self._fill_calibration_path()
        self._invalidate_calibration()

    def _browse_calibration(self):
        path, _ = QFileDialog.getOpenFileName(self, '選擇棋盤 stereo.json', self.calibration_path.text(), 'JSON (*.json)')
        if path:
            method = read_optional_json(path, {}).get('method')
            if method in ('pnp', '8point'):
                self._use_calibration(method, path)
            self.calibration_path.setText(path)
            self._calibration_file_entered()

    def _invalidate_calibration(self, *args):
        self._set_analysis_running(False)
        self._analysis_complete = False
        self.is_play = False
        self.ui.playBtn.setText('▶︎')
        if hasattr(self, '_play_timer'):
            self._play_timer.stop()
        self._calibration_ready = False
        self._environment = None
        self._analysis_dirty = False
        self.pose_estimater.reset()
        self.pose_estimater_2.reset()
        self.resetPhaseDetection()
        self.pose_analyzer.reset()
        self.pose_analyzer_2.reset()
        self.image_drawer.reset()
        self.image_drawer_2.reset()
        self.graph_plotter.reset()
        self.graph_plotter.plots = []
        for view in (self.ui.fcView, self.ui.merView, self.ui.brView):
            if view.scene() is not None:
                view.scene().clear()
        if self.overlay is not None:
            self.overlay.hide()
            self.overlay.deleteLater()
            self.overlay = None
        self.calibration_status.setText('設定已變更，請套用校正並從頭分析。')

    def _apply_selected_calibration(self, resume=False):
        if not self.video_loader.total_frames:
            self.calibration_status.setText('請先載入兩部影片。')
            return False
        # Another tab may have set the program to the other hand since this pitch was loaded.
        if self._recording_hand not in (None, self.pitch_hand) and not self._switch_hand(self._recording_hand):
            self.calibration_status.setText('請先停止錄影，再分析不同手別的影片。')
            return False
        self._invalidate_calibration()
        try:
            self._create_viewer()
            self.initGraph()
            self.loadProcessedData()
            self._load_corrections()
            self.calibration_status.setText(self._calibration_description)
            self.calibration_status.setToolTip(self._calibration_description)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self._calibration_ready = False
            self.calibration_status.setText('無法套用校正：' + str(exc))
            return False
        if resume:
            self._resume_loaded_video()
        return True

    def _create_viewer(self):
        loader = self.video_loader
        method = self.calibration_combo.currentData()
        if method == 'legacy':
            self.applyCalibration(loader.folder_path)
            # coordinate_frame：2026-10-20 前的快取是正面相機座標，沒有這個欄位 → 比對不符，自動重算
            self._legacy_calibration = {'K_F': self.K_F.tolist(), 'K_S': self.K_S.tolist(), 'F': self.F.tolist(),
                                        'coordinate_frame': 'side_camera'}
            # Stored F maps side to front: x_front.T @ F @ x_side = 0.
            # 3D 一律以側面相機為原點（學姊原本的座標系，預設視角與舊 3D 檔都依此設計）；
            # CF 在前時由 viewer 內部對調輸入，不改內參與 F 的對應。
            viewer = Triangulate3DViewer(self.K_S, self.K_F, self.F,
                                         swap_inputs=loader.video_name.upper().startswith('CF'))
            if np.isfinite(loader.video_fps) and loader.video_fps > 0:
                viewer.fps = float(loader.video_fps)
            description = '舊版估算：固定倍率，距離與速度不具校正精度。'
        else:
            rig = load_rig(self.calibration_path.text())
            context = read_recording_context(loader.folder_path)
            if context:
                for role, key in (('cf', 'front'), ('cs', 'side')):
                    serial = rig['intrinsics'][role].get('serial_number')
                    if serial and str(serial) != str(context.get(key)):
                        raise ValueError('所選校正檔與錄影當時的相機序號不符。')
            if rig['method'] != method:
                raise ValueError('所選方法與 stereo.json 的 method 不一致。')
            names = [Path(str(n)).name[:2].lower() for n in (loader.video_name, loader.video_name_2)]
            if set(names) != {'cf', 'cs'}:
                raise ValueError('影片檔名須分別以 CF、CS 開頭，以識別內外參方向。')
            fps_values = []
            for camera, path, frames in zip(names, (loader.video_path, loader.video_path_2),
                                            (loader.video_frames, loader.video_frames_2)):
                if list(frames[0].shape[1::-1]) != rig['intrinsics'][camera]['image_size']:
                    actual = '×'.join(map(str, frames[0].shape[1::-1]))
                    expected = '×'.join(map(str, rig['intrinsics'][camera]['image_size']))
                    raise ValueError(f'{camera.upper()} 影片尺寸與內參不符：影片 {actual}，校正 {expected}。請在「校正設定」選擇相符的校正檔。')
                cap = cv2.VideoCapture(str(path))
                try:
                    fps_values.append(cap.get(cv2.CAP_PROP_FPS))
                finally:
                    cap.release()
            if not np.isfinite(fps_values).all() or min(fps_values) <= 0 or abs(fps_values[0] - fps_values[1]) > .01:
                raise ValueError('兩影片必須有相同且有效的 FPS；請先完成同步。')
            viewer = MetricTriangulate3DViewer(self.calibration_path.text(), names[0], fps_values[0],
                                              self.reference_spin.value(), self.heel_combo.currentData())
            viewer.analysis_context = {'frame_offset': self.offset_spin.value(), 'sources': self._sources,
                                       'video_name': loader.video_name, 'video_name_2': loader.video_name_2,
                                       'frame_number_space': 'playback_timeline',
                                       'second_source_frame': 'frame_number - frame_offset'}
            description = f'{method}｜{fps_values[0]:g} fps｜後腳 3D 位移；無效關節不計值。'
            if rig.get('warnings'):
                description += ' ' + '；'.join(map(str, rig['warnings']))
        # Share exactly the same reconstruction between the plot, labels and renderer.
        old_viewers = {v for v in (self.viewer3d, self.pose_analyzer.viewer3D, self.pose_analyzer_2.viewer3D) if v is not None}
        layout = self.ui.vispy_widget.layout()
        while layout.count():
            widget = layout.takeAt(0).widget()
            if widget is not None:
                widget.setParent(None)
        for old in old_viewers:
            old.timer.stop()
            old.canvas.close()
        viewer.wrist = self.pose_estimater.pitch_hand_id
        viewer.view_name = next((name for name, button in self.ui.view_buttons.items() if button.isChecked()), 'oblique')
        self.viewer3d = viewer
        self.pose_analyzer.viewer3D = viewer
        self.pose_analyzer_2.viewer3D = viewer
        self.frame_offset = self.offset_spin.value()
        loader.frame_offset = self.frame_offset
        self._active_method = method
        self._output_name = f'{loader.video_name}_{method}'
        viewer.setJsonPaths(loader.folder_path, self._output_name)
        layout.addWidget(viewer.get_canvas().native)
        self._calibration_description = description
        metric = method != 'legacy'
        self.ui.FC_label_2.setText('肩髖分離角度:\n' + ('同一後腳3D位移:' if metric else '跨步距離:'))
        self.ui.BR_label_2.setText(('左' if self.pitch_hand == 'left' else '右') + '手腕速度:\n'
                                   + ('初始腳跟至手腕3D距離:' if metric else '出手點距離:'))
        self.ui.MER_label_2.setText(('手臂平面／軀幹角:' if metric else '肩外旋角度:') + '\n')
        if metric and not any(self._valid_stereo_frame(self.reference_spin.value() + step)
                              for step in range(int(round(.1 * viewer.fps)) + 1)):
            self._calibration_description += ' 初始幀超出雙目同步範圍，後腳位移將無法計算；請調整初始幀。'
        self._calibration_ready = True
        self._analysis_dirty = False
        self.ui.startCodeBtn.setEnabled(True)

    def _set_manual_event(self, attr):
        if self._analysis_running or not self._calibration_ready or not self.video_loader.total_frames:
            return
        frame = self.ui.frameSlider.value()
        events = {name: getattr(self, name) for name, _, _ in KEYFRAMES}
        events[attr] = frame
        values = [value for value in events.values() if value is not None]
        if any(a >= b for a, b in zip(values, values[1:])):
            self._show_status('關鍵幀順序須為 FC < MER < BR，請先調整相鄰的標記。')
            return
        setattr(self, attr, frame)
        self._manual_events[attr] = frame
        # It replaces the 2D tab's label as that is now, not as it was when this pitch was opened.
        label = self._labelled_frames().get(attr)
        self._label_frames = {name: at for name, at in {**self._label_frames, attr: label}.items() if at is not None}
        self._lift_before_contact()
        if attr == 'max_shoulder_angle_frame':
            self.mer_locked = True
        elif attr == 'wrist_speed_frame':
            self.release_locked = True
        self._analysis_dirty = True
        self._render_keyframe_results()
        self._update_phase_visualization()
        if self._analysis_complete:
            self._complete_video_analysis()

    def _valid_stereo_frame(self, frame):
        loader = self.video_loader
        return (0 <= frame < len(loader.video_frames)
                and 0 <= frame - self.frame_offset < len(loader.video_frames_2))

    def _side_estimator(self):
        return self.pose_estimater if self.video_loader.video_name.upper().startswith('CS') else self.pose_estimater_2

    def _lift_before_contact(self):
        """A foot contact set by hand can be earlier than the knee lift that was found."""
        side, contact = self._side_estimator(), self.foot_contact_frame
        if contact is not None and (self.preparation_frame is None or self.preparation_frame >= contact):
            self.preparation_frame = knee_lift_peak(
                side.person_df, self.video_loader.video_fps, 'right' if self.heel_combo.currentData() == 25 else 'left',
                before_frame=contact, person_id=side.person_id)

    def _calibrated_phase_detection(self, frame):
        side = self._side_estimator()
        if not hasattr(self, '_pitch_event_cache'):
            self._pitch_event_cache = PitchEventDetector()
        result = detect_pitch_events(side.person_df, self.video_loader.video_fps,
            'right' if self.heel_combo.currentData() == 25 else 'left',
            through_frame=frame, person_id=side.person_id,
            cache=self._pitch_event_cache, revision=side.pose_revision)
        previous = (self.foot_contact_frame, self.max_shoulder_angle_frame, self.wrist_speed_frame)
        self.preparation_frame, self.foot_contact_frame = result.preparation, result.fc
        self.max_shoulder_angle_frame, self.wrist_speed_frame = result.mer, result.br
        self.mer_locked, self.release_locked = result.mer_confirmed, result.br_confirmed
        self._put_back_corrections()
        self._analysis_dirty = True
        if previous != (self.foot_contact_frame, self.max_shoulder_angle_frame, self.wrist_speed_frame):
            self._render_keyframe_results()

    def _saved_results(self):
        """This pitch's saved 3D results, one per calibration method, newest first."""
        return [data for _, _, data in results_3d(self.video_loader.folder_path, self.video_loader.video_name)]

    def _load_corrections(self):
        """Keyframes somebody set by hand stay, whatever else has to be analysed again.

        A label made or moved in the 2D tab after a correction here replaces that correction.
        """
        labels = self._label_frames = self._labelled_frames()
        newest = next(iter(self._saved_results()), None)
        corrected, known = self._corrected_frames(newest) if newest else ({}, {})
        order = [attr for attr, _, _ in KEYFRAMES]
        self._manual_events = {
            attr: frame for attr, frame in corrected.items()
            if (attr not in labels or labels[attr] == known.get(attr))
            and all((frame < label) if order.index(attr) < order.index(name) else (frame > label)
                    for name, label in labels.items() if name != attr)}

    def _labelled_frames(self):
        """Keyframes labelled by hand in the 2D tab; they count the side video's own frames."""
        loader = self.video_loader
        index = 0 if str(loader.video_name).upper().startswith('CS') else 1
        try:
            labels = load_labels(loader.folder_path, (loader.video_name, loader.video_name_2)[index]) or {}
        except (ValueError, OSError):
            return {}
        shift = self.frame_offset if index else 0
        return {attr: labels[key] + shift for attr, _, key in KEYFRAMES
                if labels.get(key) is not None and 0 <= labels[key] + shift < loader.total_frames}

    def _corrected_frames(self, data):
        """(keyframes corrected in this tab before, 2D labels known at that time), on today's timeline."""
        meta, total = data['Analysis'], self.video_loader.total_frames
        try:
            sizes = [{name: source['size'] for name, source in sources.items()}
                     for sources in (meta['sources'], self._sources)]
            if sizes[0] != sizes[1] or meta['total_frames'] != total:
                return {}, {}       # other videos under the same name
            shift = self.frame_offset - int(meta['frame_offset'])
            frames = {attr: data[field]['frame_number'] + shift for attr, field, _ in KEYFRAMES if attr in meta['manual_events']}
            labels = {attr: frame + shift for attr, frame in meta.get('label_frames', {}).items()}
        except (KeyError, TypeError, AttributeError, ValueError):
            return {}, {}
        return {attr: frame for attr, frame in frames.items() if 0 <= frame < total}, labels

    def _put_back_corrections(self):
        """Keyframes set by hand win; a found one on the wrong side of them is dropped."""
        fixed = {**self._label_frames, **self._manual_events}
        order = [attr for attr, _, _ in KEYFRAMES]
        for attr in order:
            found = getattr(self, attr)
            if attr in fixed:
                setattr(self, attr, fixed[attr])
            elif found is not None and any((found >= frame) if order.index(attr) < order.index(name) else (found <= frame)
                                           for name, frame in fixed.items()):
                setattr(self, attr, None)
        self.mer_locked = self.mer_locked or 'max_shoulder_angle_frame' in fixed
        self.release_locked = self.release_locked or 'wrist_speed_frame' in fixed
        if 'foot_contact_frame' in fixed:
            self._lift_before_contact()

    def _restore_keyframe_results(self):
        """Show the saved result if today's analysis of these videos would give the same.

        Otherwise (other calibration, hand, offset, skeletons or labels, older rules) return
        False: the videos are analysed again, from the saved skeletons where there are any
        and with the keyframes somebody set by hand.
        """
        folder = Path(self.video_loader.folder_path)
        if not getattr(self, '_pose_cache_ready', False):
            return False
        metric = getattr(self.viewer3d, 'metric', False)
        try:
            data = read_optional_json(folder / f'{self._output_name}_keyframes.json', {})
            meta = data.get('Analysis', {})
            expected = {'frame_offset': self.frame_offset, 'video_name': self.video_loader.video_name,
                        'video_name_2': self.video_loader.video_name_2, 'method': self._active_method,
                        'sources': self._sources, 'pose_inputs': self._pose_inputs,
                        'pitch_hand': self.pitch_hand, 'event_detection': EVENT_METHOD, 'value_rules': VALUE_RULES}
            if metric:
                provenance = self.viewer3d.provenance()
                expected.update({k: provenance[k] for k in ('calibration_sha256', 'reference_frame', 'heel_halpe_index', 'fps')})
            else:
                expected['legacy_calibration'] = self._legacy_calibration
            analysis = read_optional_json(folder / f'{self._output_name}_analysis.json', {})
            if any(saved.get(k) != v for saved in (meta, analysis.get('Analysis', {})) for k, v in expected.items()):
                return False
            if meta.get('total_frames') != self.video_loader.total_frames or not meta.get('scan_complete'):
                return False
            events = {attr: (data.get(field) or {}).get('frame_number') for attr, field, _ in KEYFRAMES}
            known = [frame for frame in events.values() if frame is not None]
            if (any(type(frame) is not int or not 0 <= frame < self.video_loader.total_frames for frame in known)
                    or any(a >= b for a, b in zip(known, known[1:]))):
                return False
            if (meta.get('label_frames', {}) != self._label_frames or set(meta.get('manual_events', [])) != set(self._manual_events)
                    or any(events[attr] != frame for attr, frame in self._manual_events.items())):
                return False
            coordinates = read_optional_json(folder / f'{self._output_name}_3D.json', [])
            if metric:
                if not isinstance(coordinates, dict) or coordinates.get('calibration_sha256') != meta['calibration_sha256']:
                    return False
                rows = coordinates.get('frames', [])
                self.viewer3d.quality = {int(r['frame_number']): r['quality'] for r in rows}
            else:
                rows = coordinates
            self.viewer3d.all_3d_frames = {int(r['frame_number']): np.asarray(r['keypoints'], float) for r in rows}
            self.pose_analyzer.restore(analysis.get('frames', []))
            self.preparation_frame = (data.get('knee_up') or {}).get('frame_number')
            for attr, frame in events.items():
                setattr(self, attr, frame)
            self._fit_3d_view()
            self.mer_locked, self.release_locked = meta.get('mer_confirmed', False), meta.get('br_confirmed', False)
            self._phase_last_frame = max(meta.get('analyzed_frames', []), default=-1)
            self._analysis_frames = set(meta.get('scanned_frames', meta.get('analyzed_frames', [])))
            self._analysis_complete = True
            self._analysis_dirty = False
            self._render_keyframe_results()
            self._update_phase_visualization()
            self.calibration_status.setText('已載入分析結果，可直接回放；需要更新時按「重新分析」。')
            return True
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            print(f'[3D] 舊分析無法恢復，重新分析：{exc}')
            return False

    def _render_keyframe_results(self):
        for frame, kind, view, button, label in (
            (self.foot_contact_frame, 'foot_contact', self.ui.fcView, self.ui.footContact_ptn, self.ui.footContact_label),
            (self.max_shoulder_angle_frame, 'max_shoulder_er', self.ui.merView, self.ui.maxER_ptn, self.ui.maxER_label),
            (self.wrist_speed_frame, 'release', self.ui.brView, self.ui.release_ptn, self.ui.release_label)):
            button.setEnabled(False)
            label.setText(event_text(None))
            if frame is not None and 0 <= frame < (self.video_loader.total_frames or 0):
                self._display_keyframe_with_text(frame, view, kind)
                self._update_keyframe_label(frame, kind)
                button.setEnabled(True)
                confirmed = kind == 'foot_contact' or (self.mer_locked if kind == 'max_shoulder_er' else self.release_locked)
                label.setText(event_text(frame, '' if confirmed else '候選'))

    def _complete_video_analysis(self, manual=False):
        if not self._calibration_ready or not self._analysis_dirty:
            return False
        self._render_keyframe_results()
        loader = self.video_loader
        metadata = {'method': self._active_method, 'frame_number_space': 'playback_timeline',
                    'sources': self._sources,
                    'video_name': loader.video_name, 'video_name_2': loader.video_name_2,
                    'frame_offset': self.frame_offset, 'second_source_frame': 'frame_number - frame_offset',
                    'offset_source': self._offset.source, 'offset_exact': self._offset.exact,
                    'fps': getattr(self.viewer3d, 'fps', loader.video_fps),
                    'analyzed_frames': sorted(self.pose_analyzer.processed_frames),
                    'total_frames': loader.total_frames, 'manual_events': sorted(self._manual_events),
                    'label_frames': self._label_frames,
                    'scan_complete': self._analysis_complete, 'scanned_frames': sorted(self._analysis_frames),
                    'mer_confirmed': self.mer_locked, 'br_confirmed': self.release_locked,
                    'pitch_hand': self.pitch_hand, 'value_rules': VALUE_RULES}
        metadata['event_detection'] = EVENT_METHOD
        metadata['pose_inputs'] = self._pose_inputs
        if getattr(self.viewer3d, 'metric', False):
            metadata.update(self.viewer3d.provenance())
        else:
            metadata['legacy_calibration'] = self._legacy_calibration
        fc = {'frame': self.foot_contact_frame, 'shoulder_hip_angle': self.image_drawer.keyframe_shoulder_hip_angle,
              'stride_distance': self.image_drawer.keyframe_stride_distance}
        mer = {'frame': self.max_shoulder_angle_frame, 'shoulder_angle': self.image_drawer.keyframe_shoulder_angle}
        br = {'frame': self.wrist_speed_frame, 'wrist_speed': self.image_drawer.keyframe_wrist_speed,
              'extension_distance': self.image_drawer.keyframe_extension_distance}
        try:
            self.viewer3d.save_to_json()
            if not getattr(self.viewer3d, 'metric', False) and not self.viewer3d.all_3d_frames:
                atomic_json(Path(loader.folder_path) / f'{self._output_name}_3D.json', [])
            # Separate output avoids overwriting 2D poses with a different synchronization.
            for estimator, camera_name in ((self.pose_estimater, loader.video_name), (self.pose_estimater_2, loader.video_name_2)):
                atomic_json(Path(loader.folder_path) / f'{camera_name}_{self._active_method}_poses.json',
                            {'Analysis': metadata, 'records': estimator.person_df.to_dict('records')})
            atomic_json(Path(loader.folder_path) / f'{self._output_name}_analysis.json',
                        {'Analysis': metadata, 'frames': self.pose_analyzer.analyze_info})
            result = SimpleKeyframeLogger(loader.folder_path).save_keyframe_data(
                fps=metadata['fps'], video_name=self._output_name, kneeUp_frame=self.preparation_frame,
                fc_data=fc, mer_data=mer, br_data=br, analysis=metadata)
            if result is None:
                raise OSError('無法寫入關鍵幀 JSON')
        except (OSError, ValueError, TypeError) as exc:
            self._show_status(f'JSON 儲存失敗，請排除原因後按「重新分析」重試：{exc}')
            return False
        self._analysis_dirty = False
        quality = ''
        if getattr(self.viewer3d, 'metric', False):
            accepted = sum(int(np.count_nonzero(q['valid'])) for q in self.viewer3d.quality.values())
            total = len(self.viewer3d.quality) * 26
            quality = f'通過重建品質的關節 {accepted}/{total}；'
        hand = '左投' if self.pitch_hand == 'left' else '右投'
        self._show_status(f'分析完成（{hand}），JSON 已自動儲存；{quality}可回放或手動修正關鍵幀。')
        self.calibration_status.setToolTip(str(Path(loader.folder_path) / f'{self._output_name}_keyframes.json'))
        return True
        
    def initVar(self):
        self.is_play = False
        self.is_video = False
        self.view_scene = QGraphicsScene()
        self.curve_scene = QGraphicsScene()

        self.view_scene.clear()
        self.curve_scene.clear()
        self.correct_kpt_idx = 0
        self.is_processed = False
        self.overlay = None  # 初始化 SliderColorOverlay

        # self.table = self.ui.tableWidget
        self.json_path = None
        self.json_path2 = None
        self.viewer3d = None
        self.preparation_frame = None
        self.min_left_knee_y = np.inf
        self.prev_left_knee_y = None
        self.preparation_tracking_started = False
        self.candidate_preparation_frame = None
        self.preparation_descend_count = 0
        self.foot_contact_frame = None
        self.max_shoulder_angle_frame = None
        self.wrist_speed_frame = None
        self.max_shoulder_angle_value = -np.inf
        self.max_wrist_speed_after_er = -np.inf
        self.speed_angle_names = ["ankle_speed", "left_knee_3d", "shoulder_hiple_angle", "shoulder_angle", "wrist_speed", "ankle_x_diff"]
        self.title_names = ["腳踝速度", "膝蓋角度", "肩峰連線與髖關節連線角度", "肩膀外旋角度", "手腕速度", "腳踝X方向差值"]
        self.frame_offset = -2  # 幀偏移：正值表示 video_path_2 延遲，負值表示 video_path 延遲

        # self.K_F = np.array([
        #     [11229.920949545698, 0.0, 937.199020465423],
        #     [0.0, 11240.535783693984, 586.8641683267341],
        #     [0.0, 0.0, 1.0]
        # ])
        # self.K_F = np.array([
        #     [7131.197489913678, 0.0, 1190.6066203243458],
        #     [0.0, 7107.943256043428, 665.2288622157741],
        #     [0.0, 0.0, 1.0]
        # ])
        # self.K_S = np.array([
        #     [1063.0766604691114, 0.0, 962.1115766023166],
        #     [0.0, 1061.6146093201994, 570.8085693424371],
        #     [0.0, 0.0, 1.0]
        # ])

        self.K_F = np.array([
            [7.92787455e+03, 0.0, 8.69870446e+02],
            [0.0, 8.03959073e+03, 7.16810004e+02],
            [0.0, 0.0, 1.0]
        ])

        self.K_S = np.array([
            [1.40583815e+03, 0.0, 9.64222231e+02],
            [0.0, 1.40662233e+03, 5.75695704e+02],
            [0.0, 0.0, 1.0]
        ])

        # self.F = np.array([
        #     [-1.29643278e-07,  2.61221033e-06, -1.03359762e-03],
        #     [4.98361315e-07,  1.40330685e-06, -3.43221269e-03],
        #     [-1.95226676e-04,  -1.72748402e-05,  1.00000000e+00]
        # ])  3
        # self.F = np.array([
        #     [1.20973516e-07, -5.15926324e-06,  2.69228899e-03],
        #     [-2.18398570e-06, -7.16241028e-07,  8.11364487e-03],
        #     [5.00374629e-04, -4.56687478e-03,  1.00000000e+00]
        # ])  1
        # self.F = np.array([
        #     [-1.23527137e-06,  3.74634658e-05, -1.36469340e-02],
        #     [1.59530549e-05,  9.03916270e-07, -6.06394789e-02],
        #     [-4.66549815e-03,  3.39782280e-02,  1.00000000e+00]
        # ])  2
        # self.F = np.array([
        #     [-6.14357015e-08,  2.22505318e-06, -8.55658761e-04],
        #     [7.93662298e-07,  8.14124289e-08, -4.02123194e-03],
        #     [-2.90068577e-04,  8.68353278e-04,  1.00000000e+00]])
        # self.F = np.array([
        #     [-3.04878957e-10,  1.94256712e-06, -6.54124262e-04],
        #     [-2.65714088e-07,  9.78457141e-07, -3.39866658e-03],
        #     [1.14349770e-04,  9.60193018e-04,  1.00000000e+00]
        # ]) #0327?
        self.F = np.array([
            [-1.00177788e-07,  2.16557273e-06, -7.90363312e-04],
            [ 1.58917237e-07,  2.44307598e-07, -3.48771760e-03],
            [-9.75476979e-05,  7.35402506e-04,  1.00000000e+00]
        ]) #0505
        # 上面寫死的是舊設備的參數：錄影資料夾沒有校正快照（calibration.json）時才使用
        self.default_calibration = (self.K_F, self.K_S, self.F)
        
        pg.setConfigOptions(foreground=QColor(113,148,116), antialias = True)
        pg.setConfigOption('background', 'w')
        pg.setConfigOption('foreground', 'k')

        self.br_points = []
        self.show_br_points = False  # 是否顯示釋放點
        self.mer_locked = False
        self.release_locked = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self._refit_replay_views)

    def _refit_replay_views(self):
        for view in (self.ui.FrameView, self.ui.FrameView_2, self.ui.fcView, self.ui.merView, self.ui.brView):
            self._fit_view_no_crop(view)

    def _fit_view_no_crop(self, view_widget: QGraphicsView):
        """不裁切模式下，將影像盡量放大並靠左上顯示。"""
        if view_widget is None or view_widget.scene() is None:
            return
        if len(view_widget.scene().items()) == 0:
            return
        view_widget.setAlignment(Qt.AlignCenter)
        view_widget.resetTransform()
        view_widget.fitInView(view_widget.scene().sceneRect(), Qt.KeepAspectRatio)

    def initFrameSlider(self):
        """初始化影片滑桿和相關的標籤。"""
        total_frames = self.video_loader.total_frames
        self.ui.frameSlider.blockSignals(True)
        self.ui.frameSlider.setMinimum(0)
        self.ui.frameSlider.setMaximum(total_frames - 1)
        self.ui.frameSlider.setValue(0)
        self.ui.frameSlider.blockSignals(False)
        self.ui.frameNumLabel.setText(f'0/{total_frames - 1}')

    def initGraph(self):
        """初始化圖表和模型設定。"""
        total_frames = self.video_loader.total_frames
        self.graph_plotter._init_graph(total_frames) 
        # 启用肩峰連線與髖關節連線角度曲线显示 (state=2 表示启用，state=0 表示禁用)
        self.toggleShowGraph("ankle_speed", 0)
        self.toggleShowGraph("left_knee_3d", 0)
        self.toggleShowGraph("shoulder_hiple_angle", 2)
        self.toggleShowGraph("shoulder_angle", 0)
        self.toggleShowGraph("wrist_speed", 0)
        self.toggleShowGraph("ankle_x_diff", 0)
        # 显示图表
        if hasattr(self.ui, 'graph_widget'):
            self.showGraph(self.ui.graph_widget)
        # 第一次绘制更新图表
        self.graph_plotter.updateGraph(0)

    def resetPhaseDetection(self):
        self._pitch_event_cache = PitchEventDetector()
        self._analysis_preview_at = 0.0
        self._phase_last_frame = -1
        self._analysis_dirty = False
        self.ui.footContact_ptn.setDisabled(True)
        self.ui.maxER_ptn.setDisabled(True)
        self.ui.release_ptn.setDisabled(True)
        self.preparation_frame = None
        self.min_left_knee_y = np.inf
        self.prev_left_knee_y = None
        self.preparation_tracking_started = False
        self.candidate_preparation_frame = None
        self.preparation_descend_count = 0
        self.foot_contact_frame = None
        self.max_shoulder_angle_frame = None
        self.wrist_speed_frame = None
        self.max_shoulder_angle_value = -np.inf
        self.max_wrist_speed_after_er = -np.inf
        self.ui.footContact_label.setText("")
        self.ui.maxER_label.setText("")
        self.ui.release_label.setText("")
        self.prev_left_knee_y = None
        if hasattr(self.ui, 'FC_label'):
            self.ui.FC_label.setText(" ")
        if hasattr(self.ui, 'MER_label_3'):
            self.ui.MER_label_3.setText(" ")
        if hasattr(self.ui, 'BR_label_3'):
            self.ui.BR_label_3.setText(" ")
        self.mer_locked = False
        self.release_locked = False
        # self._last_phase_segments = None
        if hasattr(self, '_graph_updated_once'):
            delattr(self, '_graph_updated_once')


    # def reset3DInfo(self):
    #     self.ui.ankle_label.setText("(m/s)")
    #     self.ui.knee_label.setText("°")
    #     self.ui.shouhip_label.setText("°")
    #     self.ui.shoulder_label.setText("°")
    #     self.ui.wrist_label.setText("(m/s)")
    #     self.ui.ankleGraphCheckbox.setChecked(False)
    #     self.ui.kneeGraphCheckbox.setChecked(False)
    #     self.ui.shouhipGraphCheckbox.setChecked(False)
    #     self.ui.shoulderGraphCheckbox.setChecked(False)
    #     self.ui.wristGraphCheckbox.setChecked(False)

    def bindUI(self):
        self.ui.footContact_ptn.setDisabled(True)
        self.ui.maxER_ptn.setDisabled(True)
        self.ui.release_ptn.setDisabled(True)

        bind_keyframe_navigation(self)
        self._keys = PageKeys(self, {
            Qt.Key_Space: self.ui.playBtn.click,
            Qt.Key_A: lambda: self.ui.frameSlider.setValue(self.ui.frameSlider.value() - 1),
            Qt.Key_D: lambda: self.ui.frameSlider.setValue(self.ui.frameSlider.value() + 1),
        })
        self.checkBox(False)

        self.ui.loadOriginalVideoBtn.clicked.connect(lambda: self.loadVideo())
        
        self.ui.playBtn.clicked.connect(self.playBtnClicked)
        self.ui.backKeyBtn.clicked.connect(
            lambda: self.ui.frameSlider.setValue(self.ui.frameSlider.value() - 1)
        )
        self.ui.forwardKeyBtn.clicked.connect(
            lambda: self.ui.frameSlider.setValue(self.ui.frameSlider.value() + 1)
        )
        self.ui.slowMotionInput.currentTextChanged.connect(self._on_play_speed_changed)
        self.ui.frameSlider.valueChanged.connect(self.analyzeFrame)
        # self.kpt_table = KeypointTable(self.ui.KptTable,self.pose_estimater)
        # self.ui.KptTable.cellActivated.connect(self.kpt_table.onCellClicked)
        self.ui.FrameView.mousePressEvent = self.mousePressEvent
        # self.ui.IdCorrectBtn.clicked.connect(self.correctId)
        self.ui.startCodeBtn.clicked.connect(self.analyse_again)
        self.ui.selectCheckBox.stateChanged.connect(self.toggleSelect)
        self.ui.showSkeletonCheckBox.stateChanged.connect(self.toggleShowSkeleton)
        self.ui.selectKptCheckBox.stateChanged.connect(self.toggleKptSelect)
        self.ui.showBboxCheckBox.stateChanged.connect(self.toggleShowBbox)
        
        # 釋放點相關按鈕和複選框
        if hasattr(self.ui, 'showBR_checkBox'):
            self.ui.showBR_checkBox.stateChanged.connect(self.toggleShowBRPoints)
        # self.ui.showAngleCheckBox.stateChanged.connect(self.toggleShowAngleInfo)
        # self.ui.ankleGraphCheckbox.stateChanged.connect(lambda state: self.toggleShowGraph("ankle_speed", state))
        # self.ui.kneeGraphCheckbox.stateChanged.connect(lambda state: self.toggleShowGraph("left_knee_3d", state))
        # self.ui.shouhipGraphCheckbox.stateChanged.connect(lambda state: self.toggleShowGraph("shoulder_hiple_angle", state))
        # self.ui.shoulderGraphCheckbox.stateChanged.connect(lambda state: self.toggleShowGraph("shoulder_angle", state))
        # self.ui.wristGraphCheckbox.stateChanged.connect(lambda state: self.toggleShowGraph("wrist_speed", state))

        # self.ui.zoomInButton.toggled.connect(self.toggleZoomIn)

        if self.ui.vispy_widget.layout() is None:
            self.ui.vispy_widget.setLayout(QVBoxLayout())

    def playBtnClicked(self):
        if not self.video_loader.video_name or self._analysis_running:
            QMessageBox.warning(self, "無法播放影片", "請讀取影片!")
            return
        if self.video_loader.is_loading:
            QMessageBox.warning(self, "影片讀取中", "請稍等!")
            return
        self.is_play = not self.is_play
        self.ui.playBtn.setText("||" if self.is_play else "▶︎")
        if self.is_play:
            frame = self.ui.frameSlider.value()
            self.playFrame(0 if frame >= self.ui.frameSlider.maximum() else frame)
        else:
            # Stop the timer if playing is paused
            if hasattr(self, '_play_timer') and self._play_timer.isActive():
                self._play_timer.stop()

    def mousePressEvent(self, event):
        view_rect = self.ui.FrameView.rect()
        pos = event.pos()

        if not view_rect.contains(pos):
            return
        if self.video_loader.video_name is not None:
            self.updateFrame(frame_num=self.ui.frameSlider.value())

    def setupComponents(self): 
        self.person_selector = PersonSelector()
        self.person_selector_2 = PersonSelector()
        self.kpt_selector = KptSelector()
        self.pose_estimater = PoseEstimater(self.model)
        self.pose_estimater_2 = PoseEstimater(self.model)
        self.pose_analyzer = PoseAnalyzer(self.pose_estimater, self.K_S, self.K_F, self.F)
        self.pose_analyzer_2 = PoseAnalyzer(self.pose_estimater_2, self.K_S, self.K_F, self.F)
        self.graph_plotter = GraphPlotter(self.pose_analyzer, speed_name=self.speed_angle_names, title_names=self.title_names)
        self.image_drawer = ImageDrawer(self.pose_estimater, self.pose_analyzer)
        self.image_drawer_2 = ImageDrawer(self.pose_estimater_2, self.pose_analyzer_2)
        self.video_loader = VideoLoader(self.image_drawer, self.image_drawer_2)
        self.rapsodo_picture = RapsodoPicture(self.ui.RoiLabel)
        self.spin_direction_widget = SpinDirectionWidget(show_title=False)
        spin_layout = QVBoxLayout(self.ui.spinDirectionWidget_2)
        spin_layout.setContentsMargins(0, 0, 0, 0)
        spin_layout.addWidget(self.spin_direction_widget)

    def reset(self):
        self._set_analysis_running(False)
        self._analysis_complete = False
        self._analysis_frames = set()
        # Stop any ongoing playback
        if hasattr(self, '_play_timer') and self._play_timer.isActive():
            self._play_timer.stop()
        self.is_play = False
        
        self.resetPhaseDetection()
        # self.reset3DInfo()
        if self.viewer3d is not None:
            self.viewer3d.reset()
        self.person_selector.reset()
        self.person_selector_2.reset()
        self.kpt_selector.reset()
        self.pose_estimater.reset()
        self.pose_analyzer.reset()
        self.graph_plotter.reset()
        self.image_drawer.reset()
        self.pose_estimater_2.reset()
        self.pose_analyzer_2.reset()
        self.image_drawer_2.reset()
        self.view_scene.clear()
        self.curve_scene.clear()
        # 清除舊的 SliderColorOverlay
        if self.overlay is not None:
            self.overlay.setParent(None)
            self.overlay = None

        # 清空關鍵幀視圖
        if hasattr(self.ui, 'fcView') and self.ui.fcView.scene() is not None:
            self.ui.fcView.scene().clear()
        if hasattr(self.ui, 'merView') and self.ui.merView.scene() is not None:
            self.ui.merView.scene().clear()
        if hasattr(self.ui, 'brView') and self.ui.brView.scene() is not None:
            self.ui.brView.scene().clear()
   
    def loadVideo(self, is_processed:bool = False, video_path:str = None, video_path_2:str = None):
        if self.video_loader.is_loading:
            return
        # Resolve both paths before resetting the current replay (cancel is safe).
        if video_path is None:
            video_path, _ = QFileDialog.getOpenFileName(
                self, '載入同一次投球的 CF 正面或 CS 側面影片', str(DB_DIR / 'Record'),
                '影片 (*.mp4 *.avi *.mov *.mkv)')
        if not video_path:
            return
        first = Path(video_path)
        if video_path_2 is None:
            other_prefix = 'CS' if first.name.upper().startswith('CF') else 'CF'
            sibling = first.with_name(other_prefix + first.name[2:])
            if sibling.is_file() and first.name[:2].upper() in ('CF', 'CS'):
                video_path_2 = str(sibling)
            else:
                video_path_2, _ = QFileDialog.getOpenFileName(
                    self, '選擇同一次投球的另一視角（必須一個 CF 正面、一個 CS 側面）',
                    str(first.parent), '影片 (*.mp4 *.avi *.mov *.mkv)')
        if not video_path_2:
            return
        second = Path(video_path_2)
        by_camera = {path.name[:2].upper(): path for path in (first, second)}
        if (set(by_camera) != {'CF', 'CS'} or not first.is_file() or not second.is_file()
                or first.parent.resolve() != second.parent.resolve()
                or first.stem[2:] != second.stem[2:]):
            QMessageBox.warning(self, '影片配對不符', '請選擇同一資料夾、同一次投球的 CF 正面與 CS 側面原始影片。')
            return
        self._forget_comparison()
        self.reset()
        self.is_processed = False  # Auto-detected from the saved analysis after loading.
        self._calibration_ready = False
        self.ui.loadOriginalVideoBtn.setEnabled(False)
        self.ui.startCodeBtn.setEnabled(False)
        self.calibration_status.setText('影片讀取中…')
        self.video_loader.loadVideo(str(by_camera['CF']), str(by_camera['CS']))
        self.keyframe_logger = SimpleKeyframeLogger(self.video_loader.folder_path)

        # What the 2D page saved from the Rapsodo with this pitch; the box is empty without it.
        show_saved_rapsodo(rapsodo_data(event_files(first.parent, by_camera['CF'].stem, by_camera['CS'].stem)),
                           self.rapsodo_picture, self.ui.RapsodoDataLabel_2, self.spin_direction_widget)

        self._calibration_ready = False
        self.checkVideoLoad()

    def applyCalibration(self, folder_path):
        """依錄影資料夾內的校正快照設定 K_F、K_S、F；沒有快照則用寫死的舊設備參數。"""
        snapshot = calib_store.load_snapshot(folder_path) if folder_path else None
        if snapshot is not None:
            self.K_F, self.K_S, self.F = snapshot["K_F"], snapshot["K_S"], snapshot["F"]
            print(f"[3D] 使用錄影時的校正快照：正面 SN{snapshot['front']}、側面 SN{snapshot['side']}")
        else:
            context = read_recording_context(folder_path) if folder_path else None
            if context:
                raise ValueError('這一球錄影時沒有外參校正。請到校正中心完成外參後按「套用設定」，或在「可用校正」選一份。')
            profile = get_profile(self.pitch_hand)
            calibrated = load_profile_legacy(self.pitch_hand) if profile else None
            if calibrated is not None:
                self.K_F, self.K_S, self.F = calibrated['K_F'], calibrated['K_S'], calibrated['F']
                print(f"[3D] 使用 {self.pitch_hand} 設定的 F 矩陣與相機內參")
            elif self.pitch_hand == 'left' or profile is not None:
                raise ValueError('此手別尚無 F 矩陣校正；請設定左右投外參或改用 PnP／8Points。')
            else:
                self.K_F, self.K_S, self.F = self.default_calibration
                print("[3D] 此錄影沒有校正快照，使用程式內建的舊設備參數")
        # PoseAnalyzer 內的 3D 計算在每次三角化時才讀取 K、F，直接更新即可
        for analyzer in (self.pose_analyzer, self.pose_analyzer_2):
            analyzer.viewer3D.K_L, analyzer.viewer3D.K_R, analyzer.viewer3D.F = self.K_S, self.K_F, self.F

    def _saved_poses(self, folder, name, names):
        """(rows, timeline metadata) of one camera's saved skeletons.

        The 2D page leaves out frames between keyframes. This page fills them in and saves
        every frame, whatever the calibration method; that file is used until the videos
        or the 2D skeletons it started from change.
        """
        own = [folder / f'{name}_{method}_poses.json' for method in ('pnp', '8point', 'legacy')]
        for path in sorted((path for path in own if path.is_file()), key=lambda path: path.stat().st_mtime, reverse=True):
            try:
                saved = read_optional_json(path, {})
                metadata = saved.get('Analysis', {})
                if (saved.get('records') and metadata.get('sources') == self._sources
                        and metadata.get('pose_inputs') == self._pose_inputs):
                    return saved['records'], metadata
            except (ValueError, OSError, AttributeError):
                continue
        try:
            rows = read_optional_json(folder / f'{name}.json', [])
        except (ValueError, OSError):
            rows = []
        return rows if isinstance(rows, list) else [], pose_timeline(folder, [name, *names])

    def loadProcessedData(self):
        loader = self.video_loader
        folder = Path(loader.folder_path)
        names = (loader.video_name, loader.video_name_2)
        self._pose_inputs = pose_input_signature(folder, names)
        self._pose_cache_ready = True
        for index, (name, estimator) in enumerate(zip(names, (self.pose_estimater, self.pose_estimater_2))):
            estimator.reset()
            estimator.frame_rate = loader.video_fps     # the smoothing of new skeletons counts in seconds
            rows, metadata = self._saved_poses(folder, name, names)
            df = remap_pose_rows(rows, metadata, name, self.frame_offset if index else 0,
                                 len(loader.video_frames_2 if index else loader.video_frames), loader.total_frames)
            if df.empty:
                self._pose_cache_ready = False
            else:
                estimator.setProcessedData(df)

    def checkVideoLoad(self):
        """檢查影片是否讀取完成，並更新 UI 元素。"""
        # 檢查是否有影片名稱，若無則不執行後續操作
        if not self.video_loader.video_name:
            return
        # 若影片正在讀取中，定時檢查讀取狀況
        if self.video_loader.is_loading:
            self.ui.videoNameLabel.setText("讀取影片中")
            QTimer.singleShot(100, self.checkVideoLoad)  # 每100ms 檢查一次
            return
        # 影片讀取完成後更新 UI 元素
        self.ui.loadOriginalVideoBtn.setEnabled(True)
        if self.video_loader.total_frames:
            self.updateVideoInfo()
        else:
            self.calibration_status.setText('影片無法讀取。')

    def updateVideoInfo(self):
        """更新與影片相關的資訊顯示在 UI 上。"""
        loader = self.video_loader
        self._context = read_recording_context(loader.folder_path)
        self._sources = {name: {'path': str(Path(path).resolve()), 'size': Path(path).stat().st_size,
                                'mtime_ns': Path(path).stat().st_mtime_ns}
                         for name, path in ((loader.video_name, loader.video_path), (loader.video_name_2, loader.video_path_2))}
        self._recording_hand = self._find_recording_hand()
        if self._recording_hand is not None and not self._switch_hand(self._recording_hand):
            self.calibration_status.setText('請先停止錄影再載入不同手別的影片。')
            return
        self.reset()
        self._calibration_ready = False
        self._measured_offset = None
        self._find_offset()
        self.frame_offset = self.offset_spin.value()
        self.video_loader.frame_offset = self.frame_offset
        self.initFrameSlider()
        self.initGraph()
        self.updateFrame(0)
        self.model.setImageSize(self.video_loader.video_size)
        self.ui.videoNameLabel.setText(f"{self.video_loader.video_name}")
        self.ui.videoNameLabel_3.setText(f"{self.video_loader.video_name_2}")
        video_size = self.video_loader.video_size
        self.ui.ResolutionLabel.setText(f"(0,0) - {video_size[0]} x {video_size[1]}")
        self.ui.startCodeBtn.setEnabled(True)
        self.ui.videoNameLabel.setToolTip(self.video_loader.video_path)
        self.ui.videoNameLabel_3.setToolTip(self.video_loader.video_path_2)
        self.ui.showSkeletonCheckBox.blockSignals(True)
        self.ui.showSkeletonCheckBox.setChecked(True)
        self.ui.showSkeletonCheckBox.blockSignals(False)
        self.choose_calibration()

    def _find_recording_hand(self):
        """The hand that threw this pitch as its files say it; None when they do not."""
        folder, names = self.video_loader.folder_path, camera_names(self.video_loader.video_name)
        return recorded_hand(folder, event_files(folder, *names), self._context, results_3d(folder, names[0]))

    def _start_replay(self):
        """Replay the saved result of the calibration now filled in, or analyse the pitch with it."""
        if not self._apply_selected_calibration():
            self._show_without_calibration()
        elif self._afresh:
            self._analyse_afresh()
        else:
            self._resume_loaded_video()

    def _show_without_calibration(self, reason=''):
        """No 3D values without a fitting calibration; both videos and saved skeletons stay viewable."""
        if reason:
            self.calibration_status.setText(reason)
        try:
            self.loadProcessedData()
        except (ValueError, OSError, KeyError, TypeError):
            pass
        self.toggleShowSkeleton(2)

    def showImage(self, image: np.ndarray, scene: QGraphicsScene, GraphicsView: QGraphicsView,
                  draw_marker: bool = True, defer_refit: bool = True, process_events: bool = False):
        scene.clear()
        # 處理 None 圖像的情況（視頻加載過程中可能發生）
        if image is None:
            return
        image = image.copy()
        if draw_marker:
            image = cv2.circle(image, (0, 0), 10, (0, 0, 255), -1)
        w, h = image.shape[1], image.shape[0]
        bytesPerline = 3 * w
        qImg = QImage(image, w, h, bytesPerline, QImage.Format_RGB888).rgbSwapped()   
        pixmap = QPixmap.fromImage(qImg)
        scene.addPixmap(pixmap)
        scene.setSceneRect(0, 0, w, h)
        GraphicsView.setScene(scene)
        # 處理待處理事件，確保 View 大小已正確初始化（關鍵幀可關閉避免跳動）
        if process_events:
            QApplication.processEvents()
        self._fit_view_no_crop(GraphicsView)
        # 主畫面保留延遲二次縮放；關鍵幀可關閉以避免瞬間放大/縮小感
        if defer_refit:
            QTimer.singleShot(0, lambda view=GraphicsView: self._fit_view_no_crop(view))

    def _display_keyframe_with_text(self, frame_num, view_widget, keyframe_type, frame_data=None):
        if frame_num is None or not 0 <= frame_num < (self.video_loader.total_frames or 0):
            return
        image, _ = self.video_loader.getVideoImage(frame_num)
        if image is None:
            return
        drawed_img = image.copy()
        self.image_drawer.release_seen = self.release_locked
        try:
            drawed_img = self.image_drawer.drawAngleInfo(image.copy(), frame_num,
                keyframe_type=keyframe_type, start_frame=self.preparation_frame or 0)
        except Exception as exc:
            print(f'[3D replay] overlay unavailable: {exc}')
        scene = view_widget.scene()
        if scene is None:
            scene = QGraphicsScene(view_widget)
        else:
            scene.setParent(view_widget)
        self.showImage(drawed_img, scene, view_widget, draw_marker=False,
                       defer_refit=False, process_events=False)
        scene.setSceneRect(scene.itemsBoundingRect())
        view_widget.fitInView(scene.sceneRect(), Qt.KeepAspectRatio)

    def _update_keyframe_label(self, frame_num, keyframe_type):
        def value(name):
            _, result = self.pose_analyzer.get_frame_angleOrSpeed_data(frame_num, speed_name=name)
            return float(result) if np.isscalar(result) and result is not None and np.isfinite(result) else None
        def formatted(number, factor=1):
            return f'{number * factor:.1f}' if number is not None and np.isfinite(number) else '--'
        if keyframe_type == 'foot_contact':
            angle = value('shoulder_hiple_angle')
            distance = self.image_drawer._calculate_stride_distance(frame_num)
            self.image_drawer.keyframe_shoulder_hip_angle = angle
            self.image_drawer.keyframe_stride_distance = distance
            self.ui.FC_label.setText(formatted(angle) + '\n' + formatted(distance, 100))
            self.ui.FC_label_unit.setText('°\ncm')
        elif keyframe_type == 'max_shoulder_er':
            angle = value('shoulder_angle')
            self.image_drawer.keyframe_shoulder_angle = angle
            self.ui.MER_label_3.setText(formatted(angle) + '\n')
            self.ui.MER_label_unit.setText('°\n')
        elif keyframe_type == 'release':
            # A hand out of sight has no position to measure (candidate frame).
            speed = value('wrist_speed') if self.release_locked else None
            distance = self.image_drawer._calculate_extension_distance(frame_num) if self.release_locked else None
            self.image_drawer.keyframe_wrist_speed = speed
            self.image_drawer.keyframe_extension_distance = distance
            self.ui.BR_label_3.setText(formatted(speed) + '\n' + formatted(distance, 100))
            self.ui.BR_label_unit.setText('m/s\ncm')

    def _update_phase_visualization(self):
        """更新階段視覺化（輔助線和顏色區段）"""
        fps = getattr(self.viewer3d, 'fps', None) or self.video_loader.video_fps
        segments = phase_segments(self.preparation_frame, self.foot_contact_frame, self.max_shoulder_angle_frame,
                                  self.wrist_speed_frame, fps)
        if self.overlay is None:
            self.overlay = SliderColorOverlay(self.ui.frameSlider, segments, fps=fps)
        else:
            self.overlay.updateSegments(segments)

        # 更新圖表的動作階段
        self.graph_plotter.set_motion_phases([segment[:3] for segment in segments])

    def showGraph(self, container_widget: QWidget):
        layout = container_widget.layout()
        
        # 1. 如果沒有 Layout，就建立一個新的
        if layout is None:
            layout = QVBoxLayout(container_widget)
        
        # 2. 【關鍵】無論是新建立的還是原本就有的，都要強制去除邊距
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # 3. 如果圖表還沒被加入，才加入 (避免重複加入報錯)
        # 檢查 layout 中是否已經包含 graph widget
        if layout.indexOf(self.graph_plotter.graph) == -1:
            layout.addWidget(self.graph_plotter.graph)

    def _get_playback_rate(self) -> float:
        """讀取慢動作倍率（1.0x 正常，小於 1.0x 再額外放慢）。"""
        try:
            rate = float(self.ui.slowMotionInput.currentText())
        except (TypeError, ValueError):
            rate = 1.0
        if rate < 1.0:
            rate *= 0.5
        return max(0.05, min(rate, 4.0))

    def _get_play_interval_ms(self) -> int:
        """依影片 FPS 與倍率計算播放間隔（毫秒）。"""
        fps = float(getattr(self.video_loader, 'video_fps', 0) or 0)
        if fps <= 0:
            fps = 30.0
        rate = self._get_playback_rate()
        return max(1, int(round(1000.0 / (fps * rate))))

    def _on_play_speed_changed(self, _text: str):
        """播放中切換倍率時，立即更新 timer 間隔。"""
        if hasattr(self, '_play_timer') and self._play_timer.isActive():
            self._play_timer.start(self._get_play_interval_ms())

    def playFrame(self, start_num:int=0):
        """Start playing frames using a timer instead of blocking calls"""
        if not hasattr(self, '_play_timer'):
            self._play_timer = QTimer()
            self._play_timer.timeout.connect(self._playNextFrame)
        
        self._current_play_frame = start_num
        self._play_timer.start(self._get_play_interval_ms())

    def _playNextFrame(self):
        """Internal method to play the next frame"""
        if not self.is_play or self._current_play_frame >= self.video_loader.total_frames:
            self._play_timer.stop()
            if self.is_play:
                self.playBtnClicked()  # Auto-pause at end
            return
        
        if self.ui.frameSlider.value() == self._current_play_frame:
            self.analyzeFrame()
        else:
            self.ui.frameSlider.setValue(self._current_play_frame)
        self._current_play_frame += 1

    def phaseDetection(self, frame_num: int):
        if frame_num <= self._phase_last_frame:
            return
        self._phase_last_frame = frame_num
        self._calibrated_phase_detection(frame_num)
        self._update_phase_visualization()

    def analyzeFrame(self):
        """Slider/playback only renders. Analysis has its own sequential timer."""
        if not self.video_loader.total_frames or self.video_loader.is_loading:
            return
        frame = self.ui.frameSlider.value()
        self.ui.frameNumLabel.setText(f'{frame}/{self.video_loader.total_frames - 1}')
        self.updateFrame(frame)

    def _seen_release(self):
        """The release frame when the hand was in sight there, else None."""
        return self.wrist_speed_frame if self.release_locked else None

    def _updateFrame(self, frame, frame_2, frame_num: int):
        """內部更新幀顯示，直接使用已獲取的圖像數據"""
        if self.viewer3d is not None:
            self.viewer3d.set_release_point(self._seen_release(), self.pose_estimater.pitch_hand_id,
                                            self.show_br_points)
            self.viewer3d.set_frame(frame_num)
        drawed_img = self.image_drawer.drawInfo(frame, frame_num, self.pose_estimater.kpt_buffer)
        drawed_img_2 = self.image_drawer_2.drawInfo(frame_2, frame_num, self.pose_estimater_2.kpt_buffer)
        
        if self.show_br_points:
            drawed_img = draw_release_points(drawed_img, [release_point(self.pose_estimater, self._seen_release())])
            drawed_img_2 = draw_release_points(drawed_img_2, [release_point(self.pose_estimater_2, self._seen_release())])
        
        self.showImage(drawed_img, self.view_scene, self.ui.FrameView)
        self.showImage(drawed_img_2, self.curve_scene, self.ui.FrameView_2)
        
        # 更新圖表曲線
        if hasattr(self, 'graph_plotter') and self.graph_plotter is not None:
            self.graph_plotter.updateGraph(frame_num)

    def updateFrame(self, frame_num: int):
        """更新幀顯示（重新讀取圖像）"""
        image, image_2 = self.video_loader.getVideoImage(frame_num)
        self._updateFrame(image, image_2, frame_num)

    def checkBox(self, visible:bool):
        elements = [
            # self.ui.showSkeletonCheckBox,
            # self.ui.showBboxCheckBox,
            # self.ui.selectCheckBox,
            self.ui.selectKptCheckBox,
            # self.ui.tab
        ]
        
        for element in elements:
            element.setVisible(visible)

    def analyse_again(self):
        """「重新分析」: the rules decide anew; only keyframes labelled in the 2D tab stay."""
        loader = self.video_loader
        if self._analysis_running or not loader.total_frames or loader.is_loading:
            return
        if self._comparing:
            self.calibration_status.setText('正在比對相機位置，完成後再按「重新分析」。')
            return
        if not self._calibration_ready:
            if self.calibration_list.currentData() == AUTOMATIC and self._automatic is None:
                self.choose_calibration(again=True, afresh=True)    # not found yet: what is filled in is another one
                return
            if not self._apply_selected_calibration():
                return
        self._analyse_afresh()

    def _analyse_afresh(self):
        # The 2D tab may have saved other skeletons or labels since this pitch was opened here.
        loader = self.video_loader
        if pose_input_signature(Path(loader.folder_path), (loader.video_name, loader.video_name_2)) != self._pose_inputs:
            self.loadProcessedData()
        self._label_frames = self._labelled_frames()
        self._manual_events = {}
        self.toggleDetect()

    def toggleDetect(self):
        """Recompute the full timeline using cached 2D poses where available."""
        if self._analysis_running or not self.video_loader.total_frames:
            return
        if not self._calibration_ready and not self._apply_selected_calibration():
            return
        self.is_play = False
        self.ui.playBtn.setText('▶')
        if hasattr(self, '_play_timer'):
            self._play_timer.stop()
        self.resetPhaseDetection()
        self.pose_analyzer.reset()
        self.pose_analyzer_2.reset()
        self.image_drawer.reset()
        self.image_drawer_2.reset()
        for view in (self.ui.fcView, self.ui.merView, self.ui.brView):
            if view.scene() is not None:
                view.scene().clear()
        self.initGraph()
        self.ui.showSkeletonCheckBox.setChecked(True)
        self.toggleShowSkeleton(2)
        self._analysis_complete = False
        self._analysis_frames = set()
        self._analysis_cursor = 0
        self._analysis_dirty = True
        self._set_analysis_running(True)
        self.calibration_status.setText('正在分析 0 / ' + str(self.video_loader.total_frames) + '，完成後自動儲存 JSON。')
        self._analysis_timer.start(0)

    def _set_analysis_running(self, running):
        self._analysis_running = running
        if not running and hasattr(self, '_analysis_timer'):
            self._analysis_timer.stop()
        for control in (self.ui.frameSlider, self.ui.playBtn, self.ui.backKeyBtn,
                        self.ui.forwardKeyBtn, self.ui.startCodeBtn, self.ui.selectCheckBox,
                        *getattr(self, 'event_buttons', [])):
            control.setEnabled(not running)

    def _resume_loaded_video(self):
        self.toggleShowSkeleton(2)
        if self._restore_keyframe_results():
            self.is_processed = True
            self._check_calibration()
            self.updateFrame(0)
            self.playBtnClicked()
        else:
            self.toggleDetect()

    def _fit_3d_view(self):
        """The 3D view shows the pitch, not the walk before and after it."""
        first, last = self.preparation_frame, self.wrist_speed_frame
        if last is not None:
            seconds = lambda number: int(number * self.viewer3d.fps)
            first, last = last - seconds(1.5) if first is None else first, last + seconds(.3)
        self.viewer3d.fit_view(first, last)

    def _check_calibration(self):
        """A real-size calibration is only as good as its cameras are still in place."""
        if getattr(self.viewer3d, 'metric', False):
            self.start_environment_check()

    def _analyze_video_frame(self, frame_num):
        loader = self.video_loader
        frame, frame_2 = loader.getVideoImage(frame_num)
        for index, (estimator, image) in enumerate(((self.pose_estimater, frame), (self.pose_estimater_2, frame_2))):
            source = frame_num - (self.frame_offset if index else 0)
            count = len(loader.video_frames_2 if index else loader.video_frames)
            if 0 <= source < count and frame_num not in estimator.processed_frames:
                estimator.setDetect(True)
                estimator.detectKpt(image, frame_num, is_video=True)
        if self._valid_stereo_frame(frame_num):
            left = self.pose_estimater.getPersonDf(frame_num=frame_num, is_select=True)
            right = self.pose_estimater_2.getPersonDf(frame_num=frame_num, is_select=True)
            if left is not None and right is not None and len(left) == len(right) == 1:
                a, b = {'keypoints': left.iloc[0]['keypoints']}, {'keypoints': right.iloc[0]['keypoints']}
                self.viewer3d.add_2d_keypoints(a, b, frame_num=frame_num)
                self.pose_analyzer.addAnalyzeInfo(frame_num, a, b)
        self._analysis_frames.add(frame_num)
        self._analysis_dirty = True
        # Infer/reconstruct every frame, but only redraw expensive views at
        # 10 Hz. The last frame always updates events and the final preview.
        if (time.perf_counter() < self._analysis_preview_at
                and frame_num != loader.total_frames - 1):
            return
        self.phaseDetection(frame_num)
        self.ui.frameSlider.blockSignals(True)
        self.ui.frameSlider.setValue(frame_num)
        self.ui.frameSlider.blockSignals(False)
        self.ui.frameNumLabel.setText(f'{frame_num}/{loader.total_frames - 1}')
        self._updateFrame(frame, frame_2, frame_num)
        self._analysis_preview_at = time.perf_counter() + 0.1

    def _analyze_next_frame(self):
        if not self._analysis_running:
            return
        try:
            self._analyze_video_frame(self._analysis_cursor)
            self._analysis_cursor += 1
            self.calibration_status.setText(f'正在分析 {self._analysis_cursor} / {self.video_loader.total_frames}，完成後自動儲存 JSON。')
            if self._analysis_cursor >= self.video_loader.total_frames:
                self._set_analysis_running(False)
                self._analysis_complete = True
                self.is_processed = True
                self.pose_analyzer.recalculate()    # speeds also use the frames after each frame
                self._fit_3d_view()
                offset = self._offset_from_scan()
                if offset is not None and offset.frames == self.frame_offset:
                    self._show_offset(offset)
                if self._complete_video_analysis() and offset is not None and offset.frames != self.frame_offset:
                    # Now it is known how far the videos are apart: once more, from the saved skeletons.
                    self._show_offset(offset)
                    self._apply_selected_calibration(resume=True)
                    return
                self._check_calibration()
                self.ui.frameSlider.setValue(0)
                self.playBtnClicked()
        except Exception as exc:
            self._set_analysis_running(False)
            self._analysis_complete = False
            self.calibration_status.setText(f'分析未完成：{exc}；可按「重新分析」重試。')

    def toggleSelect(self, state:int):
        if not self.ui.showSkeletonCheckBox.isChecked():
            # self.ui.selectCheckBox.setCheckState(0)
            QMessageBox.warning(self, "無法選擇人", "請選擇顯示人體骨架!")
            return
        if state == 2: 
            frame_num = self.ui.frameSlider.value()
            self.person_selector.select(search_person_df=self.pose_estimater.getPersonDf(frame_num=frame_num))
            self.person_selector_2.select(search_person_df=self.pose_estimater_2.getPersonDf(frame_num=frame_num))

            self.pose_estimater.setPersonId(self.person_selector.selected_id)
            self.pose_estimater_2.setPersonId(self.person_selector_2.selected_id)
        else:
            self.pose_estimater.setPersonId(None)
            self.pose_estimater_2.setPersonId(None)
        self.updateFrame(self.ui.frameSlider.value())

    def toggleKptSelect(self, state:int):
        """Toggle keypoint selection and trajectory visualization."""
        if not self.ui.selectCheckBox.isChecked():
            self.ui.selectKptCheckBox.setCheckState(0)
            QMessageBox.warning(self, "無法選擇關節點", "請選擇人!")
            return
        if state == 2:  
            self.pose_estimater.setKptId(10)
            self.image_drawer.setShowTraj(True)
        else:
            self.pose_estimater.setKptId(None)
            self.image_drawer.setShowTraj(False)
        self.updateFrame(self.ui.frameSlider.value())

    def toggleShowSkeleton(self, state:int):
        is_checked = state == 2
        self.image_drawer.setShowSkeleton(is_checked)
        self.image_drawer_2.setShowSkeleton(is_checked)
        if self.video_loader.total_frames:
            self.updateFrame(self.ui.frameSlider.value())

    def toggleShowBbox(self, state:int):
        if state == 2:  
            self.image_drawer.setShowBbox(True)
            self.image_drawer_2.setShowBbox(True)
            self.updateFrame(self.ui.frameSlider.value())
        if state == 0:
            self.image_drawer.setShowBbox(False)
            self.image_drawer_2.setShowBbox(False)
            self.updateFrame(self.ui.frameSlider.value())

    # def toggleShowAngleInfo(self, state:int):
    #     if not self.ui.selectCheckBox.isChecked():
    #         self.ui.showAngleCheckBox.setCheckState(0)
    #         QMessageBox.warning(self, "無法顯示關節點角度資訊", "請選擇人!")
    #         return
    #     if state == 2:  
    #         self.image_drawer.setShowAngleInfo(True)
    #     else:
    #         self.image_drawer.setShowAngleInfo(False)

    def toggleShowGraph(self, name, state:int):
        enabled = state == 2
        self.graph_plotter.setPlotVisibility(name, enabled)
        self.graph_plotter.updateGraph(self.ui.frameSlider.value())

    def toggleZoomIn(self, checked:bool):
        """
        當 zoomInButton 被選中時放大，取消選中時顯示原本的範圍。
        
        checked: True 時放大到關鍵動作幀段，False 時顯示全景
        """
        if not hasattr(self.graph_plotter, 'plots') or not self.graph_plotter.plots:
            return
        
        total_frames = self.video_loader.total_frames if self.video_loader.video_name else 100
        
        if checked:
            # 放大模式：顯示從腳踝接觸到釋放的關鍵動作段
            x_min = self.max_shoulder_angle_frame - 10 if self.max_shoulder_angle_frame else 0
            x_max = self.max_shoulder_angle_frame + 10 if self.max_shoulder_angle_frame else total_frames
            self.graph_plotter.zoomIn(x_min, x_max)
        else:
            # 原景模式：顯示全部幀
            self.graph_plotter.zoomIn(0, total_frames)

    def toggleShowBRPoints(self, state: int):
        self.show_br_points = (state == 2)
        if self.viewer3d is not None:
            self.viewer3d.set_release_point(self._seen_release(), self.pose_estimater.pitch_hand_id,
                                            self.show_br_points)
        if self.video_loader.total_frames:
            self.updateFrame(self.ui.frameSlider.value())

if __name__ == "__main__":
    app = QApplication(sys.argv)
    model = Model()
    window = PoseVideoTabControl(model)
    window.show()
    sys.exit(app.exec_())
