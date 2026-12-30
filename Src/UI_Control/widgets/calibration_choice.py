"""Which calibration belongs to the loaded recording, and does it fit the scene? (3D tab)

Extrinsics hold only while both cameras stay where they were, so the calibration of a
recording is not simply the newest one: the pitch's background is compared with the
pictures kept when each calibration was made. A camera that was only turned on its
tripod is corrected; when nothing fits, no 3D values are shown rather than wrong ones.
"""
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication, QComboBox, QPushButton

from Src.analysis.analysis_io import atomic_json, read_optional_json
from Src.calibration.camera_position import (
    background_picture, check_cameras, fitting_calibration, reference_pictures, save_with_pictures, turned_rig)
from Src.calibration.environment_check import check_environment, rig_from_fundamental, skeleton_matches, verdict
from Src.cameras.pitch_profiles import METHOD_NAMES, available_calibrations, calibration_folders, recording_calibration
from Src.UI_Control.widgets.environment_table import EnvironmentDialog

MAX_COMPARED = 8            # calibrations compared with one pitch, about a second each
AUTOMATIC, OWN = 'automatic', 'own'
STATES = {'same': '✔ 相機位置相符', 'turned': '↻ 相機轉動過，已修正', 'moved': '✘ 相機位置不同', 'unknown': '？無法確認位置'}
ENVIRONMENT = '\n現場檢查：'


class BackgroundJob(QThread):
    """Runs one function outside the window's thread; ``done(result, error text)`` comes back in it."""
    done = pyqtSignal(object, str)
    _running = set()        # Qt ends the program when a running thread is destroyed with its window
    _waits_at_exit = False

    def __init__(self, function, receive):
        super().__init__()
        self.function = function
        self.done.connect(receive)
        self.finished.connect(lambda: self._running.discard(self))
        if not BackgroundJob._waits_at_exit:
            BackgroundJob._waits_at_exit = True
            QApplication.instance().aboutToQuit.connect(self.wait_all)
        self._running.add(self)
        self.start()

    def run(self):
        try:
            result, error = self.function(), ''
        except Exception as exc:
            result, error = None, str(exc) or type(exc).__name__
        self.function = None    # it holds the pitch's pictures, gigabytes, and this job outlives the pitch
        self.done.emit(result, error)

    @classmethod
    def wait_all(cls):
        for job in list(cls._running):
            job.wait()


def calibration_title(item):
    date, number = item['date'], item['number']
    return ' '.join((item['source'], METHOD_NAMES[item['method']],
                     f'{date[:4]}-{date[4:6]}-{date[6:]}' if date else '（未記錄日期與相機）')) + (
        f'（第 {number} 次）' if number > 1 else '')


class CalibrationChoice:
    """Mixin of the 3D tab: list, automatic choice and scene check of the calibration."""

    def _setup_calibration_choice(self):
        self._calibrations = []         # of this recording's cameras, best first
        self._compared = {}             # path -> state, once compared with this recording
        self._fallback = None           # the recording's own calibration when it has no pictures to compare
        self._automatic = None          # (method, path) the automatic choice found for this recording
        self._afresh = False            # 「重新分析」 waits for that choice: no saved result, no corrections
        self._job_number = 0            # answers of jobs started for another recording or choice are ignored
        self._comparing = False         # the automatic choice is still looking
        self._environment = None        # (title, rows, fits, words) of the last check
        self.environment_dialog = None
        self.calibration_list = QComboBox()
        self.calibration_list.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.calibration_list.setMinimumContentsLength(12)
        self.calibration_list.setToolTip('這兩台相機的校正。「自動」會比對這一球與校正當時的背景，選相機位置相符的一份。')
        self._fill_calibration_list()
        self.calibration_list.activated.connect(self._calibration_picked)
        self.environment_button = QPushButton('檢查校正與現場')
        self.environment_button.setToolTip('比對相機有沒有移動，並用投手骨架檢查地面、身高與左右肢長度。')
        self.environment_button.clicked.connect(lambda: self.start_environment_check(show=True))

    def _fill_calibration_list(self, used=''):
        choice = self.calibration_list.currentData() or AUTOMATIC
        self.calibration_list.blockSignals(True)
        self.calibration_list.clear()
        self.calibration_list.addItem('自動' + ('：' + used if used else '（比對相機位置）'), AUTOMATIC)
        for item in self._calibrations:
            state = self._compared.get(str(item['path']))
            self.calibration_list.addItem(calibration_title(item) + (' ' + STATES[state] if state else ''), str(item['path']))
        self.calibration_list.addItem('自己指定（下方欄位）', OWN)
        self.calibration_list.setCurrentIndex(max(0, self.calibration_list.findData(choice)))
        self.calibration_list.blockSignals(False)

    def _forget_comparison(self):
        """Another recording or calibration: the running jobs' answers and the last verdict no longer count."""
        self._job_number += 1
        self._comparing, self._environment = False, None
        if self.environment_dialog is not None:
            self.environment_dialog.hide()

    def _set_choice(self, data):
        self.calibration_list.blockSignals(True)
        self.calibration_list.setCurrentIndex(max(0, self.calibration_list.findData(data)))
        self.calibration_list.blockSignals(False)

    def _use_calibration(self, method, path=None):
        """Fill in method and file without touching the analysis."""
        self.calibration_combo.blockSignals(True)
        self.calibration_combo.setCurrentIndex(self.calibration_combo.findData(method))
        self.calibration_combo.blockSignals(False)
        if path is not None:
            self.calibration_path.setText(str(path))
        self.calibration_path.setEnabled(method != 'legacy')

    def _calibration_picked(self, index):
        choice = self.calibration_list.itemData(index)
        item = next((item for item in self._calibrations if str(item['path']) == choice), None)
        self._forget_comparison()
        if item is not None:
            self._use_calibration(item['method'], item['path'])
        elif choice == AUTOMATIC and self._automatic is not None:
            self._use_calibration(*self._automatic)     # not the file picked in between
        self._invalidate_calibration()

    def apply_calibration(self):
        """「套用設定」: the picked file, or the automatic choice once more."""
        if self.video_loader.is_loading:
            # The loader has the new pitch's folder already, but still the frames of the one before.
            self.calibration_status.setText('影片讀取中，讀完會自動套用這些設定。')
        elif self.calibration_list.currentData() == AUTOMATIC and self.video_loader.total_frames:
            self._invalidate_calibration()
            self.choose_calibration(again=True)
        else:
            self._apply_selected_calibration(resume=True)

    def _describe(self, path):
        """A calibration file as the list shows it, also one copied into the pitch's folder."""
        try:
            original = read_optional_json(path, {}).get('snapshot_of')
        except (ValueError, OSError, AttributeError):
            original = None
        known = {str(Path(p).resolve()) for p in (path, original) if p}
        item = next((item for item in self._calibrations if str(Path(item['path']).resolve()) in known), None)
        return calibration_title(item) if item else '校正檔 ' + Path(path).name

    def _plan_calibration(self, context, again=False):
        """Fill in this recording's calibration; returns the files whose camera position has to be compared first."""
        folder = self.video_loader.folder_path
        context = context or {}
        saved = {method: recording_calibration(folder, method) for method in context.get('calibrations', {})}
        self._calibrations = available_calibrations(context.get('front'), context.get('side'),
                                                    calibration_folders(folder, context))
        self._compared, self._fallback, self._automatic = {}, None, None
        self._fill_calibration_list()
        choice, method = self.calibration_list.currentData(), self.calibration_combo.currentData()
        # An own choice stays for the next recordings, except the F matrix where a recording has none.
        if choice != AUTOMATIC and (not context or method != 'legacy' or 'legacy' in saved):
            if choice == OWN and method != 'legacy' and method in saved:
                self._use_calibration(method, saved[method])
            return []
        self._set_choice(AUTOMATIC)
        self._use_calibration('legacy')
        # The calibration of this pitch's newest result, until 「套用設定」 asks for a new comparison.
        newest = {} if again else next((data['Analysis'] for data in self._saved_results()), {})
        path = Path(newest.get('calibration_path') or '')
        if newest.get('method') in ('pnp', '8point') and path.is_file():
            self._use_automatic(newest['method'], path, '上次分析使用')
            return []
        if not context or 'legacy' in saved:
            self._automatic = 'legacy', None
            return []
        own = [saved[method] for method in ('pnp', '8point') if method in saved]
        checkable = []
        for path in own + [item['path'] for item in self._calibrations if item['own']]:
            try:
                pictures = reference_pictures(read_optional_json(path, {}), path)
            except (ValueError, OSError, AttributeError):
                pictures = {}
            if pictures:
                checkable.append(path)
            elif path in own and self._fallback is None:
                self._fallback = path
        if not checkable and self._fallback is not None:
            self._use_fallback()
        return checkable[:MAX_COMPARED]

    def _use_automatic(self, method, path, note):
        self._automatic = method, path
        self._use_calibration(method, path)
        self._fill_calibration_list(self._describe(path) + ' ' + note)

    def _use_fallback(self):
        method = read_optional_json(self._fallback, {}).get('method', 'pnp')
        self._use_automatic(method, self._fallback, '（錄影時保存，無法比對相機位置）')

    def _camera_pictures(self):
        loader = self.video_loader
        return {str(name)[:2].lower(): frames for name, frames in
                ((loader.video_name, loader.video_frames), (loader.video_name_2, loader.video_frames_2))}

    def choose_calibration(self, again=False, afresh=False):
        """Find this recording's calibration, then replay or analyse it."""
        self._job_number += 1
        self._comparing, self._afresh = False, afresh
        try:
            paths = self._plan_calibration(self._context, again)
        except (ValueError, OSError) as exc:
            self._show_without_calibration('無法讀取校正：' + str(exc))
            return
        if not paths:
            self._start_replay()
            return
        pictures, number = self._camera_pictures(), self._job_number
        self._comparing = True
        self.calibration_status.setText('正在比對相機位置，尋找適用的校正…')

        def work():
            views = {role: background_picture(pictures[role]) for role in ('cf', 'cs')}
            return {**fitting_calibration(paths, views), 'views': views}

        self.calibration_job = BackgroundJob(
            work, lambda result, error: self._calibration_compared(result, error) if number == self._job_number else None)

    def _calibration_compared(self, result, error):
        self._comparing = False
        self._compared = {str(path): state for path, state, _ in (result or {}).get('tried', [])}
        self._fill_calibration_list()
        if error or result['status'] is None:
            if self._fallback is not None:
                self._use_fallback()
                self._start_replay()
            else:
                reasons = [error] if error else [note for _, _, note in result['tried'][:2]]
                self._show_without_calibration('沒有適用的校正，因此不計算 3D。' + '；'.join(reasons)
                                               + '\n可在「校正設定」選其他校正檔，或重新做外參校正。')
            return
        try:
            path = self._save_turned_rig(result) if result['status'] == 'turned' else result['path']
        except (ValueError, OSError) as exc:
            self._show_without_calibration('無法修正轉動過的相機：' + str(exc))
            return
        self._use_automatic(result['rig']['method'], path, STATES[result['status']])
        self._start_replay()

    def _save_turned_rig(self, result):
        """The calibration corrected for this pitch, in the pitch's folder with this pitch's views."""
        folder, rig = Path(self.video_loader.folder_path), turned_rig(result['rig'], result['checks'])
        path = folder / f"calibration_{rig['method']}_turned.json"
        rig['snapshot_of'] = str(Path(result['path']).resolve())
        save_with_pictures(path, lambda: atomic_json(path, rig), result['views'])
        return path

    # ---- does the calibration fit the scene? ----

    def _skeleton_rows(self):
        """Both cameras' skeletons on the replay's timeline, as skeleton_matches takes them."""
        rows = {}
        for name, estimator in ((self.video_loader.video_name, self.pose_estimater),
                                (self.video_loader.video_name_2, self.pose_estimater_2)):
            table = estimator.person_df
            if len(table) and estimator.person_id is not None:
                table = table[table.person_id == estimator.person_id]
            rows[str(name)[:2].lower()] = [
                (int(row.frame_number), points, row.person_id) for row in table.itertuples()
                for points in [self._points_array(row.keypoints)] if points is not None] if len(table) else []
        return rows

    @staticmethod
    def _points_array(points):
        points = np.asarray(points, float)
        return points[:, :3] if points.shape[:1] == (26,) and points.shape[1] >= 3 else None

    def _show_status(self, text):
        """The status text with the last verdict below it: a warning stays until it no longer applies."""
        if self._environment is not None:
            _, _, fits, words = self._environment
            text += ENVIRONMENT + (words if fits else '⚠ ' + words + '3D 數值請勿採用。')
        self.calibration_status.setText(text)

    def start_environment_check(self, show=False):
        """Compare the calibration in use with this recording; the verdict goes into the status text."""
        if not self._calibration_ready or not self.video_loader.total_frames:
            if show:
                self.calibration_status.setText('請先載入影片並套用校正，再檢查。')
            return
        viewer, rows = self.viewer3d, self._skeleton_rows()
        metric = getattr(viewer, 'metric', False)
        pictures, number = self._camera_pictures(), self._job_number
        matrices = (self.K_F, self.K_S, self.F)
        title = self._describe(viewer.rig_path) if metric else 'F 矩陣'

        def work():
            rig, matches, positions = viewer.rig if metric else None, None, {}
            try:
                matches = skeleton_matches(None, rig, rows)
            except ValueError:
                pass            # no skeletons yet: the cameras can still be compared
            if metric:
                positions = check_cameras(rig, viewer.rig_path, pictures)
            else:
                rig = rig_from_fundamental(*matrices, viewer.metres_per_unit * 1000., matches)
            return check_environment(rig, matches, positions)

        def receive(result, error):
            if number != self._job_number or viewer is not self.viewer3d or not self._calibration_ready:
                return
            fits, words = (False, '無法檢查：' + error) if error else verdict(result)
            self._environment = (title, result or [], fits, words)
            self._show_status(self.calibration_status.text().split(ENVIRONMENT)[0])
            if show and self.environment_dialog is None:
                self.environment_dialog = EnvironmentDialog(self)
            if show or self.environment_dialog is not None and self.environment_dialog.isVisible():
                self.environment_dialog.show_result(*self._environment)
            if show:
                self.environment_dialog.show()
                self.environment_dialog.raise_()

        self.environment_job = BackgroundJob(work, receive)
