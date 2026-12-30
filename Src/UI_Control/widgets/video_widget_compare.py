# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import math
import time
from pathlib import Path

from PyQt5.QtCore import QEvent, Qt, QTimer
from PyQt5.QtGui import QColor, QPen
from PyQt5.QtWidgets import QDialog, QGraphicsItem, QMessageBox, QWidget

from Src.analysis.compare_pitches import (CURVES_2D, CURVES_3D, MOMENTS, SHOWN_BY, clear_differences, compared_values,
                                          has_3d_result, load_pitch, move_event)
from Src.cameras.video_control import VideoLoader
from Src.pose.detect_skeleton import PoseEstimater
from Src.UI_Control.rendering.view_image import show_in_view
from Src.UI_Control.rendering.vis_image import ImageDrawer
from Src.UI_Control.widgets.compare_layout import COLOURS, EVENT_TITLES, GROUPS, build_compare_page
from Src.UI_Control.widgets.compare_video_dialog import CompareVideoDialog, validate_comparison_paths
from Src.UI_Control.widgets.keyframe_navigation import PageKeys
from Src.UI_Control.widgets.rapsodo_box import show_saved_rapsodo

METHOD_TITLES = {'pnp': 'PnP 校正', '8point': '8 點法校正', 'legacy': 'F 矩陣估計'}


class _Group:
    """The videos, skeletons and saved results of one of the two pitches."""

    def __init__(self, model):
        self.estimators = PoseEstimater(model), PoseEstimater(model)
        self.drawers = tuple(ImageDrawer(estimator) for estimator in self.estimators)
        self.loader = VideoLoader(*self.drawers)
        self.pitch = None
        self.moved = {}                     # keyframes tried in this comparison: {event: frame, None for none}

    @property
    def total(self):
        return int(self.loader.total_frames or 0)

    @property
    def fps(self):
        return (self.pitch and self.pitch.fps) or self.loader.video_fps or 60.


class PoseVideoCompareTabControl(QWidget):
    """Two pitches side by side: videos and skeletons, the saved values with their differences, and curves.

    Everything shown was saved by the 2D and the 3D page; the pose model never runs here.
    """

    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.model = model
        self.ui = build_compare_page(self)
        self.groups = _Group(model), _Group(model)
        self.video_loader, self.video_loader_2 = (group.loader for group in self.groups)
        self.is_play = False
        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.PreciseTimer)
        self._play_timer.timeout.connect(self._play_on)
        self._played = None                 # (time, position, frame of the slider) of the last playback step
        self._anchors, self._moment = (0, 0), None      # frames shown together, and their event
        self._clock = 60.                   # steps per second of the common slider
        self._three_d = False
        self._files = {}                    # what the values on screen were read from: see _saved_files
        self._bind()
        self._show_controls()

    # ---- set-up ----
    def _bind(self):
        ui = self.ui
        ui.loadOriginalVideoBtn.clicked.connect(lambda: self.loadVideo())
        for button, three_d in ((ui.sideDataBtn, False), (ui.bodyDataBtn, True)):
            button.clicked.connect(lambda checked=False, value=three_d: self._choose_data(value))
        for key, button in ui.align_buttons.items():
            button.clicked.connect(lambda checked=False, name=key: self.align(name))
        for index, widgets in enumerate(ui.groups):
            widgets.slider.valueChanged.connect(lambda frame, group=index: self._group_moved(group, frame))
            for key in widgets.events:
                widgets.events[key].clicked.connect(lambda checked=False, group=index, name=key: self._jump(group, name))
                widgets.spins[key].valueChanged.connect(
                    lambda frame, group=index, name=key: self._edit_keyframe(group, name, frame))
            for view in widgets.views:
                view.viewport().installEventFilter(self)
        ui.frameSlider.valueChanged.connect(self._show_position)
        ui.playBtn.clicked.connect(self.playBtnClicked)
        ui.backKeyBtn.clicked.connect(lambda: ui.frameSlider.setValue(ui.frameSlider.value() - 1))
        ui.forwardKeyBtn.clicked.connect(lambda: ui.frameSlider.setValue(ui.frameSlider.value() + 1))
        ui.slowMotionInput.currentTextChanged.connect(lambda _: self._start_timer() if self.is_play else None)
        for box in (ui.showSkeletonCheckBox, ui.showBboxCheckBox, ui.showBR_checkBox):
            box.toggled.connect(lambda _: self._draw_groups())
        ui.table.chosen.connect(self._show_value)
        ui.chart.sought.connect(self._seek_time)
        self._keys = PageKeys(self, {
            Qt.Key_Space: ui.playBtn.click,
            Qt.Key_A: ui.backKeyBtn.click,
            Qt.Key_D: ui.forwardKeyBtn.click,
        })
        self._refit = QTimer(self)
        self._refit.setSingleShot(True)
        self._refit.timeout.connect(self._draw_groups)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Resize:       # of a view: draw it at its new size
            self._refit.start(0)
        return super().eventFilter(watched, event)

    def showEvent(self, event):
        """The other tabs may have analysed or labelled these pitches since: their new results are read."""
        super().showEvent(event)
        if all(group.pitch for group in self.groups) and self._files != self._saved_files():
            self._read_again(self._three_d)

    # ---- loading ----
    def loadVideo(self, *paths):
        """Load front A, side A, front B, side B; without all four the user is asked for them."""
        if any(group.loader.is_loading for group in self.groups):
            QMessageBox.information(self, '影片讀取中', '請等待兩組影片載入完成後再選擇。')
            return
        if len(paths) != 4 or not all(paths):
            present = [path for group in self.groups for path in (group.loader.video_path, group.loader.video_path_2)]
            dialog = CompareVideoDialog(paths=present, parent=self)
            if dialog.exec_() != QDialog.Accepted:
                return
            paths = dialog.paths()
        error = validate_comparison_paths(paths)
        if error:
            QMessageBox.warning(self, '無法載入比較影片', error)
            return
        self._stop()
        for group in self.groups:       # all of them first: four videos can take 15 GB
            group.pitch, group.moved = None, {}
            group.loader.reset()
        self._clear()
        for index, group in enumerate(self.groups):
            group.loader.loadVideo(*paths[2 * index:2 * index + 2])
        self._show_controls()
        self._wait_for_videos()

    def _clear(self):
        """Nothing of the pitches shown before stays beside the names of the next ones."""
        ui = self.ui
        ui.table.show_lines([])
        ui.summary.clear()
        ui.notices.hide()
        ui.chart.clear()
        ui.frameNumLabel.clear()
        for box in ui.balls:
            show_saved_rapsodo({}, box.picture, box.text, box.clock)
        for slider in (ui.frameSlider, *(widgets.slider for widgets in ui.groups)):
            slider.blockSignals(True)
            slider.setRange(0, 0)
            slider.blockSignals(False)
        for widgets in ui.groups:
            widgets.frame.setText('0 / 0')
            for view in widgets.views:
                view.scene().clear()

    def _wait_for_videos(self):
        if any(group.loader.is_loading for group in self.groups):
            QTimer.singleShot(50, self._wait_for_videos)
            return
        if not all(group.total for group in self.groups):
            for widgets, group in zip(self.ui.groups, self.groups):
                widgets.name.setText('讀取完成' if group.total else '載入失敗，請重新選擇影片')
            return
        self._show_results(self._three_d)
        self.align(next((key for key in ('fc', 'br', 'mer', 'preparation') if self._has_event(key)), None))

    def _choose_data(self, three_d):
        """Show the other page's saved results of the same two pitches, at the same moment."""
        self._three_d = three_d
        if all(group.pitch for group in self.groups) and three_d != bool(self.groups[0].pitch.method):
            self._read_again(three_d)           # else shown already

    def _read_again(self, three_d):
        frames, moment = [widgets.slider.value() for widgets in self.ui.groups], self._moment
        self._stop()
        self._show_results(three_d)
        self.align(moment if moment and self._has_event(moment) else None, frames)
        self.ui.frameSlider.setValue(round(frames[0] / self.groups[0].fps * self._clock))

    def _show_results(self, three_d):
        """Read what the 2D or the 3D page saved for both pitches."""
        self._files = self._saved_files()
        names = [(group.loader.folder_path, group.loader.video_name, group.loader.video_name_2) for group in self.groups]
        three_d = three_d and all(has_3d_result(*name) for name in names)
        for group, name in zip(self.groups, names):
            pitch = group.pitch = load_pitch(*name, group.loader.video_fps, group.loader.total_frames, three_d)
            group.loader.frame_offset = pitch.offset
            for estimator, drawer, rows in zip(group.estimators, group.drawers, (pitch.front_rows, pitch.side_rows)):
                estimator.reset()
                estimator.setProcessedData(rows)
                # The 2D page skips frames outside the delivery; the 3D page saves all of them.
                drawer.pose_gap_fill = pitch.pose_gap
            for key, frame in group.moved.items():
                move_event(pitch, key, frame)
        self.ui.chart.set_curves(CURVES_3D if three_d else CURVES_2D)
        for group, box in zip(self.groups, self.ui.balls):
            show_saved_rapsodo(group.pitch.rapsodo, box.picture, box.text, box.clock)
            box.text.setText(box.text.text() or '沒有 Rapsodo 資料')
        self._show_controls()
        self._show_values()

    def _saved_files(self):
        """{file: when it was written} of the results saved beside the loaded videos."""
        found = {}
        for group in self.groups:
            for path in Path(group.loader.folder_path).glob('*.json'):
                try:
                    found[path] = path.stat().st_mtime_ns
                except OSError:
                    continue                    # replaced or removed just now
        return found

    def _show_controls(self):
        """Names, buttons and keyframe fields as the loaded pitches allow."""
        ui, pitches = self.ui, [group.pitch for group in self.groups]
        loaded = all(pitches)
        missing = [title for title, group in zip(GROUPS, self.groups) if loaded and not has_3d_result(
            group.loader.folder_path, group.loader.video_name, group.loader.video_name_2)]
        ui.bodyDataBtn.setEnabled(loaded and not missing)
        ui.bodyDataBtn.setToolTip('、'.join(missing) + '還沒有 3D 分析結果，請先在「3D 骨架回放」開啟。' if missing
                                  else '「3D 骨架回放」存的數值，兩球都分析過才能選。')
        ui.sideDataBtn.setEnabled(loaded)
        (ui.bodyDataBtn if loaded and pitches[0].method else ui.sideDataBtn).setChecked(True)
        for key, button in ui.align_buttons.items():
            button.setEnabled(loaded and self._has_event(key))
        for widgets, group, pitch in zip(ui.groups, self.groups, pitches):
            widgets.slider.setEnabled(loaded)
            for key, spin in widgets.spins.items():
                frame = getattr(pitch.events, key) if pitch else None
                widgets.events[key].setEnabled(frame is not None)
                spin.blockSignals(True)
                spin.setRange(-1, max(-1, group.total - 1))
                spin.setValue(-1 if frame is None else frame)
                spin.setEnabled(pitch is not None)
                spin.blockSignals(False)
            if pitch:
                method = f'・{METHOD_TITLES[pitch.method]}' if pitch.method else ''
                hand = '左投' if pitch.hand == 'left' else '右投'
                player = pitch.player.get('name') or pitch.folder.parent.name
                video = pitch.front[3:] if pitch.front[:3].upper() == 'CF_' else pitch.front
                video = video.replace('_' + pitch.folder.parent.name, '')       # the player's folder is in it too
                widgets.name.setText(f'{player}　{video}　{hand}{method}')
                widgets.name.setToolTip(f'{group.loader.video_path}\n{group.loader.video_path_2}')
            elif group.loader.is_loading:
                widgets.name.setText('讀取影片中…')
        for widget in (ui.frameSlider, ui.playBtn, ui.backKeyBtn, ui.forwardKeyBtn, ui.chart):
            widget.setEnabled(loaded)

    # ---- values ----
    def _show_values(self):
        first, second = (group.pitch for group in self.groups)
        lines = compared_values(first, second, bool(first.method))
        self.ui.table.show_lines(lines)
        parts = []
        for line in clear_differences(lines):
            side = int(line.share > 0)
            who = f'<b style="color:{COLOURS[side]}">{GROUPS[side][-1]}</b> 多' if line.more else '相差'
            parts.append(f'{line.metric.title}（{line.metric.group}）{who} <b>{line.texts[2].lstrip("+-")}</b>')
        self.ui.summary.setText('差異最明顯：' + '；'.join(parts) if parts else '兩球沒有明顯的差異。'
                                if any(line.share is not None for line in lines) else '沒有兩球都有的數值可以比較。')
        notices = [f'{"、".join(title for title, pitch in zip(GROUPS, (first, second)) if notice in pitch.notices)}：{notice}'
                   for notice in dict.fromkeys(first.notices + second.notices)]
        if first.method != second.method:
            notices.append('兩球用不同的 3D 校正方法，數值的定義不同，只比較兩邊都有的項目。')
        self.ui.notices.setText('\n'.join(notices))
        self.ui.notices.setVisible(bool(notices))

    def _show_value(self, key):
        """A clicked row: its curve, and both pitches at the moment it is measured."""
        if key in SHOWN_BY:
            self.ui.chart.show_curve(SHOWN_BY[key])
        if key in MOMENTS and self._has_event(MOMENTS[key]):
            self.align(MOMENTS[key])

    def _edit_keyframe(self, group, key, frame):
        pitch, moved = self.groups[group].pitch, self.groups[group].moved
        moved[key] = frame if frame >= 0 else None
        move_event(pitch, key, moved[key])
        if moved[key] == getattr(pitch.loaded[0], key):
            del moved[key]                      # back where it was saved: the other data keeps its own
        self._show_controls()
        self._show_values()
        if frame >= 0:
            self._anchor(group, frame, key)
        else:
            self._anchor(group, self.ui.groups[group].slider.value(), None)

    # ---- time ----
    def _has_event(self, key):
        return all(group.pitch and getattr(group.pitch.events, key) is not None for group in self.groups)

    def align(self, key, frames=None):
        """Put both pitches at the same event; without one the given frames (else the starts) go together."""
        if key is not None:
            anchors = tuple(getattr(group.pitch.events, key) for group in self.groups)
        else:
            anchors = tuple(frames or (0, 0))
        self._align_at(anchors, key)

    def _anchor(self, group, frame, key):
        """One group was moved by itself: from now on these two frames belong together."""
        anchors = [widgets.slider.value() for widgets in self.ui.groups]
        anchors[group] = frame
        same = key and self._has_event(key) and tuple(getattr(g.pitch.events, key) for g in self.groups) == tuple(anchors)
        self._align_at(tuple(anchors), key if same else None)

    def _align_at(self, anchors, moment):
        self._anchors, self._moment = anchors, moment
        rates = [group.fps for group in self.groups]
        self._clock = max(rates)
        start = anchors[0] / rates[0]           # the slider counts from A's first frame
        slider = self.ui.frameSlider
        slider.blockSignals(True)
        slider.setRange(min(math.floor((start - anchor / rate) * self._clock + 1e-6) for anchor, rate in zip(anchors, rates)),
                        max(math.ceil((start + (group.total - 1 - anchor) / rate) * self._clock - 1e-6)
                            for group, anchor, rate in zip(self.groups, anchors, rates)))
        slider.setValue(round(start * self._clock))
        slider.blockSignals(False)
        for key, button in self.ui.align_buttons.items():
            button.setChecked(key == moment)
        self.ui.chart.show_pitches([group.pitch for group in self.groups], anchors, self._moment_title())
        self._show_position()

    def _moment_title(self):
        return dict(EVENT_TITLES).get(self._moment, '對齊點')

    def _seconds(self):
        """From the aligned moment to the shown one."""
        seconds = self.ui.frameSlider.value() / self._clock - self._anchors[0] / self.groups[0].fps
        return seconds if abs(seconds * self._clock) > .5 else 0.   # the slider's steps are A's frames or finer

    def _show_position(self, _=None):
        if not all(group.pitch for group in self.groups):
            return
        seconds = self._seconds()
        for index, group in enumerate(self.groups):
            frame = min(max(0, round(self._anchors[index] + seconds * group.fps)), group.total - 1)
            slider = self.ui.groups[index].slider
            slider.blockSignals(True)
            slider.setRange(0, group.total - 1)
            slider.setValue(frame)
            slider.blockSignals(False)
            self._draw_group(index)
        self._show_time(seconds)

    def _show_time(self, seconds):
        frames = [widgets.slider.value() for widgets in self.ui.groups]
        milliseconds = round(seconds * 1000)
        self.ui.frameNumLabel.setText(f'{self._moment_title()} {milliseconds:+d} ms' if milliseconds else self._moment_title())
        self.ui.chart.show_moment(seconds * 1000, frames)

    def _seek_time(self, milliseconds):
        if all(group.pitch for group in self.groups):
            self._stop()
            seconds = milliseconds / 1000 + self._anchors[0] / self.groups[0].fps
            self.ui.frameSlider.setValue(round(seconds * self._clock))

    def _group_moved(self, group, frame):
        if self.groups[group].pitch:
            self._anchor(group, frame, None)

    def _jump(self, group, key):
        frame = getattr(self.groups[group].pitch.events, key)
        if frame is not None:
            self._stop()
            self._anchor(group, frame, key)

    # ---- pictures ----
    def _draw_groups(self):
        for index in range(2):
            self._draw_group(index)

    def _draw_group(self, index):
        group, widgets = self.groups[index], self.ui.groups[index]
        if not group.total or group.loader.is_loading or not group.pitch:
            return
        frame = widgets.slider.value()
        widgets.frame.setText(f'{frame} / {group.total - 1}')
        for camera, (image, drawer, estimator, view) in enumerate(zip(
                group.loader.getVideoImage(frame), group.drawers, group.estimators, widgets.views)):
            drawer.setShowSkeleton(self.ui.showSkeletonCheckBox.isChecked())
            drawer.setShowBbox(self.ui.showBboxCheckBox.isChecked())
            show_in_view(drawer.drawInfo(image, frame, estimator.kpt_buffer), view.scene(), view)
            view.fitInView(view.sceneRect(), Qt.KeepAspectRatio)
            if camera == 1 and self.ui.showBR_checkBox.isChecked():
                self._draw_release_points(view.scene(), index)

    def _draw_release_points(self, scene, index):
        """This pitch's release point, and the other's when both were filmed from the same place."""
        pitches = [group.pitch for group in self.groups]
        for other, (pitch, colour) in enumerate(zip(pitches, COLOURS)):
            if pitch.release_point is not None and (other == index or pitch.same_view_as == pitches[index].same_view_as):
                for width, shade in ((6, 'white'), (3, colour)):
                    ring = scene.addEllipse(-7, -7, 14, 14, QPen(QColor(shade), width))
                    ring.setFlag(QGraphicsItem.ItemIgnoresTransformations)      # the same size in every view
                    ring.setPos(*pitch.release_point)

    # ---- playback ----
    def playBtnClicked(self):
        if self.is_play or not all(group.pitch for group in self.groups):
            self._stop()
            return
        slider = self.ui.frameSlider
        if slider.value() >= slider.maximum():
            slider.setValue(slider.minimum())
        self.is_play = True
        self.ui.playBtn.setText('||')
        self._start_timer()

    def _rate(self):
        return float(self.ui.slowMotionInput.currentText())

    def _start_timer(self):
        self._played = None
        self._play_timer.start(max(10, round(1000 / (self._clock * self._rate()))))

    def _play_on(self):
        """Move on by the time that has passed, so drawing slowly does not slow the pitch down."""
        if not self.is_play:
            self._play_timer.stop()
            return
        slider, now = self.ui.frameSlider, time.perf_counter()
        if slider.value() >= slider.maximum():
            self._stop()
            return
        last, position, at = self._played or (now, 0., None)
        if at == slider.value():
            position += (now - last) * self._clock * self._rate()
        else:                               # just started, or moved by hand
            position = slider.value() + 1.
        slider.setValue(round(position))
        self._played = now, position, slider.value()

    def _stop(self):
        self.is_play = False
        self._play_timer.stop()
        self.ui.playBtn.setText('▶︎')
