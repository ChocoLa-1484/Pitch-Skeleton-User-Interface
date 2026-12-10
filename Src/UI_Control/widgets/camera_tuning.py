"""Camera settings page shared by main.py and calibrate.py.

The front camera's live image is on the left and the side camera's on the right, each with its
controls below. A change is written to the camera while the slider moves (at most every
APPLY_INTERVAL_MS), so the image shows the result at once, and the read-back value is saved
in that camera's YAML. The page never opens a camera itself: the host passes callables that
return the cameras and their latest images, and optionally an opener for a 「連接相機」 button.
"""
import math

import cv2

from Src.common.guides import draw_guides
from PyQt5.QtCore import QSize, Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout,
                             QLabel, QSizePolicy, QSlider, QVBoxLayout, QWidget)
from Src.UI_Control.widgets.toggle_button import CheckButton, busy

LABELS = {"exposure": "曝光時間", "gain": "增益", "red": "紅色白平衡",
          "blue": "藍色白平衡", "focus": "對焦位置", "focal_length": "光學焦距"}
ROLES = (("front", "正面 CF"), ("side", "側面 CS"))
SLIDER_STEPS = 1000
APPLY_INTERVAL_MS = 80
PREVIEW_INTERVAL_MS = 40
SYNC_INTERVAL_MS = 500


def bounds(state):
    """The range offered: the camera's own, shrunk to whole tenths so no choice exceeds it."""
    if state.integer:
        return state.minimum, state.maximum
    low = math.ceil(round(state.minimum * 10, 6)) / 10
    high = math.floor(round(state.maximum * 10, 6)) / 10
    if low > high:  # narrower than 0.1: keep the camera's own limits
        return state.minimum, state.maximum
    return low, high


def snap(state, value):
    """Clamp inside the camera's range. Integer nodes land on min + k * step, others on
    one decimal place (never rounded past the camera's minimum or maximum)."""
    low, high = bounds(state)
    value = min(high, max(low, float(value)))
    if state.integer:
        if state.step > 0:
            value = state.minimum + round((value - state.minimum) / state.step) * state.step
            value = min(state.maximum, value)
        return value
    return min(high, max(low, round(value, 1)))


def show_number(state, value):
    return f"{value:.0f}" if state is not None and state.integer else f"{value:.1f}"


class PreviewLabel(QLabel):
    """Image label whose preferred size ignores the picture it shows. A QLabel otherwise asks
    for its pixmap's size, so a preview drawn to fit a large window never lets it shrink again."""

    def sizeHint(self):
        return QSize(320, 180)

    def minimumSizeHint(self):
        return QSize(220, 110)


class StatusLine(QLabel):
    """One line whose height never changes, empty or not: a message appearing (a saved value,
    the recording lock, an error) must not take height from the images above it. Text longer
    than the line ends in …; the whole text is in the tooltip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def sizeHint(self):
        return QSize(0, self.fontMetrics().height() + 4)

    def minimumSizeHint(self):
        return self.sizeHint()

    def setText(self, text):
        self._full = text or ""
        self.setToolTip(self._full)
        self._elide()

    def text(self):
        return self._full

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()

    def _elide(self):
        shown = self.fontMetrics().elidedText(self._full, Qt.ElideRight, max(0, self.width() - 2))
        super().setText(shown)


class WheelGuard:
    """Turning the wheel over a control changes it only once the control was clicked or tabbed
    into; otherwise the wheel scrolls the page, so a passing cursor never retunes the camera."""

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class TuningSlider(WheelGuard, QSlider):
    pass


class TuningSpinBox(WheelGuard, QDoubleSpinBox):
    pass


class CameraColumn(QGroupBox):
    """One camera: live image on top, its controls below.

    With heading=True the title (正面 CF　SN…　FPS) is a separate label, self.heading, that the
    page puts in its title row; the box itself is then a frame without a title."""

    def __init__(self, title, page, heading=False):
        super().__init__("" if heading else title)
        self.role_title = title
        self.page = page
        self.heading = None
        if heading:
            self.heading = QLabel(title)
            self.heading.setStyleSheet("font-weight: 600; color: #365474;")
            self.setObjectName("headedColumn")
            self.setStyleSheet("QGroupBox#headedColumn { margin-top: 0px; padding-top: 7px; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.view = PreviewLabel("尚未連接相機")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(220, 110)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.view.setStyleSheet("background: #111827; color: #9ca3af; border-radius: 6px;")
        layout.addWidget(self.view, 1)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setVerticalSpacing(4)
        self.rows = {}
        for i, (key, label) in enumerate(LABELS.items()):
            name = QLabel(label)
            slider = TuningSlider(Qt.Horizontal)
            slider.setRange(0, SLIDER_STEPS)
            spin = TuningSpinBox()
            for widget in (slider, spin):
                widget.setFocusPolicy(Qt.StrongFocus)  # the wheel alone never focuses them
            spin.setMinimumWidth(120)
            # Typed values apply on Enter or leaving the box; arrows and the slider apply live.
            spin.setKeyboardTracking(False)
            grid.addWidget(name, i, 0)
            grid.addWidget(slider, i, 1)
            grid.addWidget(spin, i, 2)
            self.rows[key] = (name, slider, spin)
            slider.valueChanged.connect(lambda value, k=key: self._from_slider(k, value))
            spin.valueChanged.connect(lambda value, k=key: self._from_spin(k, value))
        layout.addLayout(grid)
        self.status = StatusLine()  # always there, one line: the image never changes size
        layout.addWidget(self.status)
        self.camera = None
        self.states = {}
        self.fps = None
        self.guides = False  # 輔助線
        self._shown = None  # (image, label size) last drawn, to skip unchanged frames

    def show_states(self, camera, states, locked, message):
        self.camera, self.states = camera, states
        self._update_title()
        for key, (name, slider, spin) in self.rows.items():
            state = states.get(key)
            # Lens controls that the hardware lacks stay hidden; manual lenses are turned by hand.
            supported = state is not None and (state.writable or state.maximum > state.minimum)
            hidden = key in ("focus", "focal_length") and not supported
            for widget in (name, slider, spin):
                widget.setVisible(not hidden)
            enabled = state is not None and state.writable and not locked
            slider.setEnabled(enabled)
            spin.setEnabled(enabled)
            tip = (state.reason if state is not None else "") or ""
            for widget in (name, slider, spin):
                widget.setToolTip(tip)
            if state is not None and (state.writable or state.maximum > state.minimum):
                self._show_value(key, state.value)
            else:
                spin.blockSignals(True)
                spin.setRange(0, 0)
                spin.setSuffix("")
                spin.blockSignals(False)
                slider.blockSignals(True)
                slider.setValue(0)
                slider.blockSignals(False)
        self.say(message)

    def say(self, message):
        self.status.setText(message)

    def set_fps(self, fps):
        fps = fps if self.camera is not None else None
        if fps != self.fps:
            self.fps = fps
            self._update_title()

    def _update_title(self):
        parts = [self.role_title]
        serial = getattr(self.camera, "serial_number", None)
        if serial:
            parts.append(f"SN{serial}")
        if self.camera is not None and self.fps:
            parts.append(f"{self.fps:.1f} FPS")
        if self.heading is not None:
            self.heading.setText("　".join(parts))
        else:
            self.setTitle("　".join(parts))

    def _show_value(self, key, value):
        state = self.states[key]
        _, slider, spin = self.rows[key]
        spin.blockSignals(True)
        slider.blockSignals(True)
        # At most one decimal place, and only values inside the camera's own range.
        low, high = bounds(state)
        spin.setDecimals(0 if state.integer else 1)
        spin.setRange(low, high)
        spin.setSingleStep(state.step if state.integer else max(0.1, state.step))
        spin.setSuffix(" " + state.unit if state.unit else "")
        spin.setValue(min(high, max(low, value)))
        span = state.maximum - state.minimum
        slider.setValue(round(SLIDER_STEPS * (value - state.minimum) / span) if span > 0 else 0)
        spin.blockSignals(False)
        slider.blockSignals(False)

    def _from_slider(self, key, position):
        state = self.states.get(key)
        if state is None or not state.writable:
            return
        value = snap(state, state.minimum + (state.maximum - state.minimum) * position / SLIDER_STEPS)
        spin = self.rows[key][2]
        spin.blockSignals(True)
        spin.setValue(value)
        spin.blockSignals(False)
        self.page.request_apply(self, key, value)

    def _from_spin(self, key, value):
        state = self.states.get(key)
        if state is None or not state.writable:
            return
        value = snap(state, value)
        span = state.maximum - state.minimum
        slider = self.rows[key][1]
        slider.blockSignals(True)
        slider.setValue(round(SLIDER_STEPS * (value - state.minimum) / span) if span > 0 else 0)
        slider.blockSignals(False)
        self.page.request_apply(self, key, value)

    def show_image(self, image):
        if image is None:
            return
        size = self.view.size()
        # The camera hands over a new array per frame, and the preview timer runs faster.
        if self._shown is not None and self._shown[0] is image and self._shown[1] == size:
            return
        self._shown = (image, size)
        height, width = image.shape[:2]
        scale = min(size.width() / width, size.height() / height)
        if scale <= 0:
            return
        if scale < 1:
            # Linear is about 4x cheaper than area averaging here and fine at preview size.
            image = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))),
                               interpolation=cv2.INTER_LINEAR)
        elif self.guides:
            image = image.copy()  # never draw on the camera's own frame
        if self.guides:
            draw_guides(image)
        fmt = QImage.Format_Grayscale8 if image.ndim == 2 else QImage.Format_BGR888
        qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0], fmt).copy()
        pixmap = QPixmap.fromImage(qimage)
        if scale > 1:
            pixmap = pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.view.setPixmap(pixmap)

    def set_guides(self, on):
        self.guides = bool(on)
        self._shown = None  # redraw the current frame with or without them

    def clear_image(self, text):
        self._shown = None
        self.view.clear()
        self.view.setText(text)


class CameraTuningPage(QWidget):
    """Front and side previews side by side; settings below each are applied while they change.

    cameras(): (front, side) FlirCameraSystem-like objects (with .settings), either may be None.
    frames():  (front, side) BGR images or None, the latest shown by the host.
    lock_reason(): non-empty while settings must not change (for example during recording).
    opener: optional object with is_open(), set_open(bool) and blocked() (reason or "").
    fps(): measured capture rate of the pair (frames per second) or None, shown in both titles.
    The values are read again whenever the cameras are reopened; there is no reload button.
    """

    def __init__(self, cameras, frames, lock_reason=lambda: "", opener=None,
                 idle_text="請先連接相機。", fps=lambda: None, parent=None):
        super().__init__(parent)
        self.cameras = cameras
        self.fps = fps
        self.frames = frames
        self.lock_reason = lock_reason
        self.opener = opener
        self.idle_text = idle_text
        self._identity = None
        self._pending = {}
        layout = QVBoxLayout(self)
        if opener is not None:
            layout.setContentsMargins(8, 8, 8, 8)
        else:
            # Main program: the camera boxes start and end level with the settings panel beside them.
            layout.setContentsMargins(8, 0, 8, 0)
        self.header = None
        self.open_box = None
        # Under the images only while no camera is open (the hint to connect, or why it cannot
        # be); with cameras open each camera's own status line speaks, so the images keep
        # their size when the recording lock or an error comes and goes.
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.hide()
        self.columns = [CameraColumn(title, self, heading=opener is not None) for _, title in ROLES]
        note = ("拖動或輸入數值會立即套用到相機並儲存。焦距與對焦需鏡頭支援電子控制，"
                "手動鏡頭請轉動鏡頭環；更動焦距或對焦後請重新校正內參。")
        if opener is not None:
            # One title row: 正面 CF … | 側面 CS … [extra switches] [連接相機] at the top right.
            self.open_box = CheckButton()  # 連接相機 / 中斷連接
            self.open_box.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            self.open_box.toggled.connect(self._toggle_open)
            header = self.header = QHBoxLayout()
            header.setSpacing(12)
            header.addWidget(self.columns[1].heading)
            header.addStretch(1)
            header.addWidget(self.open_box)
            grid = QGridLayout()
            grid.setVerticalSpacing(4)
            grid.addWidget(self.columns[0].heading, 0, 0)
            grid.addLayout(header, 0, 1)
            for index, column in enumerate(self.columns):
                grid.addWidget(column, 1, index)
                grid.setColumnStretch(index, 1)
            grid.setRowStretch(1, 1)
            layout.addLayout(grid, 1)
            layout.addWidget(self.status)
            label = QLabel(note)
            label.setWordWrap(True)
            label.setStyleSheet("color: #6b7280;")
            layout.addWidget(label)
        else:
            # The main program's tab: the note becomes the cameras' tooltip.
            columns = QHBoxLayout()
            for column in self.columns:
                columns.addWidget(column, 1)
                column.setToolTip(note)
            layout.addLayout(columns, 1)
            layout.addWidget(self.status)
        self.apply_timer = QTimer(self)
        self.apply_timer.setSingleShot(True)
        self.apply_timer.timeout.connect(self.flush)
        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self.update_preview)
        self.preview_timer.start(PREVIEW_INTERVAL_MS)
        self.sync_timer = QTimer(self)
        self.sync_timer.timeout.connect(self.sync)
        self.sync_timer.start(SYNC_INTERVAL_MS)
        self.sync()

    def _current(self):
        cameras = tuple(self.cameras() or (None, None))
        return tuple(camera if camera is not None and not getattr(camera, "_released", False) else None
                     for camera in cameras[:2])

    def sync(self):
        """Re-read the controls when the cameras or the lock change; keep the opener box in step."""
        if self.opener is not None:
            blocked = self.opener.blocked()
            self.open_box.blockSignals(True)
            self.open_box.setChecked(bool(self.opener.is_open()))
            self.open_box.blockSignals(False)
            self.open_box.setEnabled(not blocked)
            self.open_box.setToolTip(blocked)
        identity = tuple(id(camera) for camera in self._current()) + (self.lock_reason(),)
        if identity != self._identity:
            self.refresh()
        try:
            fps = self.fps()
        except Exception:
            fps = None
        for column in self.columns:
            column.set_fps(fps)

    def refresh(self):
        self.flush()
        cameras = self._current()
        locked = self.lock_reason()
        self._identity = tuple(id(camera) for camera in cameras) + (locked,)
        for column, camera in zip(self.columns, cameras):
            states, message = {}, ""
            if camera is not None:
                try:
                    states = camera.settings.describe()
                    message = locked
                except Exception as exc:
                    message = f"無法讀取相機：{exc}"
            column.show_states(camera, states, bool(locked), message)
        if not any(cameras):
            blocked = self.opener.blocked() if self.opener is not None else ""
            self.say(blocked or self.idle_text)
            for column in self.columns:
                column.clear_image("尚未連接相機")
        else:
            self.say("")  # the lock is on each camera's status line

    def say(self, message):
        """The page's status under the images; hidden while empty, so the images reach the bottom."""
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def add_header_widget(self, widget):
        """Put an extra switch (e.g. 輔助線) in the title row, just left of 「連接相機」."""
        self.header.insertWidget(self.header.indexOf(self.open_box), widget)

    def request_apply(self, column, key, value):
        # Remember the camera the controls were read from; the edit goes to that one or nowhere.
        self._pending[(column, key)] = (column.camera, value)
        # Throttle rather than debounce: a dragged slider updates the camera every interval.
        if not self.apply_timer.isActive():
            self.apply_timer.start(APPLY_INTERVAL_MS)

    def flush(self):
        pending, self._pending = self._pending, {}
        for (column, key), (target, value) in pending.items():
            # A refresh for an earlier edit may have moved this column to another camera.
            if target is column.camera:
                self.apply(column, key, value)

    def apply(self, column, key, value):
        index = self.columns.index(column)
        camera = self._current()[index]
        # Never send an edit to a camera other than the one the controls were read from.
        if camera is None or camera is not column.camera:
            self.refresh()
            return
        if self.lock_reason():
            self.refresh()
            return
        try:
            actual = camera.settings.apply(key, value)
        except Exception as exc:
            column.say(f"{LABELS[key]}未套用：{exc}")
            try:
                column.states = camera.settings.describe()
                if key in column.states:
                    column._show_value(key, column.states[key].value)
            except Exception:
                pass
            return
        state = column.states.get(key)
        if state is not None:
            state.value = float(actual)
            column._show_value(key, float(actual))
        unit = f" {state.unit}" if state is not None and state.unit else ""
        column.say(f"{LABELS[key]}：{show_number(state, float(actual))}{unit}（已儲存）")

    def update_preview(self):
        if not self.isVisible():
            return
        cameras = self._current()
        images = self.frames() if any(cameras) else None
        if images is None:
            return
        for column, camera, image in zip(self.columns, cameras, images):
            if camera is not None:
                column.show_image(image)

    def set_guides(self, on):
        """Show the 輔助線 (thirds and centre cross) on both previews."""
        for column in self.columns:
            column.set_guides(on)
        self.update_preview()

    def _toggle_open(self, checked):
        if checked:
            with busy(self.open_box):
                error = self.opener.set_open(checked)
        else:
            error = self.opener.set_open(checked)
        self.sync()
        self.refresh()
        if error:
            self.say(error)  # after refresh, which would replace it with the idle text

    def stop(self):
        self.flush()
        for timer in (self.apply_timer, self.preview_timer, self.sync_timer):
            timer.stop()

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)
