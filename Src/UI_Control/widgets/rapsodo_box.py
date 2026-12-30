"""A pitch's saved Rapsodo pictures, numbers and spin direction, as every replay page shows them."""
import base64
import math

import cv2
import numpy as np
from PyQt5.QtCore import QEvent, QObject, QRect, Qt
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QWidget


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


class RapsodoPicture(QObject):
    """The Rapsodo crops side by side in one label, as large as the label allows."""
    def __init__(self, label):
        super().__init__(label)
        self.label, self.pixmap = label, None
        label.setAlignment(Qt.AlignCenter)
        label.installEventFilter(self)      # refitted when the label grows or shrinks

    def show_frames(self, frames):
        """BGR pictures; without any the label is empty."""
        frames = [frame for frame in frames if frame is not None and frame.size]
        if not frames:
            self.pixmap = None
            self.label.clear()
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
        picture = np.ascontiguousarray(np.hstack(parts))
        width = picture.shape[1]
        image = QImage(picture.data, width, height, picture.strides[0], QImage.Format_RGB888).rgbSwapped()
        self.pixmap = QPixmap.fromImage(image)
        self.fit()

    def fit(self):
        if self.pixmap is not None and self.label.width() > 1 and self.label.height() > 1:
            self.label.setPixmap(self.pixmap.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize:
            self.fit()
        return super().eventFilter(obj, event)


def rapsodo_text(metrics):
    """The numbers of one pitch, a line each; N/A for what was not read."""
    def number(key, form):
        value = metrics.get(key)
        return form.format(value) if isinstance(value, (int, float)) else "N/A"
    return (f"球速：{number('velocity_mph', '{:.1f}')} kph\n"
            f"轉速：{number('total_spin_rpm', '{:.0f}')} rpm\n"
            f"旋轉效率：{number('spin_efficiency_pct', '{:.1f}')}%\n"
            f"旋轉方向：{metrics.get('spin_direction') or 'N/A'}")


def saved_pictures(data):
    """[strike zone, movement, …] as BGR; None in place of one that was not saved or cannot be read."""
    pictures = []
    for number in (1, 2, 3):
        picture = None
        try:
            text = data.get(f"roi_frame_{number}")
            if text:
                picture = cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_COLOR)
        except (TypeError, ValueError, cv2.error) as exc:
            print(f"[Replay] 無法讀取 Rapsodo 影像：{exc}")
        pictures.append(picture)
    return pictures


def show_saved_rapsodo(data, picture, text_label, clock, frames=None):
    """Fill a page's Rapsodo widgets from an event file ({} empties them)."""
    frames = [frame for frame in (saved_pictures(data) if frames is None else frames) if frame is not None]
    metrics = data.get("metrics")       # null when the numbers were not read
    metrics = metrics if isinstance(metrics, dict) else {}
    picture.show_frames(frames)
    text_label.setText(rapsodo_text(metrics) if frames or metrics else "")
    clock.setDirection(metrics.get("spin_direction"))
