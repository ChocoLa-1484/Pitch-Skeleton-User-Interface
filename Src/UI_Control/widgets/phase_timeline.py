"""The throwing phases over a frame slider, shared by the 2D, 3D and comparison pages."""
from PyQt5.QtCore import QEvent, QRect, Qt
from PyQt5.QtGui import QColor, QFont, QPainter
from PyQt5.QtWidgets import QSlider, QWidget

PHASES = (('跨步', '#1C7CDB'), ('舉臂', '#C90E0E'), ('加速', '#F2A900'))
# 跟隨期沒有偵測終點：BR 之後固定顯示這段時間（原本固定 7 幀，在 60 fps 約 0.12 s，
# 180 fps 只剩 0.04 s）。它不是量測值，所以時間軸上不標秒數。
FOLLOW_THROUGH_S = .12


def follow_frames(fps):
    return max(1, int(round(FOLLOW_THROUGH_S * (fps or 60))))


def phase_segments(preparation, fc, mer, br, fps):
    """(start, end, colour, name, timed) of every phase whose two events are known."""
    events = (preparation, fc, mer, br)
    segments = [(start, end, QColor(colour), name, True)
                for (name, colour), start, end in zip(PHASES, events, events[1:]) if None not in (start, end)]
    if br is not None:
        segments.append((br, br + follow_frames(fps), QColor('#00AC2D'), '跟隨', False))
    return segments


class SliderColorOverlay(QWidget):
    """Phase bands on the frame slider, with each phase's name and duration above its band."""
    LABEL_POINT_SIZE = 13  # at least 12 pt so the durations stay readable
    BAND_HALF_THICKNESS = 6
    LABEL_GAP = 7

    def __init__(self, slider: QSlider, segments: list, fps: float = 30):
        super().__init__(slider.parent())
        self.slider = slider
        self.segments = segments
        self.fps = fps
        self.label_rects = []  # where the last paint put each label (for tests)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)  # 透明且不阻擋滑鼠
        self.setGeometry(slider.geometry())
        slider.installEventFilter(self)
        self.show()

    def updateSegments(self, segments):
        self.segments = segments
        self.update()

    def eventFilter(self, watched, event):
        """Stay on the slider when the layout moves it."""
        if watched is self.slider and event.type() in (QEvent.Move, QEvent.Resize):
            self.setGeometry(self.slider.geometry())
        return False

    def label_font(self):
        font = QFont("Microsoft JhengHei", self.LABEL_POINT_SIZE)
        font.setBold(True)
        return font

    def paintEvent(self, event):
        total = self.slider.maximum() - self.slider.minimum()
        # A band whose end is not after its start (e.g. a hand label against an
        # automatic event) has no duration to show.
        segments = [segment for segment in self.segments if segment[1] > segment[0]]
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
        labels = [name + (f" {(end - start) / fps:.2f}s" if timed else "") for start, end, _, name, timed in segments]
        widths = [metrics.horizontalAdvance(label) + 6 for label in labels]
        if sum(widths) + self.LABEL_GAP * (len(widths) - 1) > self.width():
            labels = [segment[3] for segment in segments]   # no room for the durations
            widths = [metrics.horizontalAdvance(label) + 6 for label in labels]
        # Each label is centred over its band, moved on when the one before is in the way and
        # back when the slider ends.
        places, free = [], 0
        for (start, end, color, _, _), text_width in zip(segments, widths):
            x1, x2 = (2 + frame / total * width for frame in (start, end))
            painter.fillRect(QRect(int(x1), band_top, max(1, int(x2 - x1)), band_height), color)
            places.append(max(int((x1 + x2) / 2 - text_width / 2), free))
            free = places[-1] + text_width + self.LABEL_GAP
        limit = self.width()
        for index in reversed(range(len(places))):
            places[index] = max(0, min(places[index], limit - widths[index]))
            limit = places[index] - self.LABEL_GAP
        for segment, label, x, text_width in zip(segments, labels, places, widths):
            rect = QRect(x, 0, text_width, label_height)
            painter.setPen(QColor(segment[2]).darker(135))
            painter.drawText(rect, Qt.AlignCenter, label)
            self.label_rects.append(rect)
        painter.end()
