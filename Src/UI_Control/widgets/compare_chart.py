"""One curve of two pitches over the time from their aligned moment, below the phases of both."""
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from Src.analysis.compare_pitches import EMPTY, curve_pair, difference_text, turns_round, value_at, with_unit
from Src.analysis.pitch_metrics import number_text
from Src.UI_Control.widgets.phase_timeline import phase_segments

INK, MUTED = '#24354b', '#62768c'
AXIS_WIDTH = 46
# Shown at first: the delivery, with this much before foot contact and after release (ms).
BEFORE, AFTER = 250., 150.


class _SeekBox(pg.ViewBox):
    """Click or drag to choose a time; the wheel does not zoom."""
    sought = pyqtSignal(float)

    def __init__(self):
        super().__init__(enableMenu=False)
        self.setMouseEnabled(False, False)

    def _seek(self, event):
        if event.button() == Qt.LeftButton:
            event.accept()
            self.sought.emit(self.mapSceneToView(event.scenePos()).x())

    def mouseClickEvent(self, event):
        self._seek(event)

    def mouseDragEvent(self, event, axis=None):
        self._seek(event)

    def wheelEvent(self, event, axis=None):
        event.ignore()


class PhaseRows(pg.GraphicsObject):
    """The phases of A (upper row) and B, each with its duration where that fits."""

    def __init__(self):
        super().__init__()
        self.rows = ((), ())        # per pitch: (start, end, colour, texts from long to short)

    def set_rows(self, rows):
        self.prepareGeometryChange()
        self.rows = rows
        self.update()

    def boundingRect(self):
        edges = [edge for row in self.rows for band in row for edge in band[:2]]
        return QRectF(min(edges), 0, max(edges) - min(edges), 2) if edges else QRectF()

    def paint(self, painter, *_):
        view, world = self.viewRect(), painter.transform()
        painter.save()
        painter.resetTransform()    # the texts are not stretched with the time axis
        font = QFont('Microsoft JhengHei', 9)
        font.setBold(True)
        painter.setFont(font)
        width = painter.fontMetrics().horizontalAdvance
        for row, bands in enumerate(self.rows):
            for start, end, colour, texts in bands:
                start, end = max(start, view.left()), min(end, view.right())
                if end <= start:
                    continue
                rect = world.mapRect(QRectF(start, 1.06 - row, end - start, .88))
                painter.fillRect(rect.adjusted(0, 0, -1 if rect.width() > 3 else 0, 0), colour)
                text = next((text for text in texts if width(text) + 8 <= rect.width()), '')
                painter.setPen(QColor(INK) if colour.lightnessF() > .45 and colour.hue() < 90 else QColor('white'))
                painter.drawText(rect, Qt.AlignCenter, text)
        painter.restore()


def _duration(name, ms):
    long = f'{ms / 1000:.2f} s' if ms >= 1000 else f'{ms:.0f} ms'
    return f'{name} {long}', long, f'{ms:.0f}'


class CompareChart(QWidget):
    sought = pyqtSignal(float)      # the user chose this time (ms from the aligned moment)

    def __init__(self, titles, colours, parent=None):
        super().__init__(parent)
        self.colours = colours
        self.pitches, self.anchors, self._shown_at = None, (0, 0), None
        self._points, self._curve, self._unit, self._window = (None, None), None, '', None
        self.curve_box, self.whole = QComboBox(), QPushButton('整段')
        self.curve_box.setMinimumWidth(150)
        self.curve_box.setToolTip('選擇要比較的曲線；點選上方表格的一列也會切換。')
        self.whole.setCheckable(True)
        self.whole.setProperty('choice', True)
        self.whole.setToolTip('顯示整段影片；取消勾選則放大到前導腳著地至球離手。')
        self.values = [QLabel(EMPTY), QLabel(EMPTY)]
        self.difference = QLabel('')
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.curve_box)
        for title, colour, value in zip(titles, colours, self.values):
            mark = QLabel(title[-1])
            mark.setToolTip(title)
            mark.setStyleSheet(f'background: {colour}; color: white; border-radius: 4px; padding: 0 6px; font-weight: 600;')
            value.setMinimumWidth(74)
            row.addWidget(mark)
            row.addWidget(value)
        row.addWidget(self.difference, 1)
        row.addWidget(self.whole)
        self.graph = pg.GraphicsLayoutWidget()
        self.graph.setBackground('w')
        self.graph.setMinimumHeight(130)
        self.graph.ci.layout.setContentsMargins(0, 2, 8, 0)
        self.graph.ci.layout.setSpacing(2)
        self.phases = self.graph.addPlot(row=0, col=0, viewBox=_SeekBox())
        self.plot = self.graph.addPlot(row=1, col=0, viewBox=_SeekBox())
        self._set_up_plots()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(row)
        layout.addWidget(self.graph, 1)
        self.curve_box.currentIndexChanged.connect(lambda *_: self._draw())
        self.whole.toggled.connect(lambda *_: self._draw())
        for plot in (self.phases, self.plot):
            plot.getViewBox().sought.connect(self.sought)

    def _set_up_plots(self):
        font = QFont('Microsoft JhengHei', 9)
        for plot in (self.phases, self.plot):
            plot.hideButtons()
            axis = plot.getAxis('left')
            axis.setWidth(AXIS_WIDTH)
            axis.setStyle(tickFont=font, tickLength=0)
            axis.setPen('#c3cedb')
            axis.setTextPen(MUTED)
        self.phases.setMaximumHeight(46)
        self.phases.setMinimumHeight(46)
        self.phases.hideAxis('bottom')
        self.phases.getAxis('left').setTicks([[(1.5, 'A'), (.5, 'B')]])
        self.phases.getAxis('left').setPen(None)
        self.phases.setYRange(0, 2, padding=0)
        self.phases.setXLink(self.plot)
        bottom = self.plot.getAxis('bottom')
        bottom.setStyle(tickFont=font)
        bottom.setPen('#c3cedb')
        bottom.setTextPen(MUTED)
        self.plot.showGrid(y=True, alpha=.12)
        self.rows = PhaseRows()
        self.phases.addItem(self.rows)
        self.lines = [self.plot.plot(pen=pg.mkPen(colour, width=2), connect='finite', antialias=True) for colour in self.colours]
        self.dots = [pg.ScatterPlotItem(size=9, brush=pg.mkBrush(colour), pen=pg.mkPen('w', width=1.5)) for colour in self.colours]
        for dots in self.dots:
            self.plot.addItem(dots)
        self.cursors = []
        for plot in (self.phases, self.plot):
            plot.addItem(pg.InfiniteLine(0, pen=pg.mkPen('#8091a5', width=1, style=Qt.DashLine)))
            cursor = pg.InfiniteLine(0, pen=pg.mkPen(INK, width=2))
            plot.addItem(cursor)
            self.cursors.append(cursor)
        self.empty = pg.TextItem('', color=MUTED, anchor=(.5, .5))
        self.empty.setFont(QFont('Microsoft JhengHei', 11))
        self.plot.addItem(self.empty, ignoreBounds=True)

    # ---- what is shown ----
    def set_curves(self, curves):
        """The curves to choose from; the chosen one stays when it is still there."""
        key = self.curve_key()
        self.curve_box.blockSignals(True)
        self.curve_box.clear()
        for curve in curves:
            self.curve_box.addItem(curve.title, curve)
        keys = [curve.key for curve in curves]
        self.curve_box.setCurrentIndex(keys.index(key) if key in keys else 0)
        self.curve_box.blockSignals(False)

    def curve_key(self):
        curve = self.curve_box.currentData()
        return curve.key if curve is not None else None

    def show_curve(self, key):
        for index in range(self.curve_box.count()):
            if self.curve_box.itemData(index).key == key:
                self.curve_box.setCurrentIndex(index)

    def show_pitches(self, pitches, anchors, moment):
        """Draw both (ComparedPitch) with their ``anchors`` frames at 0, which is called ``moment``."""
        self.pitches, self.anchors = pitches, anchors
        self.plot.setLabel('bottom', f'距離{moment}的時間（ms）',
                           **{'color': MUTED, 'font-size': '9pt', 'font-family': 'Microsoft JhengHei'})
        self._draw()

    def clear(self):
        """No pitches: empty plots without values."""
        self.pitches, self._shown_at, self._points = None, None, [None, None]
        self.rows.set_rows(((), ()))
        for items in (self.lines, self.dots):
            for item in items:
                item.setData([], [])
        for label in self.values:
            label.setText(EMPTY)
        self.difference.clear()
        self.empty.setText('')

    def _ms(self, group, frames):
        return (np.asarray(frames, float) - self.anchors[group]) / self.pitches[group].fps * 1000.

    def _draw(self):
        self._curve = self.curve_box.currentData()
        if self.pitches is None or self._curve is None:
            return
        *self._points, self._unit = curve_pair(self._curve, *self.pitches)
        rows, moments = [], []
        for group, (pitch, points) in enumerate(zip(self.pitches, self._points)):
            events = pitch.events
            known = [frame for frame in (events.preparation, events.fc, events.mer, events.br) if frame is not None]
            moments += [self._ms(group, frame) for frame in (events.fc, events.mer, events.br) if frame is not None]
            rows.append([(*self._ms(group, (start, end)), colour, _duration(name, (end - start) / pitch.fps * 1000.)
                          if timed else (name,))
                         for start, end, colour, name, timed in phase_segments(
                             events.preparation, events.fc, events.mer, events.br, pitch.fps) if end > start])
            if points is None:
                self.lines[group].setData([], [])
                self.dots[group].setData([], [])
                continue
            ms, values = self._ms(group, points[0]), np.asarray(points[1], float)
            if self._curve.turns:       # no line across the plot where a direction starts again
                gaps = np.flatnonzero(turns_round(values)) + 1
                ms, values = np.insert(ms, gaps, ms[gaps]), np.insert(values, gaps, np.nan)
            self.lines[group].setData(ms, values)
            marked = [(self._ms(group, frame), self._value(group, frame)) for frame in known]
            marked = [(ms, value) for ms, value in marked if value is not None]
            self.dots[group].setData([ms for ms, _ in marked], [value for _, value in marked])
        self.rows.set_rows(rows)
        ends = [self._ms(group, frame) for group, pitch in enumerate(self.pitches) for frame in (0, max(1, pitch.total - 1))]
        left, right = min(ends), max(ends)
        if moments and not self.whole.isChecked():
            left, right = max(left, min(moments) - BEFORE), min(right, max(moments) + AFTER)
        self.plot.setXRange(left, max(right, left + 1), padding=0)
        self._fit_height(left, right)
        if self._shown_at is not None:
            self.show_moment(*self._shown_at)

    def _value(self, group, frame):
        points = self._points[group]
        return None if points is None else value_at(points, frame, self.pitches[group].pose_gap, self._curve.turns)

    def _fit_height(self, left, right):
        """Scale to what is in view, but not to a few wild values."""
        shown = []
        for group, points in enumerate(self._points):
            if points is not None:
                ms = self._ms(group, points[0])
                shown.append(np.asarray(points[1], float)[(ms >= left) & (ms <= right)])
        shown = np.concatenate(shown) if shown else np.array([])
        shown = shown[np.isfinite(shown)]
        self.empty.setText('' if len(shown) else '這兩球沒有這條曲線的資料')
        low, high = np.percentile(shown, (.5, 99.5)) if len(shown) else (0., 1.)
        room = max((high - low) * .08, .5 if self._curve.digits == 0 else .05)
        self.plot.setYRange(low - room, high + room, padding=0)
        self.empty.setPos((left + right) / 2, (low + high) / 2)

    def show_moment(self, ms, frames):
        """Move the time line and write both pitches' values at their ``frames``."""
        self._shown_at = ms, frames
        for cursor in self.cursors:
            cursor.setPos(ms)
        if self.pitches is None or self._curve is None:
            return
        numbers = [self._value(group, frame) for group, frame in enumerate(frames)]
        digits = self._curve.digits
        for label, number in zip(self.values, numbers):
            label.setText(EMPTY if number is None else with_unit(number_text(number, digits), self._unit))
        self.difference.setText('' if None in numbers else '差 ' + difference_text(
            *numbers, digits, self._unit, self._curve.turns))
