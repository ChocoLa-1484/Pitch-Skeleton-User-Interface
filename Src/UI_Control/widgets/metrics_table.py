"""Grouped table of the sport-science values (Src.analysis.pitch_metrics), one or two pitches."""
from PyQt5.QtCore import QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap
from PyQt5.QtWidgets import (QAbstractItemView, QHeaderView, QLabel, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

GROUP_BACKGROUND, GROUP_TEXT = QColor('#eaf0f6'), QColor('#42607b')
MUTED = QColor('#8091a5')
EMPTY = '—'


class MetricsTable(QTableWidget):
    """Rows of Metric under their group headings: the title, then one text per further column."""

    def __init__(self, headers, parent=None):
        super().__init__(0, len(headers), parent)
        self.setHorizontalHeaderLabels(headers)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        self.setShowGrid(False)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(26)
        self.verticalHeader().setMinimumSectionSize(20)
        header = self.horizontalHeader()
        header.setHighlightSections(False)
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column in range(len(headers)):
            self.horizontalHeaderItem(column).setTextAlignment((Qt.AlignRight if column else Qt.AlignLeft) | Qt.AlignVCenter)
        self._shown = None
        self.row_of = {}        # key of a metric -> its row

    def show_rows(self, metrics, texts):
        """``texts`` maps each metric's key to its column texts; a (text, colour) pair colours one."""
        shown = [(metric, tuple(texts[metric.key])) for metric in metrics]
        if shown == self._shown:
            return
        self._shown = shown
        self.clearSpans()
        self.setRowCount(0)
        self.row_of = {}
        group = None
        for metric, cells in shown:
            if metric.group != group:
                group = metric.group
                self._add_group(group)
            row = self.row_of[metric.key] = self.rowCount()
            self.insertRow(row)
            self._set(row, 0, metric.title, metric.tip)
            for column, text in enumerate(cells, 1):
                text, colour = text if isinstance(text, tuple) else (text, None)
                item = self._set(row, column, text, metric.tip)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if text == EMPTY or colour is not None:
                    item.setForeground(QBrush(MUTED if text == EMPTY else colour))

    def _add_group(self, title):
        row = self.rowCount()
        self.insertRow(row)
        item = self._set(row, 0, title)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        item.setBackground(QBrush(GROUP_BACKGROUND))
        item.setForeground(QBrush(GROUP_TEXT))
        item.setFlags(Qt.ItemIsEnabled)
        self.setSpan(row, 0, 1, self.columnCount())

    def _set(self, row, column, text, tip=''):
        item = QTableWidgetItem(text)
        item.setToolTip(tip)
        self.setItem(row, column, item)
        return item


class DifferenceDelegate(QStyledItemDelegate):
    """A difference as its number and as a bar that grows from the middle towards the pitch with more."""
    BAR = 74                    # width; each half stands for twice the usual difference

    def __init__(self, colours, parent=None):
        super().__init__(parent)
        self.colours = [QColor(colour) for colour in colours]

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        size.setWidth(size.width() + self.BAR + 14)
        return size

    def bar(self, rect, share):
        """Where the bar is drawn in a cell."""
        middle, half = rect.left() + 8 + self.BAR / 2, self.BAR / 2
        end = middle + max(-1., min(1., share / 2.)) * half
        left, right = min(middle, end), max(middle, end)
        return QRectF(left, rect.center().y() - 4, max(1.5, right - left), 9)

    def paint(self, painter, option, index):
        super().paint(painter, option, index)       # background, selection and the number at the right
        share = index.data(Qt.UserRole)
        if share is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        rect = option.rect
        middle = rect.left() + 8 + self.BAR / 2
        painter.setPen(QColor('#c3cedb'))
        painter.drawLine(int(middle), rect.top() + 5, int(middle), rect.bottom() - 5)
        if abs(share) > .02:
            painter.setPen(Qt.NoPen)
            painter.setBrush(self.colours[share > 0])
            painter.drawRoundedRect(self.bar(rect, share), 2, 2)
        painter.restore()


def colour_icon(colour):
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(colour))
    return QIcon(pixmap)


class ComparedTable(MetricsTable):
    """Two pitches beside each other with their difference (Src.analysis.compare_pitches.ComparedValue)."""
    chosen = pyqtSignal(str)    # key of the metric whose row was clicked

    def __init__(self, titles, colours, parent=None):
        super().__init__(['項目', *titles, '差異（B − A）'], parent)
        for column, colour in enumerate(colours, 1):
            self.horizontalHeaderItem(column).setIcon(colour_icon(colour))
        self.horizontalHeaderItem(3).setToolTip('橫條往右（橘）＝下組 B 較大，往左（紫）＝上組 A 較大。\n'
                                                '長度以不同投手之間常見的差異為準：半條＝一般差異，粗體＝超過一般差異。')
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setItemDelegateForColumn(3, DifferenceDelegate(colours, self))
        self.viewport().setCursor(Qt.PointingHandCursor)
        self.cellClicked.connect(self._clicked)

    def show_lines(self, lines):
        chosen = self.chosen_key()
        self.show_rows([line.metric for line in lines], {line.metric.key: line.texts for line in lines})
        for line in lines:
            item = self.item(self.row_of[line.metric.key], 3)
            item.setData(Qt.UserRole, line.share)
            font = item.font()
            font.setBold(line.share is not None and abs(line.share) >= 1)
            item.setFont(font)
        if chosen in self.row_of:
            self.selectRow(self.row_of[chosen])

    def chosen_key(self):
        row = self.currentRow()
        return next((key for key, at in self.row_of.items() if at == row), None)

    def _clicked(self, row, _column):
        key = next((key for key, at in self.row_of.items() if at == row), None)
        if key is not None:
            self.chosen.emit(key)


class MetricsPanel(QWidget):
    """The table with a line above it (what is shown) and one below it (how to read it)."""

    def __init__(self, headers, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        self.summary, self.table, self.note = QLabel(), MetricsTable(headers), QLabel()
        for label in (self.summary, self.note):
            label.setWordWrap(True)
        self.note.setStyleSheet('font-size: 10pt; color: #62768c;')
        layout.addWidget(self.summary)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.note)
