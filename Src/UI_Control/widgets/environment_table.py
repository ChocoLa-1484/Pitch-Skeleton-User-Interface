"""The 現場檢查 table of Src.calibration.environment_check, for the wood-frame window and the 3D tab."""
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView, QLabel,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

GOOD, BAD = "#14532d", "#991b1b"
MARKS = {True: "✔", False: "✘", None: "–"}


class EnvironmentTable(QTableWidget):
    def __init__(self, parent=None):
        super().__init__(0, 4, parent)
        self.setHorizontalHeaderLabels(["現場檢查", "結果", "", "說明"])
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        self.verticalHeader().hide()
        self.setWordWrap(True)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)

    def show_rows(self, rows):
        self.setRowCount(len(rows))
        for row, item in enumerate(rows):
            for column, text in enumerate((item["name"], item["value"], MARKS[item["ok"]], item["note"])):
                cell = QTableWidgetItem(text)
                if item["ok"] is False:
                    cell.setForeground(QColor(BAD))
                self.setItem(row, column, cell)
        self.resizeRowsToContents()


class EnvironmentDialog(QDialog):
    """The table with its verdict on top; stays open beside the replay."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("檢查校正與現場")
        self.resize(860, 660)
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.table = EnvironmentTable()
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText("關閉")
        buttons.rejected.connect(self.close)
        layout.addWidget(self.summary)
        layout.addWidget(self.table, 1)
        layout.addWidget(buttons)

    def show_result(self, title, rows, fits, words):
        self.summary.setText("{}\n{}　{}".format(title, MARKS[fits], words))
        self.summary.setStyleSheet("font-size:15px; padding:6px; color:{};".format(GOOD if fits else BAD))
        self.table.show_rows(rows)

    def showEvent(self, event):
        super().showEvent(event)
        self.table.resizeRowsToContents()       # the note column has its real width only now
