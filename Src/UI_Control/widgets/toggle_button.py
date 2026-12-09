"""A checkable push button that stands in for a QCheckBox (「連接相機」→「中斷相機」).

It keeps the check box calls the tabs already use (stateChanged, setCheckState, checkState,
setChecked, blockSignals), so swapping it in changes how the switch looks, not how it works.
The text follows the state even when it is set with signals blocked."""
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QPushButton, QSizePolicy

STYLE = """
QPushButton { background: #ffffff; color: #000000; border: 1px solid #c9d3dd; border-radius: 6px;
              padding: 5px 12px; }
QPushButton:hover { background: #eaf6f5; }
QPushButton:checked { background: #087f8c; color: #ffffff; border-color: #087f8c; font-weight: 600; }
QPushButton:checked:hover { background: #0a6f7a; }
QPushButton:disabled { background: #f3f4f6; color: #9ca3af; border-color: #e5e7eb; }
"""


class CheckButton(QPushButton):
    stateChanged = pyqtSignal(int)

    def __init__(self, off_text="連接相機", on_text="中斷相機", parent=None):
        super().__init__(off_text, parent)
        self.off_text, self.on_text = off_text, on_text
        self.setCheckable(True)
        self.setObjectName("connectButton")
        self.setStyleSheet(STYLE)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toggled.connect(lambda checked: self.stateChanged.emit(Qt.Checked if checked else Qt.Unchecked))

    def checkStateSet(self):
        super().checkStateSet()
        self.setText(self.on_text if self.isChecked() else self.off_text)

    def setCheckState(self, state):
        self.setChecked(state == Qt.Checked or state == 2)

    def checkState(self):
        return Qt.Checked if self.isChecked() else Qt.Unchecked


def replace_checkbox(box, off_text="連接相機", on_text="中斷相機"):
    """Put a CheckButton where `box` is in its parent's layout and return it."""
    button = CheckButton(off_text, on_text, box.parentWidget())
    button.setToolTip(box.toolTip())
    layout = box.parentWidget().layout()
    if layout is not None:
        layout.replaceWidget(box, button)
    box.hide()
    box.setParent(None)
    box.deleteLater()
    return button
