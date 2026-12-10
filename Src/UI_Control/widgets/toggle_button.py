"""A checkable push button that stands in for a QCheckBox (「連接相機」→「中斷連接」).

It keeps the check box calls the tabs already use (stateChanged, setCheckState, checkState,
setChecked, blockSignals), so swapping it in changes how the switch looks, not how it works.
The text follows the state even when it is set with signals blocked."""
from contextlib import contextmanager
import time

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QApplication, QPushButton, QSizePolicy

CONNECT_TEXT = "連接相機"
DISCONNECT_TEXT = "中斷連接"
CONNECTING_TEXT = "連接中…"
# Clicks made while the cameras were opening reach the button only afterwards; mouse clicks
# arriving this soon after are dropped, instead of closing the cameras that just opened.
BUSY_GRACE_S = 0.4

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

    def __init__(self, off_text=CONNECT_TEXT, on_text=DISCONNECT_TEXT, parent=None):
        super().__init__(off_text, parent)
        self.off_text, self.on_text = off_text, on_text
        self.setCheckable(True)
        self.setObjectName("connectButton")
        self.setStyleSheet(STYLE)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toggled.connect(lambda checked: self.stateChanged.emit(Qt.Checked if checked else Qt.Unchecked))
        self.ignore_clicks_until = 0.0  # see busy()

    def _late_click(self):
        return time.monotonic() < self.ignore_clicks_until

    def mousePressEvent(self, event):
        if self._late_click():
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._late_click() and not self.isDown():
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def checkStateSet(self):
        super().checkStateSet()
        self.setText(self.on_text if self.isChecked() else self.off_text)

    def setCheckState(self, state):
        self.setChecked(state == Qt.Checked or state == 2)

    def checkState(self):
        return Qt.Checked if self.isChecked() else Qt.Unchecked


def replace_checkbox(box, off_text=CONNECT_TEXT, on_text=DISCONNECT_TEXT):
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


@contextmanager
def busy(button, text=CONNECTING_TEXT):
    """While the cameras open (several seconds, on the UI thread): the button says so, cannot be
    clicked, and the mouse shows a wait cursor. Afterwards the text follows the state again."""
    button.setEnabled(False)
    button.setText(text)
    button.repaint()  # the event loop is blocked until the cameras are open
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()
        on_text, off_text = getattr(button, "on_text", None), getattr(button, "off_text", None)
        if on_text is not None:
            button.setText(on_text if button.isChecked() else off_text)
        button.ignore_clicks_until = time.monotonic() + BUSY_GRACE_S
        button.setEnabled(True)
