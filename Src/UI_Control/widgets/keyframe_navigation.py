"""Click an event heading to pause and inspect its frame; the replay pages' keys."""
from PyQt5.QtCore import QEvent, QObject, Qt
from PyQt5.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QLineEdit, QPlainTextEdit, QTextEdit


class PageKeys(QObject):
    """A page's keys ({key: function}) while it is shown, whatever has the focus - except when typing."""

    def __init__(self, page, handlers):
        super().__init__(page)
        self.page, self.handlers = page, handlers
        page.installEventFilter(self)

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.KeyPress:
            return self._run(event.key())
        if watched is self.page and kind == QEvent.Show:
            QApplication.instance().installEventFilter(self)    # sees every key press of the program
        elif watched is self.page and kind == QEvent.Hide:
            QApplication.instance().removeEventFilter(self)
        return False

    def _run(self, key):
        # Dialogs and text fields keep their keys.
        focus = QApplication.focusWidget()
        if (QApplication.activeWindow() != self.page.window()
                or isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox))):
            return False
        handler = self.handlers.get(key)
        if handler is not None:
            handler()
        return handler is not None


def jump_to_keyframe(controller, attribute):
    frame = getattr(controller, attribute, None)
    if (frame is None or getattr(controller, '_analysis_running', False)
            or getattr(controller, 'single_video_scan_running', False)):
        return
    controller.is_play = False
    timer = getattr(controller, '_play_timer', None)
    if timer is not None:
        timer.stop()
    controller.ui.playBtn.setText('▶')
    controller._current_play_frame = frame
    controller.ui.frameSlider.setValue(frame)


def bind_keyframe_navigation(controller):
    ui = controller.ui
    for view, button, attribute in (
            (ui.fcView, ui.footContact_ptn, 'foot_contact_frame'),
            (ui.merView, ui.maxER_ptn, 'max_shoulder_angle_frame'),
            (ui.brView, ui.release_ptn, 'wrist_speed_frame')):
        view.setCursor(Qt.ArrowCursor)
        view.setToolTip('')
        button.setCursor(Qt.PointingHandCursor)
        button.setToolTip('點選以暫停並跳到此關鍵幀')
        button.clicked.connect(lambda checked=False, attr=attribute: jump_to_keyframe(controller, attr))
