"""List the connected camera serials off the UI thread (PySpin takes about a second)."""
from PyQt5.QtCore import QThread, pyqtSignal

# Scans still inside the driver when their window closed; kept so Qt never destroys a running thread.
_stuck = set()


class CameraScan(QThread):
    """Runs detect() once; found(serials, error) arrives on the thread that created the scan.

    Check `pending`, not isRunning(): the result can arrive while the thread is still winding down.
    """
    found = pyqtSignal(list, str)

    def __init__(self, detect, parent=None):
        super().__init__(parent)
        self.detect = detect
        self.pending = False

    def start(self, *args):
        self.pending = True
        super().start(*args)

    def run(self):
        try:
            serials = list(dict.fromkeys(str(sn) for sn in self.detect()))
            error = ""
        except Exception as exc:  # no SDK, driver error: report it, never crash the window
            serials, error = [], f"無法偵測相機：{exc}"
        self.pending = False
        self.found.emit(serials, error)

    def stop(self, timeout_ms=10000):
        """Wait for the scan when its window closes. A scan stuck in the driver is detached and
        left to finish, since destroying a running QThread ends the whole process."""
        if self.wait(timeout_ms):
            return True
        self.setParent(None)
        _stuck.add(self)
        self.finished.connect(lambda: _stuck.discard(self))
        return False
