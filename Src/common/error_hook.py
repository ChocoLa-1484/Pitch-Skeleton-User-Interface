"""Keep the window alive when a Qt slot raises.

PyQt5 ends the whole process on an exception nobody catches inside a slot or an overridden
Qt method, which also cuts short a recording in progress. The hook prints the traceback to
the console window and shows it in a message box instead.
"""
import sys
import threading
import traceback

_showing = False
_shown = set()  # tracebacks already shown: a timer that keeps failing must not reopen the box


def _show(kind, value, tb):
    global _showing
    text = "".join(traceback.format_exception(kind, value, tb))
    sys.__stderr__ and sys.__stderr__.write(text)
    if issubclass(kind, KeyboardInterrupt):
        return
    # A QThread's run() raising calls the hook on that thread; widgets belong to the GUI thread.
    if threading.current_thread() is not threading.main_thread():
        return
    if _showing or text in _shown:  # an error while the box is open, or again, is printed only
        return
    try:
        from PyQt5.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is None:
            return
        _showing = True
        _shown.add(text)
        box = QMessageBox(QMessageBox.Critical, "程式錯誤",
                          f"發生未預期的錯誤，程式會繼續執行：\n{kind.__name__}: {value}")
        box.setDetailedText(text)
        box.exec_()
    except Exception:
        pass
    finally:
        _showing = False


def install_error_hook():
    sys.excepthook = _show
